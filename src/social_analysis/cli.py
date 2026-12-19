"""Command-line entry point for the assignment project."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from .analysis import (
    DEFAULT_THEMES,
    analyze_challenge,
    build_challenge_prompt,
    build_posts_prompt,
    classify_posts,
)
from .data import Post, load_posts
from .evaluate import evaluate, load_gold
from .providers import ProviderError, create_provider
from .reporting import write_report


def _write_json(path: Path, payload: Any) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    temporary_path.replace(path)


def _append_transcript(path: Path, prompt: str, response: str, provider: str,
                       model: str, operation: str) -> None:
    record = {
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "provider": provider,
        "model": model,
        "operation": operation,
        "prompt": prompt,
        "response": response,
    }
    with path.open("a", encoding="utf-8") as destination:
        destination.write(json.dumps(record, ensure_ascii=False) + "\n")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Classify permitted social-media posts with a configured LLM API."
    )
    parser.add_argument("--input", type=Path, default=Path("data/posts.csv"))
    parser.add_argument("--topic", required=True, help="Selected product, service, brand, or campaign.")
    parser.add_argument(
        "--provider",
        choices=("gemini", "groq"),
        default=os.getenv("LLM_PROVIDER", "gemini"),
        help="Explicit provider selection; no automatic provider switching.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument(
        "--min-interval", type=float,
        default=float(os.getenv("LLM_MIN_INTERVAL", "6")),
        help="Minimum seconds between API requests (free-tier RPM limiter; default 6, "
             "i.e. <=10 requests/minute). Use 0 to disable, or raise it (e.g. 15) if you "
             "still hit HTTP 429.",
    )
    parser.add_argument(
        "--themes-file", type=Path, default=None,
        help="Text file with one allowed theme per line (default: built-in generic taxonomy).",
    )
    parser.add_argument(
        "--gold", type=Path, default=None,
        help="CSV (post_id,sentiment,emotion,theme,notes) of hand labels to score against.",
    )
    parser.add_argument(
        "--stress-input", type=Path, default=None,
        help="CSV of hard posts (sarcasm, emoji, slang) classified in one extra batch.",
    )
    parser.add_argument("--stress-gold", type=Path, default=None,
                        help="Expected labels for --stress-input.")
    parser.add_argument(
        "--dataset-notes", type=Path, default=None,
        help="Markdown file with dataset provenance, embedded in the report.",
    )
    parser.add_argument(
        "--evidence-image", action="append", default=[], metavar="PATH",
        help="Screenshot to embed in the report as execution evidence (repeatable).",
    )
    parser.add_argument(
        "--report-only", action="store_true",
        help="Rebuild report.md/charts from the saved results in --output-dir without any "
             "API call (needs analysis_results.json and challenge_analysis.json).",
    )
    parser.add_argument(
        "--allow-small",
        action="store_true",
        help="Allow fewer than 100 usable posts (for smoke tests only).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume a partial run in this output directory if input IDs/topic/provider match.",
    )
    return parser


def _context(args: argparse.Namespace, cleaning_counts: dict[str, int],
             themes: list[str]) -> dict[str, Any]:
    context: dict[str, Any] = {
        "topic": args.topic.strip(),
        "cleaning_counts": cleaning_counts,
        "batch_size": args.batch_size,
        "themes": themes,
        "evidence_images": [
            (f"Prayogshala evidence {index}", Path(path))
            for index, path in enumerate(getattr(args, "evidence_image", []) or [], start=1)
        ],
    }
    if getattr(args, "dataset_notes", None):
        context["dataset_notes"] = args.dataset_notes.read_text(encoding="utf-8")
    return context


def _rebuild_report(args: argparse.Namespace, posts: list[Post],
                    cleaning_counts: dict[str, int], themes: list[str]) -> None:
    """Regenerate the report from saved results; makes no API call."""
    out = args.output_dir
    results = json.loads((out / "analysis_results.json").read_text(encoding="utf-8"))
    challenge = json.loads((out / "challenge_analysis.json").read_text(encoding="utf-8"))
    if {row["post_id"] for row in results} != {post.post_id for post in posts}:
        raise ValueError("Saved results do not match the input posts; rerun the analysis.")
    transcript = out / "prompts_and_responses.jsonl"
    first = json.loads(transcript.read_text(encoding="utf-8").splitlines()[0])
    context = _context(args, cleaning_counts, themes)
    if getattr(args, "gold", None):
        context["evaluation"] = evaluate(results, load_gold(args.gold))
    if getattr(args, "stress_input", None):
        stress_posts, _ = load_posts(args.stress_input)
        stress_results = json.loads(
            (out / "stress_test_results.json").read_text(encoding="utf-8"))
        context["stress"] = {"posts": stress_posts, "results": stress_results}
        if getattr(args, "stress_gold", None):
            context["stress"]["evaluation"] = evaluate(
                stress_results, load_gold(args.stress_gold))
    write_report(out, posts, results, challenge, first["provider"], first["model"], context)
    print(f"Report rebuilt in {out.resolve()} (no API calls made).")


def run(args: argparse.Namespace) -> None:
    if not args.topic.strip():
        raise ValueError("--topic must not be empty.")
    if not 1 <= args.batch_size <= 25:
        raise ValueError("--batch-size must be between 1 and 25.")
    themes = list(DEFAULT_THEMES)
    if getattr(args, "themes_file", None):
        themes = [line.strip() for line in args.themes_file.read_text(encoding="utf-8")
                  .splitlines() if line.strip()]
        if len(themes) < 2:
            raise ValueError("--themes-file must list at least two themes.")
    posts, cleaning_counts = load_posts(args.input)
    if len(posts) < 100 and not args.allow_small:
        raise ValueError(
            f"Only {len(posts)} usable posts remain after cleaning; the assignment requires "
            "at least 100. Use --allow-small only for a smoke test."
        )

    if getattr(args, "report_only", False):
        _rebuild_report(args, posts, cleaning_counts, themes)
        return

    provider = create_provider(args.provider)
    min_interval = getattr(args, "min_interval", None)
    if min_interval is not None:
        if min_interval < 0:
            raise ValueError("--min-interval must be >= 0.")
        provider.min_interval = min_interval
    args.output_dir.mkdir(parents=True, exist_ok=True)
    state_path = args.output_dir / "run_state.json"
    metadata = {
        "topic": args.topic.strip(),
        "provider": provider.name,
        "model": provider.model,
        "post_ids": [post.post_id for post in posts],
    }
    transcripts_path = args.output_dir / "prompts_and_responses.jsonl"
    if args.resume:
        if not state_path.exists():
            raise ValueError("Cannot resume: reports/run_state.json does not exist.")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if not isinstance(state, dict):
            raise ValueError("Cannot resume: saved run state must be a JSON object.")
        if state.get("metadata") != metadata:
            raise ValueError(
                "Cannot resume: topic, provider, model, or input post IDs differ from saved run."
            )
        completed = state.get("results", [])
        if not isinstance(completed, list):
            raise ValueError("Saved run state contains invalid results.")
        if not transcripts_path.exists():
            raise ValueError("Cannot resume: prompts_and_responses.jsonl is missing.")
        print(f"Resuming with {len(completed)} existing classifications.")
    else:
        completed = []
        _write_json(state_path, {"metadata": metadata, "results": completed})
        transcripts_path.write_text("", encoding="utf-8")

    if any(not isinstance(row, dict) or not isinstance(row.get("post_id"), str)
           for row in completed):
        raise ValueError("Saved run state contains an invalid post result.")
    completed_ids_list = [row["post_id"] for row in completed]
    input_ids = set(metadata["post_ids"])
    if any(post_id not in input_ids for post_id in completed_ids_list):
        raise ValueError("Saved run state contains results for posts outside the current input.")
    if len(set(completed_ids_list)) != len(completed_ids_list):
        raise ValueError("Saved run state contains duplicate post results.")
    completed_ids = set(completed_ids_list)
    remaining = [post for post in posts if post.post_id not in completed_ids]
    for start in range(0, len(remaining), args.batch_size):
        batch = remaining[start:start + args.batch_size]
        operation = f"posts:{batch[0].post_id}-{batch[-1].post_id}"
        raw, results = classify_posts(
            provider,
            args.topic.strip(),
            batch,
            themes=themes,
            on_response=lambda prompt, response: _append_transcript(
                transcripts_path, prompt, response, provider.name, provider.model, operation
            ),
        )
        completed.extend(results)
        _write_json(state_path, {"metadata": metadata, "results": completed})
        print(f"Classified {len(completed)}/{len(posts)} posts.")

    if len(completed) != len(posts):
        raise ValueError("Internal result count does not match the cleaned input post count.")

    _, challenge = analyze_challenge(
        provider,
        on_response=lambda prompt, response: _append_transcript(
            transcripts_path,
            prompt,
            response,
            provider.name,
            provider.model,
            "challenge-post",
        ),
    )
    context = _context(args, cleaning_counts, themes)
    if getattr(args, "gold", None):
        context["evaluation"] = evaluate(completed, load_gold(args.gold))
    if getattr(args, "stress_input", None):
        stress_posts, _ = load_posts(args.stress_input)
        _, stress_results = classify_posts(
            provider,
            args.topic.strip(),
            stress_posts,
            themes=themes,
            on_response=lambda prompt, response: _append_transcript(
                transcripts_path, prompt, response, provider.name, provider.model,
                "stress-test"
            ),
        )
        context["stress"] = {"posts": stress_posts, "results": stress_results}
        if getattr(args, "stress_gold", None):
            context["stress"]["evaluation"] = evaluate(
                stress_results, load_gold(args.stress_gold))
    write_report(args.output_dir, posts, completed, challenge, provider.name,
                 provider.model, context)
    print(f"Reports and charts saved to {args.output_dir.resolve()}.")


def main() -> None:
    load_dotenv()
    parser = _parser()
    args = parser.parse_args()
    try:
        run(args)
    except (ProviderError, ValueError, OSError, json.JSONDecodeError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
