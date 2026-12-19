"""Aggregate analysis results and create machine-readable and visual reports."""

from __future__ import annotations

import csv
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .analysis import CHALLENGE_POST
from .data import Post


def normalize_theme(theme: str) -> str:
    return " ".join(theme.split()).casefold()


def build_summary(posts: list[Post], results: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(results)
    if not total:
        raise ValueError("Cannot summarize an empty result set.")

    sentiment_counts = Counter(result["sentiment"] for result in results)
    emotion_counts = Counter(result["emotion"] for result in results)
    theme_counts = Counter(normalize_theme(result["topic"]) for result in results)
    negative_themes = Counter(
        normalize_theme(result["topic"])
        for result in results
        if result["sentiment"] == "Negative"
    )
    positives = [r for r in results if r["sentiment"] == "Positive"]
    summary: dict[str, Any] = {
        "post_count": total,
        "sentiment_counts": dict(sentiment_counts),
        "dominant_sentiment": sentiment_counts.most_common(1)[0][0],
        "sentiment_percentages": {
            label: round(count / total * 100, 2)
            for label, count in sorted(sentiment_counts.items())
        },
        "emotion_counts": dict(emotion_counts),
        "emotion_percentages": {
            label: round(count / total * 100, 2)
            for label, count in sorted(emotion_counts.items())
        },
        "dominant_emotion": emotion_counts.most_common(1)[0][0],
        "recurring_themes": [
            {"theme": theme, "count": count}
            for theme, count in theme_counts.most_common(10)
        ],
        "theme_counts": dict(theme_counts.most_common()),
        "recurring_concerns": [
            {"theme": theme, "negative_post_count": count}
            for theme, count in negative_themes.most_common(10)
            if count >= 2
        ],
        "single_mention_concerns": [
            {"theme": theme, "negative_post_count": count}
            for theme, count in negative_themes.most_common()
            if count < 2
        ],
        "theme_by_sentiment": {
            theme: dict(Counter(
                r["sentiment"] for r in results if normalize_theme(r["topic"]) == theme
            ))
            for theme in theme_counts
        },
        "confidence": {
            "mean": round(sum(r["confidence"] for r in results) / total, 3),
            "share_at_or_above_0.95": round(
                sum(r["confidence"] >= 0.95 for r in results) / total, 3),
            "share_below_0.7": round(sum(r["confidence"] < 0.7 for r in results) / total, 3),
        },
        "evidence_verified_count": sum(bool(r.get("evidence_verified", True)) for r in results),
        "evidence_unverified_ids": [
            r["post_id"] for r in results if not r.get("evidence_verified", True)
        ],
        "evidence_verified_share": round(
            sum(bool(r.get("evidence_verified", True)) for r in results) / total, 3),
        "positive_posts_with_unexpected_emotion": [
            r["post_id"] for r in positives
            if r["emotion"] in {"anger", "frustration", "sadness", "other", "not identifiable"}
        ],
    }

    dated = []
    post_by_id = {post.post_id: post for post in posts}
    for result in results:
        raw_date = post_by_id[result["post_id"]].created_at
        if raw_date:
            try:
                date = datetime.fromisoformat(raw_date.replace("Z", "+00:00"))
            except ValueError:
                continue
            if date.tzinfo is None:
                date = date.replace(tzinfo=timezone.utc)
            else:
                date = date.astimezone(timezone.utc)
            dated.append((date, normalize_theme(result["topic"])))

    if len(dated) >= 20:
        dated.sort(key=lambda item: item[0])
        midpoint = len(dated) // 2
        earlier_counts = Counter(theme for _, theme in dated[:midpoint])
        later_counts = Counter(theme for _, theme in dated[midpoint:])
        later_topics = set(later_counts)
        candidates = sorted(
            later_topics,
            key=lambda theme: (
                later_counts[theme] - earlier_counts[theme],
                later_counts[theme],
                theme,
            ),
            reverse=True,
        )
        summary["potentially_emerging_topics"] = [
            {
                "theme": theme,
                "earlier_half_count": earlier_counts[theme],
                "later_half_count": later_counts[theme],
            }
            for theme in candidates
            if later_counts[theme] > earlier_counts[theme]
        ][:5]
        summary["emerging_topics_note"] = (
            "Potential emergence compares topic counts in the earlier and later halves of "
            "available timestamped posts; it is descriptive, not a causal trend. "
            f"Timestamps span {dated[0][0].year}-{dated[-1][0].year}, theme counts per half "
            "are small, and one LLM label per post is noisy, so treat these as hints to "
            "investigate, not as findings."
        )
    else:
        summary["potentially_emerging_topics"] = []
        summary["emerging_topics_note"] = (
            "Not enough valid timestamps (20 required) to compare topic activity over time; "
            "recurring themes are reported instead."
        )
    return summary


def _demote_headings(markdown: str, levels: int) -> str:
    """Shift markdown headings down so embedded notes nest under the report heading."""
    out = []
    in_code = False
    for line in markdown.splitlines():
        if line.startswith("```"):
            in_code = not in_code
        if not in_code and line.startswith("#"):
            line = "#" * levels + line
        out.append(line)
    return "\n".join(out)


def _key_observations(summary: dict[str, Any]) -> list[str]:
    total = summary["post_count"]
    sentiment = summary["sentiment_percentages"]
    top = summary["dominant_sentiment"]
    notes = [
        f"{top} dominates ({sentiment[top]:.1f}% of {total} posts)."
    ]
    if sentiment[top] >= 85:
        notes.append(
            "The sentiment distribution is highly imbalanced. This is expected for a "
            "self-selected review source, but it means the pipeline's ability to detect "
            "negative and mixed posts is tested by very few examples; see the hand-labelled "
            "comparison and stress test rather than relying on the aggregate alone."
        )
    non_positive = total - summary["sentiment_counts"].get("Positive", 0)
    if non_positive:
        themes = Counter({})
        for theme, counts in summary["theme_by_sentiment"].items():
            themes[theme] = counts.get("Negative", 0) + counts.get("Neutral", 0)
        top_themes = ", ".join(f"{t} ({c})" for t, c in themes.most_common(3) if c)
        notes.append(
            f"{non_positive} posts are Negative or Neutral; they concentrate in: {top_themes}."
        )
    if summary["theme_counts"]:
        theme, count = next(iter(summary["theme_counts"].items()))
        notes.append(f"The most frequent theme is '{theme}' ({count / total:.0%} of posts).")
    conf = summary["confidence"]
    if conf["share_at_or_above_0.95"] >= 0.5:
        notes.append(
            f"{conf['share_at_or_above_0.95']:.0%} of confidence scores are >= 0.95 "
            f"(mean {conf['mean']:.2f}); self-reported confidence is poorly spread and "
            "should not be read as calibrated probability."
        )
    odd = summary["positive_posts_with_unexpected_emotion"]
    if odd:
        notes.append(
            f"{len(odd)} Positive posts carry a negative/other/not-identifiable emotion "
            f"({', '.join(odd[:6])}{'...' if len(odd) > 6 else ''}) and should be spot-checked."
        )
    verified = summary["evidence_verified_count"]
    line = (f"{verified} of {total} evidence quotes ({verified / total:.1%}) were found "
            "verbatim in the post text")
    if summary["evidence_unverified_ids"]:
        line += (f"; the rest ({', '.join(summary['evidence_unverified_ids'])}) are "
                 "paraphrased or translated and should be read as unverified")
    notes.append(line + ".")
    return notes


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_results_csv(path: Path, results: list[dict[str, Any]]) -> None:
    fieldnames = ["post_id", "sentiment", "emotion", "topic", "evidence",
                  "evidence_verified", "confidence"]
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)


def _read_transcript(output_dir: Path) -> list[dict[str, Any]]:
    path = output_dir / "prompts_and_responses.jsonl"
    if not path.is_file():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def _raw_item(records: list[dict[str, Any]], post_id: str) -> dict[str, Any] | None:
    """Return the model's own JSON object for a post from the last matching response."""
    for record in reversed(records):
        try:
            payload = json.loads(record["response"])
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
        items = payload.get("results") if isinstance(payload, dict) else None
        for item in items or []:
            if isinstance(item, dict) and item.get("post_id") == post_id:
                return item
    return None


def _select_examples(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One per sentiment label, then the lowest-confidence remaining (hardest) posts."""
    chosen: list[dict[str, Any]] = []
    for sentiment in ("Positive", "Negative", "Neutral"):
        match = next((r for r in results if r["sentiment"] == sentiment), None)
        if match:
            chosen.append(match)
    remaining = sorted(
        (r for r in results if r not in chosen),
        key=lambda r: (r["confidence"], r["post_id"]),
    )
    chosen.extend(remaining[: max(0, 5 - len(chosen))])
    return chosen


ROBUSTNESS_TEXT = """\
How these phenomena affect LLM classification, and how this pipeline handles them:

- **Sarcasm and irony.** The literal words are positive ("Oh great", "best hosting ever") but the intended meaning is negative. A model that scores surface sentiment words will get these wrong. The prompt instructs the model to judge intended meaning, includes a sarcasm few-shot example, and asks for lower confidence; the stress test (when run) measures it.
- **Slang and abbreviations.** "slaps", "fire" and "mid af" are evaluative but vocabulary-dependent; "tbh", "idk", "WFH" and "ngl" are reduced forms the model must expand. Informal words can also reverse polarity ("cringe", "sick"). Cleaning therefore does not normalize or expand slang; the model sees the original wording.
- **Emojis and hashtags.** Emoji often carry the only emotional signal (😍🔥, 💔) or flip a sentence (🙄 after praise). The cleaner preserves them and hashtags, and the prompt tells the model to read them in context. Emoji meaning is culturally variable (🙃, 😭), so confidence should be lower for emoji-only posts.
- **Context and negation.** "Not bad" and "I don't hate it" are lukewarm, not negative; "loud, though" after praise is a mild caveat, not a complaint. Posts reviewed in isolation lack thread context, so replies, quote-posts and references ("same here") cannot be interpreted reliably. Mixed posts are handled with an explicit weighing rule (severity and the author's conclusion), and genuinely balanced posts are Neutral.
- **Domain and selection bias.** Reviews are written after a stay by people who chose to post, so the data skews positive. A model prior toward "joy" for positive text can over-assign joy; the label guide therefore allows 'Not identifiable' for mild factual approval.
- **Model self-confidence.** Reported confidence is generated text, not a calibrated probability, so agreement with hand labels (see the validation sections) is the better quality signal.
"""


def write_report(output_dir: Path, posts: list[Post], results: list[dict[str, Any]],
                 challenge: dict[str, Any], provider_name: str, model: str,
                 context: dict[str, Any] | None = None) -> dict[str, Any]:
    context = context or {}
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = build_summary(posts, results)
    _write_json(output_dir / "aggregate_summary.json", summary)
    _write_json(output_dir / "analysis_results.json", results)
    _write_json(output_dir / "challenge_analysis.json", challenge)
    write_results_csv(output_dir / "analysis_results.csv", results)
    post_by_id = {post.post_id: post for post in posts}
    records = _read_transcript(output_dir)
    selected = _select_examples(results)
    examples = [{"text": post_by_id[row["post_id"]].text, **row} for row in selected]
    _write_json(output_dir / "representative_examples.json", examples)
    if context.get("cleaning_counts") is not None:
        _write_json(output_dir / "post_cleaning_metadata.json", context["cleaning_counts"])
    if context.get("evaluation") is not None:
        _write_json(output_dir / "evaluation.json", context["evaluation"])
    stress = context.get("stress")
    if stress:
        _write_json(output_dir / "stress_test_results.json", stress["results"])
        if stress.get("evaluation") is not None:
            _write_json(output_dir / "stress_test_evaluation.json", stress["evaluation"])

    lines = [
        "# Social Media Sentiment and Emotion Analysis",
        "",
        f"- **Topic:** {context.get('topic', 'n/a')}",
        f"- **Posts analyzed:** {summary['post_count']}",
        f"- **Provider/model:** {provider_name} / `{model}`",
        f"- **Overall sentiment:** {summary['dominant_sentiment']}",
        f"- **Dominant emotion:** {summary['dominant_emotion']}",
        "",
        "## Dataset and method",
        "",
    ]
    if context.get("dataset_notes"):
        lines.extend([_demote_headings(context["dataset_notes"].strip(), 2), ""])
    counts = context.get("cleaning_counts")
    if counts:
        lines.append(
            f"- **Cleaning counts:** {counts['rows_read']} rows read, {counts['missing_text']} "
            f"missing, {counts['duplicates']} duplicates, {counts['included']} retained."
        )
    lines.extend([
        "- **Cleaning rules:** blank/NA rows and case-insensitive duplicates dropped; HTML tags "
        "(e.g. `<br/>`), URLs and @mentions removed; hashtags, emoji and punctuation kept.",
        f"- **LLM:** `{model}` via {provider_name}, temperature 0, JSON output, batch size "
        f"{context.get('batch_size', 'n/a')}; each batch is validated (IDs, label sets, "
        "confidence range, allowed theme) and retried up to 3 times on invalid output.",
        f"- **Theme taxonomy (one allowed label per post):** "
        f"{', '.join(context.get('themes', []))}",
        "",
        "## Prompt design",
        "",
    ])
    post_records = [r for r in records if str(r.get("operation", "")).startswith("posts:")]
    if post_records:
        instructions = post_records[0]["prompt"].split("Posts JSON:\n", 1)[0].rstrip()
        lines.extend(["Instruction block sent with every batch (posts JSON follows it):", "",
                      "```text", instructions, "```", ""])
    lines.extend(["## Sentiment distribution", ""])
    for label, percentage in summary["sentiment_percentages"].items():
        lines.append(f"- {label}: {percentage:.2f}% ({summary['sentiment_counts'][label]} posts)")
    lines.extend(["", "## Emotion distribution", ""])
    for label, percentage in sorted(summary["emotion_percentages"].items(),
                                    key=lambda item: -item[1]):
        lines.append(f"- {label}: {percentage:.2f}% ({summary['emotion_counts'][label]} posts)")
    lines.extend(["", "## Recurring themes", ""])
    lines.extend(f"- {item['theme']}: {item['count']} posts"
                 for item in summary["recurring_themes"])
    lines.extend(["", "## Recurring concerns", ""])
    if summary["recurring_concerns"]:
        lines.extend(f"- {item['theme']}: {item['negative_post_count']} negative posts"
                     for item in summary["recurring_concerns"])
    else:
        lines.append("- No theme has two or more Negative posts, so no concern is *recurring*.")
    if summary["single_mention_concerns"]:
        lines.append("- One-off concerns: " + ", ".join(
            item["theme"] for item in summary["single_mention_concerns"]) + ".")
    lines.extend(["", "## Potentially emerging topics (low reliability)", ""])
    if summary["potentially_emerging_topics"]:
        lines.extend(
            f"- {item['theme']}: {item['earlier_half_count']} earlier-half vs "
            f"{item['later_half_count']} later-half posts"
            for item in summary["potentially_emerging_topics"])
    else:
        lines.append("- No topic increase could be identified.")
    lines.extend(["", summary["emerging_topics_note"], "", "## Key observations", ""])
    lines.extend(f"- {note}" for note in _key_observations(summary))
    lines.extend(["", "## Representative posts (input, model JSON, assessment)", ""])
    for example in examples:
        raw = _raw_item(records, example["post_id"])
        lines.extend([
            f"**{example['post_id']}** — {example['sentiment']} / {example['emotion']} / "
            f"{example['topic']} (confidence {example['confidence']:.2f}, evidence "
            f"{'verified' if example.get('evidence_verified', True) else 'NOT verbatim'})",
            "",
            f"> {example['text']}",
            "",
            "Raw model response for this post:",
            "",
            "```json",
            json.dumps(raw, indent=2, ensure_ascii=False) if raw else "(not in transcript)",
            "```",
            "",
        ])
    lines.extend(["## Validation against hand-labelled sample", ""])
    if context.get("evaluation"):
        from .evaluate import evaluation_markdown
        lines.extend(evaluation_markdown("Dataset sample", context["evaluation"]))
        lines.append("Gold labels are in `data/gold_labels.csv`; reviewers must confirm them "
                     "before submission.")
    else:
        lines.append("No gold-label file was supplied (`--gold`).")
    lines.extend(["", "## Challenge post", "",
                  f"> {CHALLENGE_POST}", "",
                  f"- Overall sentiment: **{challenge['overall_sentiment']}**",
                  f"- Emotions: {', '.join(challenge['emotions'])} "
                  f"(dominant: {challenge.get('dominant_emotion', 'n/a')})",
                  f"- Confidence: {challenge['confidence']:.2f}",
                  f"- Justification: {challenge['justification']}",
                  f"- Why not Neutral/mixed: {challenge.get('why_not_neutral_or_positive', 'n/a')}",
                  "", "### Aspect-level sentiment", ""])
    lines.extend(
        f"- {item['aspect']} — {item['sentiment']}"
        + (f", {item['emotion']}" if item.get("emotion") else "")
        + f" (evidence: “{item['evidence']}”)"
        for item in challenge["aspects"])
    challenge_record = next((r for r in reversed(records)
                             if r.get("operation") == "challenge-post"), None)
    lines.extend(["", "### Challenge JSON returned", "", "```json",
                  json.dumps(challenge, indent=2, ensure_ascii=False), "```", ""])
    if challenge_record:
        lines.extend(["### Challenge prompt", "", "```text",
                      challenge_record["prompt"], "```", ""])
    lines.extend(["## Sarcasm, slang, abbreviations, emojis and context", "", ROBUSTNESS_TEXT])
    if stress:
        from .evaluate import evaluation_markdown
        lines.extend(["### Stress test on purpose-written hard posts", "",
                      "| Post | Sentiment | Emotion | Theme | Conf. |",
                      "|------------------------------|----------|----------|--------------------|-----|"])
        stress_text = {p.post_id: p.text for p in stress["posts"]}
        for row in stress["results"]:
            lines.append(
                f"| {stress_text[row['post_id']]} | {row['sentiment']} | {row['emotion']} | "
                f"{row['topic']} | {row['confidence']:.2f} |".replace("\n", " "))
        lines.append("")
        if stress.get("evaluation"):
            lines.extend(evaluation_markdown("Stress test vs. expected labels",
                                             stress["evaluation"]))
    lines.extend(["## Visualizations", ""])
    for filename, caption in (
        ("sentiment_distribution.png", "Sentiment distribution"),
        ("emotion_distribution.png", "Emotion distribution"),
        ("frequent_themes.png", "Frequently discussed themes"),
        ("theme_sentiment.png", "Sentiment by theme"),
    ):
        lines.extend([f"![{caption}](charts/{filename})", ""])
    if context.get("evidence_images"):
        lines.extend(["## Evidence of execution on the Prayogshala Virtual Lab", "",
                      "Screenshots from the student's Prayogshala session (address bar "
                      "cropped) showing the account, the full command, and the completed "
                      "run.", ""])
        for caption, image_path in context["evidence_images"]:
            relative = os.path.relpath(image_path, output_dir).replace(os.sep, "/")
            lines.extend([f"![{caption}]({relative})", ""])
    lines.extend([
        "## Limitations",
        "",
        "Confidence is self-reported. The dataset is a historical, single-city sample and is "
        "not representative of all Airbnb guests or of social media at large. Labels come from "
        "one model at temperature 0, with no ensemble or repeated-run variance estimate. "
        "Gold labels cover a small sample and were drafted by a reviewer who should confirm "
        "them.",
        "",
    ])
    (output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _write_charts(output_dir / "charts", summary)
    return summary


def _write_charts(chart_dir: Path, summary: dict[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chart_dir.mkdir(parents=True, exist_ok=True)
    total = summary["post_count"]

    def bar(filename: str, title: str, values: dict[str, int], horizontal: bool = False) -> None:
        if not values:
            return
        labels, counts = zip(*values.items())
        figure, axis = plt.subplots(figsize=(9, max(4.5, 0.45 * len(labels) + 1.5)
                                             if horizontal else 5))
        if horizontal:
            bars = axis.barh(labels[::-1], counts[::-1], color="#4472C4")
            axis.set_xlabel("Posts")
        else:
            bars = axis.bar(labels, counts, color="#4472C4")
            axis.set_ylabel("Posts")
            axis.tick_params(axis="x", labelrotation=25)
        for rect, count in zip(bars, counts[::-1] if horizontal else counts):
            text = f" {count} ({count / total:.0%})"
            if horizontal:
                axis.annotate(text, (rect.get_width(), rect.get_y() + rect.get_height() / 2),
                              va="center", fontsize=9)
            else:
                axis.annotate(text, (rect.get_x() + rect.get_width() / 2, rect.get_height()),
                              ha="center", va="bottom", fontsize=9)
        axis.set_title(title)
        axis.margins(x=0.15 if horizontal else 0.02, y=0.12)
        figure.tight_layout()
        figure.savefig(chart_dir / filename, dpi=160)
        plt.close(figure)

    bar("sentiment_distribution.png", "Sentiment Distribution", summary["sentiment_counts"])
    bar("emotion_distribution.png", "Emotion Distribution",
        dict(sorted(summary["emotion_counts"].items(), key=lambda item: -item[1])))
    bar("frequent_themes.png", "Frequently Discussed Themes",
        {item["theme"]: item["count"] for item in summary["recurring_themes"]},
        horizontal=True)

    themes = list(summary["theme_counts"])[:10]
    if themes:
        figure, axis = plt.subplots(figsize=(9, max(4.5, 0.45 * len(themes) + 1.5)))
        left = [0] * len(themes)
        colors = {"Positive": "#4C9F70", "Neutral": "#B0B0B0", "Negative": "#D1495B"}
        for sentiment, color in colors.items():
            values = [summary["theme_by_sentiment"][t].get(sentiment, 0) for t in themes]
            axis.barh(themes[::-1], values[::-1], left=left[::-1], label=sentiment, color=color)
            left = [a + b for a, b in zip(left, values)]
        axis.set_xlabel("Posts")
        axis.set_title("Sentiment by Theme")
        axis.legend()
        figure.tight_layout()
        figure.savefig(chart_dir / "theme_sentiment.png", dpi=160)
        plt.close(figure)
