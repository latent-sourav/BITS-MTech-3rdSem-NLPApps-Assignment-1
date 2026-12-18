"""Aggregate analysis results and create machine-readable and visual reports."""

from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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
        "recurring_concerns": [
            {"theme": theme, "negative_post_count": count}
            for theme, count in negative_themes.most_common(10)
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
            "available timestamped posts; it is descriptive, not a causal trend."
        )
    else:
        summary["potentially_emerging_topics"] = []
        summary["emerging_topics_note"] = (
            "Not enough valid timestamps (20 required) to compare topic activity over time; "
            "recurring themes are reported instead."
        )
    return summary


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_results_csv(path: Path, results: list[dict[str, Any]]) -> None:
    fieldnames = ["post_id", "sentiment", "emotion", "topic", "evidence", "confidence"]
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)


def write_report(output_dir: Path, posts: list[Post], results: list[dict[str, Any]],
                 challenge: dict[str, Any], provider_name: str, model: str) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = build_summary(posts, results)
    _write_json(output_dir / "aggregate_summary.json", summary)
    _write_json(output_dir / "analysis_results.json", results)
    _write_json(output_dir / "challenge_analysis.json", challenge)
    write_results_csv(output_dir / "analysis_results.csv", results)
    post_by_id = {post.post_id: post for post in posts}
    selected_examples = []
    selected_ids: set[str] = set()
    for sentiment in ("Positive", "Negative", "Neutral"):
        match = next((row for row in results if row["sentiment"] == sentiment), None)
        if match:
            selected_examples.append(match)
            selected_ids.add(match["post_id"])
    for row in results:
        if len(selected_examples) == 5:
            break
        if row["post_id"] not in selected_ids:
            selected_examples.append(row)
            selected_ids.add(row["post_id"])
    examples = [
        {"text": post_by_id[row["post_id"]].text, **row}
        for row in selected_examples
    ]
    _write_json(output_dir / "representative_examples.json", examples)
    _write_json(output_dir / "post_cleaning_metadata.json", {
        "input_posts": len(posts),
        "processed_posts": len(results),
    })

    lines = [
        "# Social Media Sentiment and Emotion Analysis",
        "",
        f"- **Posts analyzed:** {summary['post_count']}",
        f"- **Provider/model:** {provider_name} / `{model}`",
        f"- **Overall sentiment:** {summary['dominant_sentiment']}",
        f"- **Dominant emotion:** {summary['dominant_emotion']}",
        "",
        "## Sentiment distribution",
        "",
    ]
    for label, percentage in summary["sentiment_percentages"].items():
        lines.append(f"- {label}: {percentage:.2f}% ({summary['sentiment_counts'][label]} posts)")
    lines.extend(["", "## Recurring themes", ""])
    lines.extend(
        f"- {item['theme']}: {item['count']} posts"
        for item in summary["recurring_themes"]
    )
    lines.extend(["", "## Recurring concerns", ""])
    if summary["recurring_concerns"]:
        lines.extend(
            f"- {item['theme']}: {item['negative_post_count']} negative posts"
            for item in summary["recurring_concerns"]
        )
    else:
        lines.append("- No negative themes were classified.")
    lines.extend(["", "## Potentially emerging topics", ""])
    if summary["potentially_emerging_topics"]:
        lines.extend(
            f"- {item['theme']}: {item['earlier_half_count']} earlier-half vs "
            f"{item['later_half_count']} later-half posts"
            for item in summary["potentially_emerging_topics"]
        )
    else:
        lines.append("- No topic increase could be identified.")
    lines.extend(["", summary["emerging_topics_note"], "", "## Representative posts", ""])
    for example in examples:
        lines.append(
            f"- **{example['post_id']}** ({example['sentiment']}, {example['emotion']}; "
            f"topic: {example['topic']}; confidence: {example['confidence']:.2f}): "
            f"“{example['text']}” Evidence: “{example['evidence']}”."
        )
    lines.extend(["", "## Challenge post", ""])
    lines.append(f"- Overall sentiment: **{challenge['overall_sentiment']}**")
    lines.append(f"- Emotions: {', '.join(challenge['emotions'])}")
    lines.append(f"- Confidence: {challenge['confidence']:.2f}")
    lines.append(f"- Justification: {challenge['justification']}")
    lines.extend(["", "### Aspect-level sentiment", ""])
    lines.extend(
        f"- {item['aspect']} — {item['sentiment']} (evidence: “{item['evidence']}”)"
        for item in challenge["aspects"]
    )
    lines.extend([
        "",
        "## Interpretation limitations",
        "",
        "Sarcasm, slang, abbreviations, emoji, missing context, and model bias can affect "
        "classification. Confidence is the model's self-assessment, not a calibrated "
        "probability. Review representative prompts and responses in "
        "`prompts_and_responses.jsonl` and manually validate examples before submission.",
    ])
    (output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _write_charts(output_dir / "charts", summary)
    return summary


def _write_charts(chart_dir: Path, summary: dict[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chart_dir.mkdir(parents=True, exist_ok=True)
    charts = [
        ("sentiment_distribution.png", "Sentiment Distribution", summary["sentiment_counts"]),
        ("emotion_distribution.png", "Emotion Distribution", summary["emotion_counts"]),
        (
            "frequent_themes.png",
            "Frequently Discussed Themes",
            {item["theme"]: item["count"] for item in summary["recurring_themes"]},
        ),
    ]
    for filename, title, values in charts:
        if not values:
            continue
        labels, counts = zip(*values.items())
        figure, axis = plt.subplots(figsize=(9, 5))
        axis.bar(labels, counts, color="#4472C4")
        axis.set_title(title)
        axis.set_ylabel("Posts")
        axis.tick_params(axis="x", labelrotation=25)
        figure.tight_layout()
        figure.savefig(chart_dir / filename, dpi=160)
        plt.close(figure)
