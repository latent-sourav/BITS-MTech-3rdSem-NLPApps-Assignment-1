"""Compare model labels with a small hand-labelled (gold) sample."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Any


def load_gold(path: Path) -> dict[str, dict[str, str]]:
    """Read post_id,sentiment,emotion,theme,notes rows. Blank cells mean 'not labelled'."""
    gold: dict[str, dict[str, str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            post_id = (row.get("post_id") or "").strip()
            if not post_id:
                continue
            gold[post_id] = {
                key: (row.get(key) or "").strip().casefold() if key != "sentiment"
                else (row.get(key) or "").strip().capitalize()
                for key in ("sentiment", "emotion", "theme")
            }
            gold[post_id]["notes"] = (row.get("notes") or "").strip()
    return gold


def evaluate(results: list[dict[str, Any]], gold: dict[str, dict[str, str]]) -> dict[str, Any]:
    by_id = {row["post_id"]: row for row in results}
    scored = [post_id for post_id in gold if post_id in by_id]
    fields = {"sentiment": "sentiment", "emotion": "emotion", "theme": "topic"}
    summary: dict[str, Any] = {
        "labelled_posts": len(gold),
        "matched_posts": len(scored),
        "metrics": {},
        "sentiment_confusion": {},
        "disagreements": [],
    }
    confusion: Counter[tuple[str, str]] = Counter()
    for gold_key, result_key in fields.items():
        total = agree = 0
        for post_id in scored:
            expected = gold[post_id][gold_key]
            if not expected:
                continue
            predicted = by_id[post_id][result_key]
            predicted = predicted if gold_key == "sentiment" else predicted.casefold()
            total += 1
            if predicted == expected:
                agree += 1
            else:
                summary["disagreements"].append({
                    "post_id": post_id,
                    "field": gold_key,
                    "gold": expected,
                    "model": predicted,
                    "evidence": by_id[post_id]["evidence"],
                    "note": gold[post_id]["notes"],
                })
            if gold_key == "sentiment":
                confusion[(expected, predicted)] += 1
        summary["metrics"][gold_key] = {
            "compared": total,
            "agreed": agree,
            "accuracy": round(agree / total, 3) if total else None,
        }
    summary["sentiment_confusion"] = {
        f"gold={g} -> model={m}": count for (g, m), count in sorted(confusion.items())
    }
    return summary


def evaluation_markdown(title: str, evaluation: dict[str, Any]) -> list[str]:
    lines = [f"### {title}", "",
             f"{evaluation['matched_posts']} of {evaluation['labelled_posts']} hand-labelled "
             "posts were compared with the model output.", "",
             "| Field | Compared | Agreed | Agreement |", "|---|---|---|---|"]
    for field, metric in evaluation["metrics"].items():
        accuracy = "n/a" if metric["accuracy"] is None else f"{metric['accuracy']:.0%}"
        lines.append(f"| {field} | {metric['compared']} | {metric['agreed']} | {accuracy} |")
    lines.append("")
    if evaluation["sentiment_confusion"]:
        lines.append("Sentiment gold-vs-model counts: " + "; ".join(
            f"{key}: {count}" for key, count in evaluation["sentiment_confusion"].items()) + ".")
        lines.append("")
    if evaluation["disagreements"]:
        lines.extend(["Disagreements (candidates for error analysis):", ""])
        for item in evaluation["disagreements"]:
            lines.append(
                f"- `{item['post_id']}` {item['field']}: gold **{item['gold']}**, model "
                f"**{item['model']}** (model evidence: “{item['evidence']}”)"
                + (f" — reviewer note: {item['note']}" if item["note"] else "")
            )
        lines.append("")
    return lines
