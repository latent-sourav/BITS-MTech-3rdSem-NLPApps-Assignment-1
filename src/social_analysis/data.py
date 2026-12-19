"""Input loading and conservative social-media text cleaning."""

from __future__ import annotations

import csv
import html
import re
from dataclasses import dataclass
from pathlib import Path

_URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_MENTION = re.compile(r"(?<![\w@])@[\w]+", re.UNICODE)
_HTML_TAG = re.compile(r"</?[A-Za-z][^<>]*>")
_CONTROL = re.compile(r"[\u200b\u200e\u200f\ufeff]")
_NULL_VALUES = {"", "na", "n/a", "null", "none", "nan"}


@dataclass(frozen=True)
class Post:
    post_id: str
    text: str
    created_at: str | None = None


def clean_text(text: str) -> str:
    """Remove HTML tags, URLs and mentions while retaining hashtags, emoji, and punctuation."""
    cleaned = html.unescape(text)
    cleaned = _HTML_TAG.sub(" ", cleaned)
    cleaned = _URL.sub(" ", cleaned)
    cleaned = _MENTION.sub(" ", cleaned)
    cleaned = _CONTROL.sub("", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def load_posts(csv_path: Path) -> tuple[list[Post], dict[str, int]]:
    """Load posts, drop empty/duplicate content, and report cleaning counts."""
    counts = {"rows_read": 0, "missing_text": 0, "duplicates": 0, "included": 0}
    posts: list[Post] = []
    seen_text: set[str] = set()
    seen_ids: set[str] = set()

    with csv_path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or "text" not in reader.fieldnames:
            raise ValueError("CSV must contain a 'text' column.")

        for row_number, row in enumerate(reader, start=2):
            counts["rows_read"] += 1
            raw_text = (row.get("text") or "").strip()
            if raw_text.casefold() in _NULL_VALUES:
                counts["missing_text"] += 1
                continue

            cleaned = clean_text(raw_text)
            if not cleaned or cleaned.casefold() in _NULL_VALUES:
                counts["missing_text"] += 1
                continue

            dedupe_key = cleaned.casefold()
            if dedupe_key in seen_text:
                counts["duplicates"] += 1
                continue
            seen_text.add(dedupe_key)

            post_id = (row.get("post_id") or "").strip() or f"post-{row_number - 1:04d}"
            if post_id in seen_ids:
                raise ValueError(f"Duplicate post_id {post_id!r} at CSV row {row_number}.")
            seen_ids.add(post_id)
            created_at = (row.get("created_at") or "").strip() or None
            posts.append(Post(post_id=post_id, text=cleaned, created_at=created_at))

    counts["included"] = len(posts)
    if not posts:
        raise ValueError(f"No usable posts found in {csv_path}.")
    return posts, counts
