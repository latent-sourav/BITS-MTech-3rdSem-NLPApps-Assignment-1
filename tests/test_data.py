import csv
import tempfile
import unittest
from pathlib import Path

from social_analysis.data import clean_text, load_posts


class CleanTextTests(unittest.TestCase):
    def test_removes_urls_and_mentions_but_preserves_hashtags_and_emoji(self):
        self.assertEqual(
            clean_text("Nice work @team! See https://example.com #Launch 🚀"),
            "Nice work ! See #Launch 🚀",
        )

    def test_strips_html_tags_but_keeps_less_than_heart(self):
        self.assertEqual(clean_text("Nice.<br/>Clean <b>room</b> <3"), "Nice. Clean room <3")

    def test_load_posts_counts_missing_and_duplicate_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "posts.csv"
            with path.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=["post_id", "text"])
                writer.writeheader()
                writer.writerows([
                    {"post_id": "1", "text": "Great service! #thanks"},
                    {"post_id": "2", "text": "great service! #thanks"},
                    {"post_id": "3", "text": "  "},
                    {"post_id": "4", "text": "Another useful post"},
                ])

            posts, counts = load_posts(path)

        self.assertEqual([post.post_id for post in posts], ["1", "4"])
        self.assertEqual(counts, {
            "rows_read": 4,
            "missing_text": 1,
            "duplicates": 1,
            "included": 2,
        })


if __name__ == "__main__":
    unittest.main()
