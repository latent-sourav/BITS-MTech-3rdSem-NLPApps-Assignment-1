import json
import tempfile
import unittest
from pathlib import Path

from social_analysis.data import Post
from social_analysis.reporting import build_summary, write_report


class ReportingTests(unittest.TestCase):
    def setUp(self):
        self.posts = [
            Post("p1", "Interface is smooth", "2025-01-01T10:00:00Z"),
            Post("p2", "Payment is broken", "2025-01-02T10:00:00Z"),
        ]
        self.results = [
            {
                "post_id": "p1",
                "sentiment": "Positive",
                "emotion": "joy",
                "topic": "interface",
                "evidence": "smooth",
                "confidence": 0.8,
            },
            {
                "post_id": "p2",
                "sentiment": "Negative",
                "emotion": "frustration",
                "topic": "payments",
                "evidence": "broken",
                "confidence": 0.9,
            },
        ]
        self.challenge = {
            "overall_sentiment": "Negative",
            "emotions": ["excitement", "anger"],
            "aspects": [
                {"aspect": "interface", "sentiment": "Positive", "evidence": "cleaner"},
                {"aspect": "payment", "sentiment": "Negative", "evidence": "crashing"},
            ],
            "confidence": 0.9,
            "justification": "The functional failures dominate.",
        }

    def test_summary_percentages_and_timestamp_caveat(self):
        summary = build_summary(self.posts, self.results)
        self.assertEqual(sum(summary["sentiment_percentages"].values()), 100)
        self.assertEqual(summary["dominant_emotion"], "joy")
        self.assertEqual(summary["potentially_emerging_topics"], [])
        self.assertIn("20 required", summary["emerging_topics_note"])

    def test_theme_counts_are_case_normalized(self):
        results = [
            {**self.results[0], "topic": "Cleanliness and Location"},
            {**self.results[1], "topic": " cleanliness and location "},
        ]
        summary = build_summary(self.posts, results)
        self.assertEqual(
            summary["recurring_themes"],
            [{"theme": "cleanliness and location", "count": 2}],
        )

    def test_writes_machine_readable_report_and_three_charts(self):
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            write_report(
                output_dir,
                self.posts,
                self.results,
                self.challenge,
                "fake",
                "offline-test",
            )

            self.assertEqual(
                json.loads((output_dir / "analysis_results.json").read_text())[0]["post_id"],
                "p1",
            )
            self.assertTrue((output_dir / "aggregate_summary.json").is_file())
            self.assertTrue((output_dir / "challenge_analysis.json").is_file())
            self.assertTrue((output_dir / "analysis_results.csv").is_file())
            examples = json.loads((output_dir / "representative_examples.json").read_text())
            self.assertEqual(len(examples), 2)
            self.assertIn("text", examples[0])
            self.assertTrue((output_dir / "report.md").is_file())
            self.assertEqual(len(list((output_dir / "charts").glob("*.png"))), 3)


if __name__ == "__main__":
    unittest.main()
