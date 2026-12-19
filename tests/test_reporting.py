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
            "dominant_emotion": "anger",
            "why_not_neutral_or_positive": "Severity outweighs praise.",
            "aspects": [
                {"aspect": "interface", "sentiment": "Positive", "emotion": "excitement",
                 "evidence": "cleaner"},
                {"aspect": "payment", "sentiment": "Negative", "emotion": "anger",
                 "evidence": "crashing"},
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

    def test_recurring_concern_needs_two_negative_posts(self):
        results = [
            {**self.results[1], "post_id": "p1", "topic": "noise and comfort"},
            {**self.results[1], "post_id": "p2", "topic": "noise and comfort"},
        ]
        summary = build_summary(self.posts, results)
        self.assertEqual(summary["recurring_concerns"][0]["negative_post_count"], 2)
        single = build_summary(self.posts, [self.results[0], self.results[1]])
        self.assertEqual(single["recurring_concerns"], [])
        self.assertEqual(len(single["single_mention_concerns"]), 1)

    def test_report_contains_prompt_raw_response_evaluation_and_observations(self):
        from social_analysis.evaluate import evaluate
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            raw = json.dumps({"results": [{**self.results[0]}, {**self.results[1]}]})
            record = {"operation": "posts:p1-p2", "prompt": "INSTR\nPosts JSON:\n[]",
                      "response": raw}
            (output_dir / "prompts_and_responses.jsonl").write_text(
                json.dumps(record) + "\n" + json.dumps(
                    {"operation": "challenge-post", "prompt": "CPROMPT", "response": "{}"}) + "\n",
                encoding="utf-8")
            gold = {"p1": {"sentiment": "Positive", "emotion": "joy", "theme": "", "notes": ""},
                    "p2": {"sentiment": "Neutral", "emotion": "frustration", "theme": "",
                           "notes": "mixed"}}
            write_report(output_dir, self.posts, self.results, self.challenge, "fake", "m",
                         {"topic": "T", "themes": ["a", "b"], "batch_size": 2,
                          "dataset_notes": "# Source\nSome dataset",
                          "cleaning_counts": {"rows_read": 2, "missing_text": 0,
                                              "duplicates": 0, "included": 2},
                          "evaluation": evaluate(self.results, gold)})
            report = (output_dir / "report.md").read_text()
            for needle in ("INSTR", "Some dataset", "Raw model response", "## Key observations",
                           "gold **Neutral**", "Why not Neutral/mixed", "CPROMPT",
                           "Sarcasm, slang"):
                self.assertIn(needle, report)
            self.assertIn("### Source", report)
            self.assertNotIn("\n# Source", report)
            self.assertTrue((output_dir / "evaluation.json").is_file())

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
            self.assertEqual(len(list((output_dir / "charts").glob("*.png"))), 4)


if __name__ == "__main__":
    unittest.main()
