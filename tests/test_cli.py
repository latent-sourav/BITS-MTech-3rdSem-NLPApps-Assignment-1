import argparse
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from social_analysis.cli import run


class FakeProvider:
    name = "fake"
    model = "offline-test"

    def __init__(self):
        self.calls = 0

    def generate(self, prompt):
        self.calls += 1
        if "Posts JSON:\n" in prompt:
            posts_json = prompt.split("Posts JSON:\n", 1)[1]
            posts = json.loads(posts_json)
            results = []
            for post in posts:
                results.append({
                    "post_id": post["post_id"],
                    "sentiment": "Negative",
                    "emotion": "frustration",
                    "topic": "service and support",
                    "evidence": post["text"],
                    "confidence": 0.8,
                })
            return json.dumps({"results": results})
        return json.dumps({
            "overall_sentiment": "Negative",
            "emotions": ["excitement", "anger"],
            "dominant_emotion": "anger",
            "why_not_neutral_or_positive": "Payment failure outweighs the UI praise.",
            "aspects": [
                {"aspect": "interface", "sentiment": "Positive", "emotion": "excitement",
                 "evidence": "cleaner"},
                {"aspect": "payments", "sentiment": "Negative", "emotion": "anger",
                 "evidence": "crashing"},
            ],
            "confidence": 0.9,
            "justification": "Payment and support failures outweigh interface praise.",
        })


class CliSmokeTests(unittest.TestCase):
    def test_run_writes_full_outputs_and_prompt_transcripts_without_api(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            csv_path = root / "posts.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=["post_id", "text"])
                writer.writeheader()
                writer.writerows(
                    {"post_id": f"p{index:03d}", "text": f"Sample post number {index}"}
                    for index in range(100)
                )
            provider = FakeProvider()
            args = argparse.Namespace(
                input=csv_path,
                topic="Example app",
                provider="gemini",
                output_dir=root / "reports",
                batch_size=25,
                allow_small=False,
                resume=False,
            )

            with patch("social_analysis.cli.create_provider", return_value=provider):
                run(args)

            output_dir = root / "reports"
            results = json.loads((output_dir / "analysis_results.json").read_text())
            transcript = (output_dir / "prompts_and_responses.jsonl").read_text().splitlines()
            self.assertEqual(len(results), 100)
            self.assertEqual(provider.calls, 5)
            self.assertEqual(len(transcript), 5)
            self.assertEqual(
                len(json.loads((output_dir / "representative_examples.json").read_text())),
                5,
            )
            self.assertTrue((output_dir / "report.md").is_file())
            self.assertEqual(len(list((output_dir / "charts").glob("*.png"))), 4)

    def test_report_only_rebuilds_with_charts_and_evidence_without_api(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            csv_path = root / "posts.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=["post_id", "text"])
                writer.writeheader()
                writer.writerows(
                    {"post_id": f"p{index:03d}", "text": f"Sample post number {index}"}
                    for index in range(100)
                )
            shot = root / "shot.png"
            Image.new("RGB", (10, 10)).save(shot)
            base = dict(input=csv_path, topic="Example app", provider="gemini",
                        output_dir=root / "reports", batch_size=25, allow_small=False,
                        resume=False)
            with patch("social_analysis.cli.create_provider", return_value=FakeProvider()):
                run(argparse.Namespace(**base))
            (root / "reports" / "report.md").unlink()
            with patch("social_analysis.cli.create_provider") as create:
                run(argparse.Namespace(**{**base, "report_only": True,
                                          "evidence_image": [str(shot)]}))
            create.assert_not_called()
            report = (root / "reports" / "report.md").read_text()
            self.assertIn("## Visualizations", report)
            self.assertIn("![Sentiment distribution](charts/sentiment_distribution.png)", report)
            self.assertIn("## Evidence of execution", report)
            self.assertIn("../shot.png", report)
            self.assertIn("100 of 100 evidence quotes (100.0%)", report)

    def test_assignment_run_rejects_fewer_than_100_posts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            csv_path = root / "posts.csv"
            csv_path.write_text("post_id,text\np1,Only one post\n", encoding="utf-8")
            args = argparse.Namespace(
                input=csv_path,
                topic="Example app",
                provider="gemini",
                output_dir=root / "reports",
                batch_size=25,
                allow_small=False,
                resume=False,
            )

            with patch("social_analysis.cli.create_provider") as create_provider:
                with self.assertRaisesRegex(ValueError, "at least 100"):
                    run(args)
            create_provider.assert_not_called()


if __name__ == "__main__":
    unittest.main()
