import tempfile
import unittest
from pathlib import Path

from social_analysis.evaluate import evaluate, load_gold


class EvaluateTests(unittest.TestCase):
    def test_gold_agreement_and_disagreements(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gold.csv"
            path.write_text(
                "post_id,sentiment,emotion,theme,notes\n"
                "a,positive,Joy,cleanliness,\n"
                "b,Negative,anger,,sarcasm\n"
                "missing,Positive,joy,,\n", encoding="utf-8")
            gold = load_gold(path)
        results = [
            {"post_id": "a", "sentiment": "Positive", "emotion": "joy",
             "topic": "cleanliness", "evidence": "x"},
            {"post_id": "b", "sentiment": "Positive", "emotion": "joy",
             "topic": "other", "evidence": "Great, again"},
        ]
        summary = evaluate(results, gold)
        self.assertEqual(summary["matched_posts"], 2)
        self.assertEqual(summary["metrics"]["sentiment"]["accuracy"], 0.5)
        self.assertEqual(summary["metrics"]["theme"]["compared"], 1)
        self.assertEqual(summary["disagreements"][0]["note"], "sarcasm")


if __name__ == "__main__":
    unittest.main()
