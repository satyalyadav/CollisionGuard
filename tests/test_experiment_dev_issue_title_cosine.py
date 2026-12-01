"""Tests for the fixed issue-title cosine scorer."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import experiment_dev_issue_title_cosine as experiment


class IssueTitleCosineTests(unittest.TestCase):
    def test_vectorizer_fits_only_combined_training_fold_titles(self):
        train = [
            {"title_a": "Alpha shared", "title_b": "Beta parser"},
            {"title_a": "Alpha cache", "title_b": "Gamma parser"},
        ]
        held_out = [
            {"title_a": "Quasar-only token", "title_b": "Alpha parser"},
        ]

        vectorizer, scores = experiment.score_fold(train, held_out)

        self.assertIn("alpha", vectorizer.vocabulary_)
        self.assertIn("beta", vectorizer.vocabulary_)
        self.assertNotIn("quasar", vectorizer.vocabulary_)
        self.assertEqual(len(scores), 1)
        self.assertGreaterEqual(scores[0], 0.0)
        self.assertLessEqual(scores[0], 1.0)


if __name__ == "__main__":
    unittest.main()
