"""Tests for the fixed issue-title cosine scorer."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import experiment_dev_issue_title_cosine as experiment
from evaltools import sealed


class IssueTitleCosineTests(unittest.TestCase):
    def test_metadata_validation_rejects_wrong_repository_for_frozen_pair(self):
        rows = [{
            "instance_id": "pair-%02d" % index,
            "repo": "owner/repo-%02d" % index,
            "label": index % 2,
        } for index in range(40)]
        manifest = sealed.freeze(
            rows, source="synthetic", frozen_at="2026-12-01T00:00:00+00:00")

        dev_ids = experiment.development_ids({"pairs": rows}, manifest)

        self.assertEqual(dev_ids, set(manifest["dev_ids"]))
        changed = [dict(row) for row in rows]
        changed[0]["repo"] = "owner/reassigned-repository"
        with self.assertRaises(sealed.SealedSplitError):
            experiment.development_ids({"pairs": changed}, manifest)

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
