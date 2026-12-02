"""Focused fixture and guard tests for the external full-tree ranker."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from collisionguard.aux_swerebench_ranker import (  # noqa: E402
    FEATURES,
    StageError,
    fit_pairwise,
    make_fixture,
    run_stage,
    score_paths,
    self_check,
    task_candidates,
    tree_digest,
    validate_stage,
)
from collisionguard.prestart_learned import sha256_file  # noqa: E402


class FixtureTests(unittest.TestCase):
    def test_fixture_validates_and_runs_without_real_stage(self):
        result = self_check()
        self.assertEqual(result["stage"]["fit_tasks"], 64)
        self.assertEqual(result["stage"]["check_tasks"], 32)
        self.assertEqual(len(result["model"]["coefficients"]), len(FEATURES))
        self.assertEqual(result["check"]["tasks"], 32)
        self.assertIn("all_reference_recall_at_5",
                      result["check"]["learned"])
        self.assertIn("conditional_in_tree_recall_at_5",
                      result["check"]["learned"])
        self.assertIn("passed", result["stage2_gate"])
        self.assertFalse(result["privacy"]["row_level_outputs"])
        text = json.dumps(result)
        self.assertNotIn("fixture-task-", text)
        self.assertNotIn("fixture/repo-", text)
        self.assertNotIn("src/auth.py", text)

    def test_unauthorized_stage_is_never_read(self):
        with tempfile.TemporaryDirectory() as temporary:
            stage, manifest, digest = make_fixture(temporary)
            with self.assertRaises(StageError):
                validate_stage(stage, manifest, digest, authorized=False)
            with self.assertRaises(StageError):
                run_stage(stage, manifest, digest, authorized=False)

    def test_bad_manifest_hash_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            stage, manifest, _digest = make_fixture(temporary)
            with self.assertRaises(StageError):
                validate_stage(stage, manifest, "0" * 64, authorized=True)

    def test_repository_overlap_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            stage, manifest_path, digest = make_fixture(temporary)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["repositories_disjoint"] = False
            manifest_path.write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                encoding="utf-8")
            new_digest = sha256_file(manifest_path)
            with self.assertRaises(StageError):
                validate_stage(stage, manifest_path, new_digest,
                               authorized=True)

    def test_tree_digest_matches_fixture_inventory(self):
        with tempfile.TemporaryDirectory() as temporary:
            stage, manifest_path, digest = make_fixture(temporary)
            validated = validate_stage(stage, manifest_path, digest,
                                       authorized=True)
            row = validated["fit"][0]
            self.assertEqual(tree_digest(row["tree_paths"]),
                             row["tree_sha256"])


class FeatureTests(unittest.TestCase):
    def _row(self):
        return {
            "task_id": "fixture-task-000",
            "split": "fit",
            "repo": "fixture/repo-000",
            "base_commit": "0" * 40,
            "tree_sha256": tree_digest(
                ["src/auth.py", "src/billing.py", "tests/test_auth.py"]),
            "tree_paths": ["src/auth.py", "src/billing.py",
                           "tests/test_auth.py"],
            "task_text": "Fix login in src/auth.py",
            "changed_paths": ["src/auth.py"],
            "language": "Python",
        }

    def test_changed_paths_do_not_change_features(self):
        row = self._row()
        first = task_candidates(row)
        row["changed_paths"] = ["src/billing.py"]
        second = task_candidates(row)
        self.assertEqual(
            [item["vector"] for item in first["rows"]],
            [item["vector"] for item in second["rows"]])
        self.assertEqual(len(first["rows"][0]["vector"]), len(FEATURES))

    def test_pairwise_fit_scores_full_tree(self):
        rows = []
        shortlists = {}
        for index in range(4):
            row = self._row()
            row["task_id"] = f"fixture-task-{index:03d}"
            row["task_text"] = f"Fix login variant {index} in src/auth.py"
            rows.append(row)
            shortlists[row["task_id"]] = task_candidates(row)
        model = fit_pairwise(rows, shortlists)
        top5 = score_paths(shortlists[rows[0]["task_id"]], model)
        self.assertTrue(1 <= len(top5) <= 5)
        self.assertEqual(len(model["coefficients"]), len(FEATURES))


if __name__ == "__main__":
    unittest.main()
