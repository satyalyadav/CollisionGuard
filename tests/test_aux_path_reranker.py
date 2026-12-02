"""Focused tests for the fixed-shortlist auxiliary-path reranker."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from collisionguard.aux_path_reranker import (  # noqa: E402
    FEATURES,
    _fit_reranker,
    _rerank,
    _task_localization,
    build_shortlist,
    load_protocol,
    load_repo_data,
    self_check,
)


class ShortlistTests(unittest.TestCase):
    def setUp(self):
        self.paths = [
            "src/auth.py", "src/billing.py", "tests/test_auth.py",
            "docs/readme.md", "src/parse/config.py",
        ]
        self.tree = set(self.paths)

    def test_shortlist_is_dense_and_finds_explicit_path(self):
        shortlist = build_shortlist(
            "Fix login token in src/auth.py and tests/test_auth.py",
            self.paths, self.tree)
        self.assertTrue(shortlist["entries"])
        self.assertEqual(len(shortlist["entries"][0]["features"]), len(FEATURES))
        paths = [entry["path"] for entry in shortlist["entries"]]
        self.assertIn("src/auth.py", paths)
        self.assertIn("tests/test_auth.py", paths)

    def test_localization_ceiling(self):
        shortlist = build_shortlist(
            "Fix auth login in src/auth.py", self.paths, self.tree)
        result = _task_localization(
            shortlist, {"src/auth.py", "src/billing.py"}, self.tree)
        self.assertEqual(result["available"], 2)
        self.assertGreaterEqual(result["shortlist_coverage"], 0.0)
        self.assertLessEqual(result["oracle_top5_recall"], 1.0)
        self.assertLessEqual(result["fixed_top5_precision"], 1.0)

    def test_reranker_fit_and_top5(self):
        rows = []
        for index in range(4):
            rows.append({
                "instance_id": f"r{index}",
                "repo": f"owner/r{index}",
                "task_a": f"Fix auth login variant {index}",
                "task_b": f"Update billing variant {index}",
                "title_key": f"t{index}",
                "tree_paths": self.paths,
                "tree_set": self.tree,
                "changed": {
                    "a": {"src/auth.py"},
                    "b": {"src/billing.py"},
                },
            })
        shortlists = {}
        for row in rows:
            for side in ("a", "b"):
                shortlists[(row["instance_id"], side)] = build_shortlist(
                    row["task_" + side], self.paths, self.tree)
        model, scaler, info = _fit_reranker(
            rows, {row["instance_id"]: 1 for row in rows},
            shortlists, list(range(len(rows))))
        self.assertGreater(info["training_tasks"], 0)
        top5 = _rerank(shortlists[("r0", "a")], model, scaler)
        self.assertTrue(1 <= len(top5) <= 5)


class GuardTests(unittest.TestCase):
    def test_repo_data_loader_keeps_allowed_ids_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "repo.jsonl"
            rows = [
                {"instance_id": "dev-1", "status": "ok"},
                {"instance_id": "sealed-1", "status": "ok"},
                {"instance_id": "other-1", "status": "ok"},
            ]
            path.write_text("\n".join(json.dumps(row) for row in rows) + "\n",
                            encoding="utf-8")
            loaded, audit = load_repo_data(path, {"dev-1"})
            self.assertEqual(set(loaded), {"dev-1"})
            self.assertEqual(audit["seen"], 1)
            self.assertNotIn("sealed-1", loaded)

    def test_protocol_digest_rejects_edit(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "protocol.json"
            path.write_text(json.dumps({
                "protocol_version": "aux-path-reranker-dev-1",
                "protocol_sha256": "bad"}), encoding="utf-8")
            with self.assertRaises(Exception):
                load_protocol(path)


class SmokeTests(unittest.TestCase):
    def test_fixture_runs_without_labels(self):
        result = self_check()
        self.assertEqual(result["feature_width"], len(FEATURES))
        self.assertGreater(result["shortlist_entries"], 0)


if __name__ == "__main__":
    unittest.main()
