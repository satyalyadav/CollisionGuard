"""Focused tests for the development-only prestart learned model."""

import hashlib
import json
import sys
import joblib
import tarfile
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from collisionguard.prestart_learned import (  # noqa: E402
    GuardError,
    LEGACY_FORMAT,
    PrestartModel,
    ProtocolError,
    SnapshotIndex,
    attach_dev_labels,
    build_localization,
    canonical_json,
    expected_top_capture,
    explicit_mentions,
    fit_final_model,
    load_dev_cohort,
    quantiles_from_scores,
    load_protocol,
    localize_pair,
    make_folds,
    run_pipeline,
    smoke,
    text_scalars,
)
from evaltools import sealed  # noqa: E402


def _table_body_sha(table):
    body = {key: value for key, value in table.items()
            if key not in ("table_sha256", "built_at")}
    return hashlib.sha256(canonical_json(body)).hexdigest()


def _row(index, label="clean", repo=None):
    repo = repo or f"owner/repo-{index:03d}"
    return {
        "instance_id": f"nc-test-{index:03d}",
        "repo": repo,
        "label": label,
        "title_a": f"PR title {index}",
        "title_b": f"PR title {index}b",
        "issue_title_a": f"Issue title {index}",
        "issue_title_b": f"Issue title {index}b",
        "issue_body_a": f"Body for task {index} in src/module_{index}.py",
        "issue_body_b": f"Body for task {index} in tests/test_{index}.py",
        "issue_created_a": f"2025-01-{index + 1:02d}T00:00:00Z",
        "issue_created_b": f"2025-01-{index + 1:02d}T01:00:00Z",
        "created_a": f"2025-02-{index + 1:02d}T00:00:00Z",
        "created_b": f"2025-02-{index + 1:02d}T01:00:00Z",
        "language": "Python",
        "agent_a": "Codex",
        "agent_b": "Claude",
        "stratum": "cross",
    }


def _write_inputs(directory):
    rows = [_row(index, "conflict" if index % 2 == 0 else "clean")
            for index in range(8)]
    freeze_rows = [{"instance_id": row["instance_id"], "repo": row["repo"],
                    "label": 1 if row["label"] == "conflict" else 0}
                   for row in rows]
    manifest = None
    for attempt in range(100):
        try:
            manifest = sealed.freeze(
                freeze_rows, fraction=0.5, salt=f"test-salt-{attempt}",
                source="fixture", frozen_at="2026-01-01T00:00:00Z")
            break
        except sealed.SealedSplitError:
            continue
    if manifest is None:
        raise AssertionError("fixture could not produce both split sides")
    dev_ids = set(manifest["dev_ids"])
    table = {
        "protocol_version": "test",
        "source": "fixture",
        "counts": {},
        "pairs": rows,
    }
    table["table_sha256"] = _table_body_sha(table)
    stage_rows = []
    for index, row in enumerate(rows):
        stage_rows.append({
            "instance_id": row["instance_id"],
            "repo": row["repo"],
            "task_a_id": f"pr:{index * 2}",
            "task_b_id": f"pr:{index * 2 + 1}",
            "stage_status": "ready",
            "anchor_commit": hashlib.sha1(
                f"a{index}".encode()).hexdigest(),
            "tree_oid": hashlib.sha1(f"t{index}".encode()).hexdigest(),
            "snapshot_kind": "tar",
            "snapshot_path": f"snapshots/{index}.tar",
            "snapshot_sha256": hashlib.sha256(
                f"s{index}".encode()).hexdigest(),
        })
    stage = {
        "schema": "source-snapshot-stage-v1",
        "table_sha256": table["table_sha256"],
        "pairs": stage_rows,
    }
    sealed_path = directory / "sealed.json"
    table_path = directory / "table.json"
    stage_path = directory / "stage.json"
    sealed_path.write_text(json.dumps(manifest), encoding="utf-8")
    table_path.write_text(json.dumps(table), encoding="utf-8")
    stage_path.write_text(json.dumps(stage), encoding="utf-8")
    return sealed_path, table_path, stage_path, dev_ids, manifest


def _repo(root, tasks):
    (root / "src").mkdir(parents=True)
    (root / "tests").mkdir(parents=True)
    (root / "src" / "auth.py").write_text(
        "def login(user, token):\n    return user\n", encoding="utf-8")
    (root / "src" / "billing.py").write_text(
        "def charge(amount):\n    return amount\n", encoding="utf-8")
    (root / "tests" / "test_auth.py").write_text(
        "def test_login():\n    assert True\n", encoding="utf-8")
    (root / "README.md").write_text("# repo\n", encoding="utf-8")
    return root


class GuardTests(unittest.TestCase):
    def test_only_dev_ids_are_materialized(self):
        with tempfile.TemporaryDirectory() as temporary:
            sealed_path, table_path, stage_path, dev_ids, manifest = \
                _write_inputs(Path(temporary))
            records, audit = load_dev_cohort(
                table_path, sealed_path, stage_path)
            ids = {row["instance_id"] for row in records}
            self.assertTrue(ids <= dev_ids)
            self.assertFalse(ids & set(manifest["test_ids"]))
            self.assertTrue(all(row["label"] is None for row in records))
            self.assertEqual(audit["test_ids"], len(manifest["test_ids"]))
            labels = attach_dev_labels(records, table_path, sealed_path)
            self.assertEqual(set(labels), ids)

    def test_test_id_cannot_receive_a_label(self):
        with tempfile.TemporaryDirectory() as temporary:
            sealed_path, table_path, stage_path, _dev, manifest = \
                _write_inputs(Path(temporary))
            if not manifest["test_ids"]:
                self.skipTest("fixture has no sealed IDs")
            records = [{"instance_id": manifest["test_ids"][0],
                        "repo": "owner/test"}]
            with self.assertRaises(GuardError):
                attach_dev_labels(records, table_path, sealed_path)

    def test_protocol_digest_detects_an_edit(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "protocol.json"
            body = {"protocol_version": "prestart-learned-dev-1",
                    "protocol_sha256": "x"}
            path.write_text(json.dumps(body), encoding="utf-8")
            with self.assertRaises(ProtocolError):
                load_protocol(path)


class SnapshotFeatureTests(unittest.TestCase):
    def test_explicit_paths_and_localization(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = _repo(Path(temporary), None)
            index = SnapshotIndex.from_directory(root)
            self.assertEqual(index.file_count, 4)
            explicit, count = explicit_mentions(
                "Fix `src/auth.py` and tests/test_auth.py", index)
            self.assertGreaterEqual(count, 2)
            self.assertEqual(explicit, {"src/auth.py", "tests/test_auth.py"})
            path_row = localize_pair(
                "Fix login token in src/auth.py and tests/test_auth.py",
                "Update auth tests in tests/test_auth.py", index)
            self.assertIn("src/auth.py", path_row["shared_top5"])
            self.assertEqual(path_row["explicit_shared"], 1.0)
            self.assertGreater(path_row["topk_weighted_overlap"], 0.0)
            other = localize_pair(
                "Fix login token in src/auth.py",
                "Change billing amount in src/billing.py", index)
            self.assertEqual(other["explicit_shared"], 0.0)
            self.assertLess(other["topk_weighted_overlap"],
                            path_row["topk_weighted_overlap"])

    def test_archive_matches_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = _repo(Path(temporary) / "repo", None)
            archive_path = Path(temporary) / "repo.tar"
            with tarfile.open(archive_path, "w") as archive:
                for path in sorted(root.rglob("*")):
                    if path.is_file():
                        archive.add(path,
                                    arcname=path.relative_to(root).as_posix())
            digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
            directory = SnapshotIndex.from_directory(root)
            archive = SnapshotIndex.from_archive(archive_path, digest)
            self.assertEqual(directory.file_count, archive.file_count)
            self.assertEqual({item.path for item in directory.files},
                             {item.path for item in archive.files})
            with self.assertRaises(Exception):
                SnapshotIndex.from_archive(archive_path, "0" * 64)


class FoldTests(unittest.TestCase):
    def test_shared_title_is_never_split(self):
        records = []
        labels = {}
        for index in range(6):
            instance = f"row-{index}"
            records.append({
                "instance_id": instance,
                "repo": f"owner/repo-{index}",
                "task_a": f"task {index}",
                "task_b": f"other {index}",
                "title_key": "shared-title" if index < 2 else f"title-{index}",
            })
            labels[instance] = index % 2
        folds, _ = make_folds(records, labels, n_splits=5, seed=0)
        for train, test in folds:
            train_titles = {records[i]["title_key"] for i in train}
            test_titles = {records[i]["title_key"] for i in test}
            self.assertFalse(train_titles & test_titles)
            train_repos = {records[i]["repo"] for i in train}
            test_repos = {records[i]["repo"] for i in test}
            self.assertFalse(train_repos & test_repos)

    def test_tie_aware_budget(self):
        result = expected_top_capture([1, 0, 0, 0], [0.5, 0.5, 0.1, 0.1], 0.5)
        self.assertEqual(result["pairs"], 2)
        self.assertEqual(result["expected_conflicts"], 1.0)
        self.assertEqual(result["precision"], 0.5)
        self.assertEqual(result["recall"], 1.0)


class ModelTests(unittest.TestCase):
    def _records(self, root):
        records, labels = [], {}
        for index in range(10):
            repo = _repo(root / f"repo-{index}", None)
            instance = f"nc-smoke-{index:02d}"
            conflict = index % 2 == 0
            records.append({
                "instance_id": instance,
                "repo": f"owner/repo-{index}",
                "label": None,
                "task_a": (f"Fix login token src/auth.py tests/test_auth.py "
                           f"variant {index}"),
                "task_b": (f"Update auth tests src/auth.py variant {index}"
                           if conflict else
                           f"Change billing src/billing.py variant {index}"),
                "title_key": f"title-{index}",
                "language": "Python",
                "agent_a": "Codex",
                "agent_b": "Codex" if index % 3 else "Claude",
                "stratum": "same" if index % 3 else "cross",
                "strict": True,
                "snapshot_path": str(repo),
                "snapshot_sha256": None,
                "snapshot_kind": "directory",
                "anchor_commit": None,
                "tree_oid": None,
            })
            labels[instance] = int(conflict)
        return records, labels

    def test_artifact_roundtrip_and_privacy(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            records, labels = self._records(root)
            path_rows, scalars, _ = build_localization(records)
            protocol = {"protocol_sha256": "fixture", "base_commit": "fixture"}
            model = fit_final_model(
                records, labels, path_rows, scalars,
                quantiles_from_scores([0.5] * len(records)),
                protocol, {"table_sha256": "fixture",
                           "sealed_manifest_sha256": "fixture",
                           "stage_manifest_sha256": "fixture"})
            artifact = root / "model.joblib"
            model.save(artifact)
            blob = artifact.read_bytes()
            document = joblib.load(artifact)
            self.assertNotIn("oof_scores", document)
            self.assertFalse(document["row_scores_stored"])
            self.assertLessEqual(len(document["score_quantiles"]), 15)
            self.assertTrue(document["trusted_joblib_caveat"])
            for row in records:
                self.assertNotIn(row["instance_id"].encode(), blob)
                self.assertNotIn(row["repo"].encode(), blob)
                self.assertNotIn(row["task_a"][:30].encode(), blob)
            loaded = PrestartModel.load(artifact)
            result = loaded.score(records[0]["task_a"], records[0]["task_b"],
                                  records[0]["snapshot_path"])
            self.assertGreaterEqual(result["risk_probability"], 0.0)
            self.assertLessEqual(result["risk_probability"], 1.0)
            self.assertIn(result["band"], {"low", "elevated", "high"})
            self.assertTrue(result["shared_top5"])

    def test_legacy_artifact_migrates_without_row_scores(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            records, labels = self._records(root)
            path_rows, scalars, _ = build_localization(records)
            protocol = {"protocol_sha256": "fixture", "base_commit": "fixture"}
            model = fit_final_model(
                records, labels, path_rows, scalars,
                quantiles_from_scores([0.5] * len(records)), protocol,
                {"table_sha256": "fixture",
                 "sealed_manifest_sha256": "fixture",
                 "stage_manifest_sha256": "fixture"})
            legacy = root / "legacy.joblib"
            joblib.dump({
                "format": LEGACY_FORMAT,
                "text_encoder": model.text_encoder,
                "scaler": model.scaler,
                "logistic": model.logistic,
                "oof_scores": [0.1, 0.2, 0.3, 0.4, 0.5] * 2,
                "metadata": {},
            }, legacy)
            loaded = PrestartModel.load(legacy)
            self.assertTrue(loaded.metadata["migrated_from_legacy"])
            self.assertLessEqual(len(loaded.score_quantiles), 15)
            migrated = root / "safe.joblib"
            PrestartModel(
                text_encoder=loaded.text_encoder, scaler=loaded.scaler,
                logistic=loaded.logistic,
                score_quantiles=loaded.score_quantiles,
                metadata=loaded.metadata).save(migrated)
            document = joblib.load(migrated)
            self.assertNotIn("oof_scores", document)
            self.assertFalse(document["row_scores_stored"])

    def test_aggregate_pipeline_has_no_row_identifiers(self):
        with tempfile.TemporaryDirectory() as temporary:
            records, labels = self._records(Path(temporary))
            protocol = {"protocol_sha256": "fixture", "base_commit": "fixture"}
            result = run_pipeline(
                records, labels, protocol,
                {"table_sha256": "fixture",
                 "sealed_manifest_sha256": "fixture",
                 "stage_manifest_sha256": "fixture"},
                n_boot=50, timing_sample=2)
            text = json.dumps(result)
            for row in records:
                self.assertNotIn(row["instance_id"], text)
                self.assertNotIn(row["repo"], text)
                self.assertNotIn(row["task_a"], text)
            for name in ("primary_text_path_logistic", "path_overlap",
                         "v02_dev_refit", "fixed_blend"):
                self.assertIn(name, result["models"])

    def test_smoke_command_fixture(self):
        result = smoke()
        self.assertGreater(result["artifact_bytes"], 0)
        self.assertGreaterEqual(result["primary_ap"], 0.0)


if __name__ == "__main__":
    unittest.main()
