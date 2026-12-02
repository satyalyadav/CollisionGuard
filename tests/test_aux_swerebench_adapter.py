"""Focused fixture tests for the acquisition adapter and attrition runner."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from collisionguard.aux_swerebench_adapter import (  # noqa: E402
    ACQUISITION_SCHEMA,
    AdapterError,
    adapt,
    canonical_bytes,
    read_acquisition,
    read_derived,
    sha256_bytes,
    tree_digest,
    write_derived,
)
from experiment_aux_swerebench_ranker_attrition import run_stage  # noqa: E402


def _digest(document, field):
    body = {key: value for key, value in document.items() if key != field}
    return sha256_bytes(canonical_bytes(body))


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def make_fixture(root, failed_fit=0, failed_check=0):
    root = Path(root)
    paths = ["src/auth.py", "src/billing.py", "tests/test_auth.py",
             "docs/readme.md"]
    selected = []
    rows = []
    for index in range(96):
        role = "fit" if index < 64 else "task_localization_check"
        split = "fit" if role == "fit" else "check"
        rank = index + 1
        repo = f"fixture/repo-{index:03d}"
        instance = f"fixture-task-{index:03d}"
        base = hashlib.sha1(f"base-{index}".encode()).hexdigest()
        selected.append({
            "rank": rank, "role": role, "repo": repo,
            "instance_id": instance, "base_commit": base,
        })
        complete = not (
            (role == "fit" and index < failed_fit)
            or (role == "task_localization_check"
                and index - 64 < failed_check))
        changed = ["src/auth.py"] if index % 2 == 0 else ["src/billing.py"]
        row = {
            "rank": rank,
            "role": role,
            "repo": repo,
            "instance_id": instance,
            "base_commit": base,
            "tree_status": "complete" if complete else "failed_base_identity",
            "blob_paths": paths if complete else None,
            "blob_paths_sha256": (
                sha256_bytes(canonical_bytes(sorted(paths)))
                if complete else None),
            "prompt": (f"Fix login variant {index} in src/auth.py"
                       if complete else None),
            "prompt_status": (
                "reconstructed_benchmark_task" if complete else "not_read"),
            "reference_patch_status": "usable" if complete else "not_read",
            "changed_paths": changed if complete else None,
            "language": "Python" if complete else None,
            "explicit_absences": [] if complete else ["fixture_failure"],
        }
        rows.append(row)
    selection = {
        "schema": "collisionguard-swe-rebench-dev-sample-v1",
        "selected": selected,
    }
    selection["selection_sha256"] = _digest(selection, "selection_sha256")
    exclusion = {
        "schema": "fixture-exclusion",
        "repositories": ["fixture/locked"],
    }
    exclusion["sha256"] = _digest(exclusion, "sha256")
    protocol = {
        "schema": "collisionguard-aux-swe-rebench-protocol-v1",
        "selection_sha256": selection["selection_sha256"],
        "exclusion_set_sha256": exclusion["sha256"],
    }
    protocol["protocol_sha256"] = _digest(protocol, "protocol_sha256")
    checkpoint = {
        "schema": "collisionguard-aux-swe-rebench-checkpoint-v1",
        "selection_sha256": selection["selection_sha256"],
        "protocol_sha256": protocol["protocol_sha256"],
        "rows": [{"rank": row["rank"], "tree_status": row["tree_status"]}
                 for row in rows],
    }
    checkpoint["checkpoint_sha256"] = _digest(
        checkpoint, "checkpoint_sha256")
    staged_path = root / "staged.jsonl"
    staged_path.write_text("".join(
        json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
        for row in rows), encoding="utf-8")
    manifest = {
        "schema": ACQUISITION_SCHEMA,
        "selection_sha256": selection["selection_sha256"],
        "protocol_sha256": protocol["protocol_sha256"],
        "exclusion_set_sha256": exclusion["sha256"],
        "checkpoint_sha256": checkpoint["checkpoint_sha256"],
        "staged_jsonl_sha256": sha256_bytes(staged_path.read_bytes()),
        "request_count_including_prior": 14,
        "response_bytes_observed_including_prior": 161015,
        "roles": {"fit": 64, "task_localization_check": 32},
        "prompt_or_patch_values_read": True,
    }
    _write(root / "frozen-selection.json", selection)
    _write(root / "exclusion-set.json", exclusion)
    _write(root / "protocol.json", protocol)
    _write(root / "checkpoint.json", checkpoint)
    _write(root / "manifest.json", manifest)
    digest = hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
    return root, digest


class AdapterTests(unittest.TestCase):
    def test_complete_fixture_maps_and_writes_derived_stage(self):
        with tempfile.TemporaryDirectory() as temporary:
            stage, digest = make_fixture(temporary)
            acquisition = read_acquisition(stage, stage / "manifest.json",
                                           digest)
            adapted = adapt(acquisition)
            self.assertEqual(len(adapted["fit"]), 64)
            self.assertEqual(len(adapted["check"]), 32)
            self.assertEqual(adapted["assigned_fit"], 64)
            first = adapted["fit"][0]
            self.assertEqual(first["task_id"], "fixture-task-000")
            self.assertEqual(first["tree_sha256"], tree_digest(
                ["src/auth.py", "src/billing.py", "tests/test_auth.py",
                 "docs/readme.md"]))
            written = write_derived(stage, stage / "derived", acquisition,
                                     adapted)
            self.assertEqual(written["derived_manifest"]["fit_count"], 64)
            self.assertEqual(written["derived_manifest"]["check_count"], 32)
            derived = read_derived(
                stage / "derived", Path(written["manifest_path"]),
                written["manifest_sha256"])
            self.assertEqual(len(derived["fit"]), 64)
            self.assertEqual(len(derived["check"]), 32)

    def test_fit_attrition_is_kept_and_check_attrition_is_allowed(self):
        with tempfile.TemporaryDirectory() as temporary:
            stage, digest = make_fixture(temporary, failed_fit=2,
                                         failed_check=1)
            acquisition = read_acquisition(stage, stage / "manifest.json",
                                           digest)
            adapted = adapt(acquisition)
            self.assertEqual(len(adapted["fit"]), 62)
            self.assertEqual(len(adapted["check"]), 31)
            self.assertEqual(adapted["fit_attrition"], 2)
            self.assertEqual(adapted["check_attrition"], 1)
            self.assertEqual(adapted["assigned_repositories"], 96)
            self.assertEqual(adapted["usable_repositories"], 93)

    def test_changed_manifest_hash_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            stage, _digest = make_fixture(temporary)
            with self.assertRaises(AdapterError):
                read_acquisition(stage, stage / "manifest.json", "0" * 64)

    def test_check_attrition_below_gate_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            stage, digest = make_fixture(temporary, failed_check=17)
            acquisition = read_acquisition(stage, stage / "manifest.json",
                                           digest)
            with self.assertRaises(AdapterError):
                adapt(acquisition)

    def test_missing_tree_digest_becomes_attrition(self):
        with tempfile.TemporaryDirectory() as temporary:
            stage, digest = make_fixture(temporary)
            rows = [json.loads(line) for line in
                    (stage / "staged.jsonl").read_text().splitlines()]
            rows[0]["blob_paths_sha256"] = "0" * 64
            (stage / "staged.jsonl").write_text("".join(
                json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
                for row in rows), encoding="utf-8")
            manifest = json.loads((stage / "manifest.json").read_text())
            manifest["staged_jsonl_sha256"] = hashlib.sha256(
                (stage / "staged.jsonl").read_bytes()).hexdigest()
            _write(stage / "manifest.json", manifest)
            new_digest = hashlib.sha256(
                (stage / "manifest.json").read_bytes()).hexdigest()
            acquisition = read_acquisition(stage, stage / "manifest.json",
                                           new_digest)
            adapted = adapt(acquisition)
            self.assertEqual(len(adapted["fit"]), 63)
            self.assertEqual(adapted["fit_attrition"], 1)


class AttritionRunnerTests(unittest.TestCase):
    def test_runner_uses_usable_rows_and_records_denominators(self):
        with tempfile.TemporaryDirectory() as temporary:
            stage, digest = make_fixture(temporary, failed_fit=2,
                                         failed_check=1)
            acquisition = read_acquisition(stage, stage / "manifest.json",
                                           digest)
            adapted = adapt(acquisition)
            written = write_derived(stage, stage / "derived", acquisition,
                                     adapted)
            result = run_stage(
                stage / "derived", Path(written["manifest_path"]),
                written["manifest_sha256"], authorized=True)
            self.assertEqual(result["stage"]["fit_tasks"], 62)
            self.assertEqual(result["stage"]["check_tasks"], 31)
            self.assertEqual(result["stage"]["assigned_fit_tasks"], 64)
            self.assertEqual(result["stage"]["assigned_check_tasks"], 32)
            self.assertEqual(result["stage"]["fit_attrition"], 2)
            self.assertEqual(result["stage"]["check_attrition"], 1)
            self.assertIn("conditional_in_tree_recall_delta",
                          result["check"]["paired"])
            self.assertIn("passed", result["stage2_gate"])
            self.assertFalse(result["privacy"]["row_level_outputs"])
            text = json.dumps(result)
            self.assertNotIn("fixture-task-", text)
            self.assertNotIn("fixture/repo-", text)
            self.assertNotIn("src/auth.py", text)


if __name__ == "__main__":
    unittest.main()
