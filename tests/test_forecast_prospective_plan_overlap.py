from __future__ import annotations

import hashlib
import json
import base64
import contextlib
import io
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts import forecast_prospective_plan_overlap as forecast


class PlanOverlapForecastTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="cg-plan-overlap-test-")
        self.root = Path(self.tmp.name)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        self.git("init", "-q")
        (self.repo / "src").mkdir()
        (self.repo / "src" / "module.py").write_text(
            "class Shared:\n    def original(self):\n        return 1\n\nclass Other:\n    def solo(self):\n        return 2\n",
            encoding="utf-8",
        )
        (self.repo / "README.md").write_text("pinned readme\n", encoding="utf-8")
        self.git("add", "--all")
        self.git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-m", "base")
        self.base = self.git("rev-parse", "HEAD")
        self.tree = self.git("rev-parse", f"{self.base}^{{tree}}")
        self.private = self.root / "private"
        self.private.mkdir(mode=0o700)
        self.brief_a = self.write_private("brief-a.txt", b"Change src/module.py safely.\n")
        self.brief_b = self.write_private("brief-b.txt", b"Update src/module.py too.\n")
        self.planner_a = self.write_plan("planner-a.json", "task-a", [{"path": "src/module.py", "symbols": ["Shared.original"]}])
        self.planner_b = self.write_plan("planner-b.json", "task-b", [{"path": "src/module.py", "symbols": ["Shared.original"]}])
        self.out = self.private / "sealed.json"

    def tearDown(self):
        self.tmp.cleanup()

    def git(self, *args: str) -> str:
        result = subprocess.run(
            ["git", "-C", str(self.repo), *args],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        return result.stdout.decode("ascii").strip()

    def write_private(self, name: str, content: bytes) -> Path:
        path = self.private / name
        path.write_bytes(content)
        path.chmod(0o600)
        return path

    def write_plan(self, name: str, task_id: str, predictions: list[dict[str, object]], status="PREDICTIONS") -> Path:
        value = {
            "schema": forecast.SCHEMA,
            "task_id": task_id,
            "base_commit": self.base,
            "base_tree": self.tree,
            "status": status,
            "predictions": predictions,
        }
        return self.write_private(name, forecast._canonical_json_bytes(value))

    def args(self, **overrides):
        values = {
            "repo": self.repo,
            "base_commit": self.base,
            "pair_id": "pluggy-fixture-pair",
            "task_a_id": "task-a",
            "task_b_id": "task-b",
            "planner_a": self.planner_a,
            "planner_b": self.planner_b,
            "brief_a": self.brief_a,
            "brief_b": self.brief_b,
            "wall_time_a_seconds": "12.5",
            "wall_time_b_seconds": "9.25",
            "out": self.out,
            "confirm_solvers_not_started": True,
        }
        values.update(overrides)
        return forecast.argparse.Namespace(**values)

    def seal(self, **overrides):
        result, out = forecast._build_seal(self.args(**overrides))
        forecast._atomic_create(out, json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2).encode() + b"\n")
        return result

    def test_exact_existing_path_symbol_overlap_is_highest_and_seals_inputs(self):
        result = self.seal()
        comparison = result["scoring"]["comparison"]
        self.assertEqual(comparison["risk_tier"], "COMMON_EXISTING_PATH_AND_SYMBOL")
        self.assertEqual(comparison["risk_order_rank"], 1)
        self.assertEqual(comparison["common_existing_path_symbols"], [{"path": "src/module.py", "symbol": "Shared.original"}])
        self.assertEqual(comparison["common_path_count_tie_breaker"], 1)
        self.assertEqual(result["tasks"]["a"]["wall_time_seconds"], "12.5")
        self.assertEqual(result["tasks"]["b"]["wall_time_seconds"], "9.25")
        self.assertEqual(result["tasks"]["a"]["planner_output_base64"], base64.b64encode(self.planner_a.read_bytes()).decode("ascii"))
        self.assertEqual(result["tasks"]["a"]["brief_sha256"], hashlib.sha256(self.brief_a.read_bytes()).hexdigest())
        prompt_a = base64.b64decode(result["tasks"]["a"]["rendered_prompt_base64"])
        self.assertEqual(result["tasks"]["a"]["rendered_prompt_sha256"], hashlib.sha256(prompt_a).hexdigest())
        self.assertIn(b"Task ID: task-a", prompt_a)
        self.assertIn(b'"task_id":"task-a"', prompt_a)
        self.assertFalse(result["baseline_comparison_inputs"]["outcome_labels_read"])
        self.assertEqual(result["baseline_comparison_inputs"]["common_explicit_paths"], ["src/module.py"])
        self.assertEqual(stat.S_IMODE(self.out.stat().st_mode), 0o600)
        self.assertFalse(list(self.private.glob(".plan-overlap-*")))

    def test_base_commit_is_used_after_checkout_changes_and_additions_are_retained(self):
        (self.repo / "src" / "module.py").write_text("class Shared:\n    def changed_after_start(self):\n        return 3\n", encoding="utf-8")
        (self.repo / "src" / "new_module.py").write_text("class NewThing: pass\n", encoding="utf-8")
        self.planner_a = self.write_plan(
            "planner-a.json",
            "task-a",
            [
                {"path": "src/module.py", "symbols": ["Shared.original"]},
                {"path": "src/new_module.py", "symbols": ["NewThing"]},
            ],
        )
        self.planner_b = self.write_plan("planner-b.json", "task-b", [{"path": "src/module.py", "symbols": ["Shared.original"]}])
        result = self.seal()
        a_predictions = result["tasks"]["a"]["predictions"]
        self.assertEqual(a_predictions[0]["symbols"][0]["evidence"], "DEFINED_AT_BASE")
        self.assertEqual(a_predictions[1]["path_evidence"], "PLANNED_ADDITION")
        self.assertEqual(a_predictions[1]["symbols"][0]["evidence"], "PATH_NOT_PRESENT_AT_BASE")
        self.assertEqual(result["scoring"]["comparison"]["risk_tier"], "COMMON_EXISTING_PATH_AND_SYMBOL")

    def test_common_file_without_common_existing_symbol_is_second(self):
        self.planner_a = self.write_plan(
            "planner-a.json",
            "task-a",
            [{"path": "README.md", "symbols": []}, {"path": "src/module.py", "symbols": ["Shared.original"]}],
        )
        self.planner_b = self.write_plan(
            "planner-b.json",
            "task-b",
            [{"path": "README.md", "symbols": []}, {"path": "src/module.py", "symbols": ["Other.solo"]}],
        )
        result = self.seal()
        self.assertEqual(result["scoring"]["comparison"]["risk_tier"], "COMMON_FILE")
        self.assertEqual(result["scoring"]["comparison"]["risk_order_rank"], 2)
        self.assertEqual(result["scoring"]["comparison"]["common_existing_path_symbols"], [])
        self.assertEqual(result["scoring"]["comparison"]["common_path_count_tie_breaker"], 2)

    def test_abstention_and_unshared_paths_receive_lowest_order(self):
        self.planner_a = self.write_plan("planner-a.json", "task-a", [], status="ABSTAIN")
        self.planner_b = self.write_plan("planner-b.json", "task-b", [{"path": "src/module.py", "symbols": ["Shared.original"]}])
        result = self.seal()
        self.assertEqual(result["tasks"]["a"]["planner_status"], "ABSTAIN")
        self.assertEqual(result["scoring"]["comparison"]["risk_tier"], "NO_PREDICTED_OVERLAP")
        self.assertEqual(result["scoring"]["comparison"]["risk_order_rank"], 3)

    def test_invalid_or_noncanonical_planner_json_is_rejected(self):
        bad_records = [
            b'{"schema":"collisionguard-plan-v1","task_id":"task-a","base_commit":"' + self.base.encode() + b'","base_tree":"' + self.tree.encode() + b'","status":"PREDICTIONS","predictions":[{"path":"../escape.py","symbols":[]}]}',
            b'{ "schema":"collisionguard-plan-v1","task_id":"task-a","base_commit":"' + self.base.encode() + b'","base_tree":"' + self.tree.encode() + b'","status":"ABSTAIN","predictions":[]}',
            b'{"schema":"collisionguard-plan-v1","task_id":"task-a","task_id":"task-a","base_commit":"' + self.base.encode() + b'","base_tree":"' + self.tree.encode() + b'","status":"ABSTAIN","predictions":[]}',
        ]
        for raw in bad_records:
            with self.subTest(raw=raw):
                self.planner_a.write_bytes(raw)
                self.planner_a.chmod(0o600)
                with self.assertRaises(forecast.ForecastError):
                    forecast._build_seal(self.args())

    def test_prediction_limits_and_id_mismatch_are_rejected(self):
        too_many = [{"path": f"src/{index:02d}.py", "symbols": []} for index in range(forecast.MAX_PATHS_PER_SIDE + 1)]
        self.planner_a = self.write_plan("planner-a.json", "task-a", too_many)
        with self.assertRaises(forecast.ForecastError):
            forecast._build_seal(self.args())
        self.planner_a = self.write_plan("planner-a.json", "wrong-task", [])
        with self.assertRaises(forecast.ForecastError):
            forecast._build_seal(self.args())

    def test_seal_requires_pre_dispatch_attestation_and_never_overwrites(self):
        with self.assertRaises(forecast.ForecastError):
            forecast._build_seal(self.args(confirm_solvers_not_started=False))
        self.seal()
        original = self.out.read_bytes()
        with self.assertRaises(forecast.ForecastError):
            self.seal()
        self.assertEqual(self.out.read_bytes(), original)

    def test_cli_combines_two_recorded_plans_into_one_seal(self):
        command = [
            "combine",
            "--repo", str(self.repo),
            "--base-commit", self.base,
            "--pair-id", "pluggy-fixture-pair",
            "--task-a-id", "task-a",
            "--task-b-id", "task-b",
            "--brief-a", str(self.brief_a),
            "--brief-b", str(self.brief_b),
            "--planner-a", str(self.planner_a),
            "--planner-b", str(self.planner_b),
            "--wall-time-a-seconds", "12.5",
            "--wall-time-b-seconds", "9.25",
            "--out", str(self.out),
            "--confirm-solvers-not-started",
        ]
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            exit_code = forecast.main(command)
        self.assertEqual(exit_code, 0)
        self.assertIn('"sealed": true', stdout.getvalue())
        record = json.loads(self.out.read_text(encoding="utf-8"))
        self.assertEqual(record["schema"], forecast.SEAL_SCHEMA)
        self.assertEqual(record["scoring"]["comparison"]["risk_tier"], "COMMON_EXISTING_PATH_AND_SYMBOL")

    def test_explicit_path_baseline_uses_exact_brief_and_pinned_inventory(self):
        self.brief_a = self.write_private("brief-a.txt", b"Please update src/module.py\n")
        self.brief_b = self.write_private("brief-b.txt", b"Do not mention README.md\n")
        result = self.seal()
        baseline = result["baseline_comparison_inputs"]
        self.assertEqual(baseline["task_a_explicit_paths"], ["src/module.py"])
        self.assertEqual(baseline["task_b_explicit_paths"], ["README.md"])
        self.assertEqual(baseline["common_explicit_path_count"], 0)
        self.assertEqual(baseline["risk_tier"], "NO_PREDICTED_OVERLAP")


if __name__ == "__main__":
    unittest.main()
