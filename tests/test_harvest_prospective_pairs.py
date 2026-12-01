from __future__ import annotations

import datetime as dt
import json
import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts import harvest_prospective_pairs as harvest


class ProspectiveHarvestTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="cg-prospective-test-")
        self.root = Path(self.tmp.name)
        self.private = self.root / "private"
        self.private.mkdir(mode=0o700)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        self.git(self.repo, "init", "-q")
        (self.repo / "src").mkdir()
        (self.repo / "src" / "module.py").write_text('value = "base"\n', encoding="utf-8")
        (self.repo / "README.md").write_text("base\n", encoding="utf-8")
        (self.repo / ".gitignore").write_text("/untracked.txt\n", encoding="utf-8")
        self.git(self.repo, "add", "--all")
        self.git(self.repo, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-m", "base")
        self.base = self.git(self.repo, "rev-parse", "HEAD")
        self.work_a = self.root / "work-a"
        self.work_b = self.root / "work-b"
        self.git(self.repo, "worktree", "add", "--quiet", "--detach", str(self.work_a), self.base)
        self.git(self.repo, "worktree", "add", "--quiet", "--detach", str(self.work_b), self.base)
        self.ledger = self.private / "events.jsonl"
        self.cutoff = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=1)).isoformat()
        self.brief_a = self.private / "brief-a.md"
        self.brief_b = self.private / "brief-b.md"
        self.brief_a.write_text("Implement the first independent behavior.\n", encoding="utf-8")
        self.brief_b.write_text("Implement the second independent behavior.\n", encoding="utf-8")
        self.choices = self.private / "choices.json"
        self.choices.write_text(json.dumps({"task_a": {"model": "fixture-a"}, "task_b": {"model": "fixture-b"}}), encoding="utf-8")
        self.evidence_a = self.private / "completion-a.json"
        self.evidence_b = self.private / "completion-b.json"
        self.evidence_a.write_text('{"completed": "a"}\n', encoding="utf-8")
        self.evidence_b.write_text('{"completed": "b"}\n', encoding="utf-8")
        self.evidence_a.chmod(0o600)
        self.evidence_b.chmod(0o600)

    def tearDown(self):
        self.tmp.cleanup()

    def git(self, cwd: Path, *args: str) -> str:
        import subprocess

        result = subprocess.run(["git", "-C", str(cwd), *args], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return result.stdout.decode().strip()

    def git_bytes(self, cwd: Path, *args: str) -> bytes:
        import subprocess

        result = subprocess.run(["git", "-C", str(cwd), *args], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return result.stdout

    def freeze(self, pair_id="fixture-pair", repo: Path | None = None):
        return harvest.freeze_pair(
            ledger=self.ledger,
            repo=self.repo if repo is None else repo,
            pair_id=pair_id,
            base_commit=self.base,
            planning_cutoff=self.cutoff,
            task_a_id="task-a",
            brief_a_file=self.brief_a,
            task_b_id="task-b",
            brief_b_file=self.brief_b,
            choices_file=self.choices,
            confirm_neither_started=True,
        )

    def prepare_shallow_base(self) -> Path:
        self.git(
            self.repo, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
            "commit", "--allow-empty", "-m", "shallow boundary",
        )
        self.base = self.git(self.repo, "rev-parse", "HEAD")
        parent = self.git(self.repo, "rev-parse", f"{self.base}^")
        for worktree in (self.work_a, self.work_b):
            self.git(worktree, "reset", "--hard", "-q", self.base)

        shallow_repo = self.root / "shallow-repo"
        subprocess.run(
            ["git", "clone", "--quiet", "--depth=1", "--no-local", self.repo.resolve().as_uri(), str(shallow_repo)],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        self.assertEqual(self.git(shallow_repo, "rev-parse", "--is-shallow-repository"), "true")
        shallow_path = Path(self.git(shallow_repo, "rev-parse", "--git-path", "shallow"))
        if not shallow_path.is_absolute():
            shallow_path = shallow_repo / shallow_path
        self.assertEqual(shallow_path.read_text(encoding="ascii").splitlines(), [self.base])
        missing_parent = subprocess.run(
            ["git", "-C", str(shallow_repo), "cat-file", "-e", f"{parent}^{{commit}}"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        self.assertNotEqual(missing_parent.returncode, 0)
        return shallow_repo

    def commit_output(self, worktree: Path, *, kind: str, side: str):
        if kind == "conflict":
            (worktree / "src" / "module.py").write_text(f'value = "{side}"\n', encoding="utf-8")
        elif side == "a":
            (worktree / "README.md").write_text("updated by a\n", encoding="utf-8")
        else:
            (worktree / "docs").mkdir()
            (worktree / "docs" / "notes.md").write_text("added by b\n", encoding="utf-8")
        self.git(worktree, "add", "--all")
        self.git(worktree, "-c", "user.name=Agent", "-c", "user.email=agent@example.invalid", "commit", "-m", f"{side} output")

    def make_patch(self, *, kind: str, side: str) -> bytes:
        worktree = self.work_a if side == "a" else self.work_b
        if kind == "conflict":
            (worktree / "src" / "module.py").write_text(f'value = "{side}"\n', encoding="utf-8")
        elif side == "a":
            (worktree / "README.md").write_text("updated by a\n", encoding="utf-8")
        else:
            (worktree / "docs").mkdir()
            (worktree / "docs" / "notes.md").write_text("added by b\n", encoding="utf-8")
            self.git(worktree, "add", "-N", "docs/notes.md")
        patch = self.git_bytes(worktree, "diff", "--binary", self.base)
        self.git(worktree, "reset", "--hard", "-q", self.base)
        self.git(worktree, "clean", "-fdq")
        return patch

    def capture_patch_pair(self, pair_id: str, patch_a: bytes | None, patch_b: bytes | None, repo: Path | None = None):
        self.freeze(pair_id, repo=repo)
        output_a = self.private / f"{pair_id}-a.patch"
        output_b = self.private / f"{pair_id}-b.patch"
        harvest.prepare_patch_slots(
            ledger=self.ledger,
            pair_id=pair_id,
            patch_a_file=output_a,
            patch_b_file=output_b,
            confirm_neither_started=True,
        )
        for path, content in ((output_a, patch_a), (output_b, patch_b)):
            if content is not None:
                path.write_bytes(content)
                path.chmod(0o600)
        for task_id, evidence in (("task-a", self.evidence_a), ("task-b", self.evidence_b)):
            harvest.capture_patch(
                ledger=self.ledger,
                pair_id=pair_id,
                task_id=task_id,
                completed_at=dt.datetime.now(dt.timezone.utc).isoformat(),
                completion_evidence=evidence,
                confirm_first_output=True,
            )

    def capture_starts(self):
        for task_id, worktree in (("task-a", self.work_a), ("task-b", self.work_b)):
            harvest.record_start(
                ledger=self.ledger,
                pair_id="fixture-pair",
                task_id=task_id,
                worktree=worktree,
                confirm_agent_not_started=True,
            )

    def record_both(self, kind="conflict"):
        self.freeze()
        self.capture_starts()
        self.commit_output(self.work_a, kind=kind, side="a")
        self.commit_output(self.work_b, kind=kind, side="b")
        for task_id, worktree, evidence in (
            ("task-a", self.work_a, self.evidence_a),
            ("task-b", self.work_b, self.evidence_b),
        ):
            completed_at = dt.datetime.now(dt.timezone.utc).isoformat()
            harvest.record_head(
                ledger=self.ledger,
                pair_id="fixture-pair",
                task_id=task_id,
                worktree=worktree,
                completed_at=completed_at,
                completion_evidence=evidence,
            )

    def ledger_rows(self):
        return [json.loads(line) for line in self.ledger.read_text(encoding="utf-8").splitlines()]

    def test_real_git_text_conflict_and_overlap_labels_are_reproducible(self):
        self.record_both("conflict")
        result = harvest.replay_pair(ledger=self.ledger, pair_id="fixture-pair", timeout_seconds=20)
        self.assertEqual(result["status"], "TEXT_CONFLICT")
        self.assertEqual(result["label"], "TEXT_CONFLICT")
        self.assertTrue(result["qualifies"])
        event = self.ledger_rows()[-1]
        self.assertEqual(event["merge_runs"][0]["conflict_paths"], ["src/module.py"])
        self.assertTrue(event["path_labels"]["file_overlap"])
        self.assertTrue(event["path_labels"]["code_overlap"])
        self.assertTrue(event["line_labels"]["line_overlap"])
        self.assertTrue(event["repeat_identical"])
        before = self.ledger.read_bytes()
        repeated = harvest.replay_pair(ledger=self.ledger, pair_id="fixture-pair", timeout_seconds=20)
        self.assertTrue(repeated["reused"])
        self.assertEqual(self.ledger.read_bytes(), before)

    def test_real_git_clean_merge_and_private_append_only_idempotence(self):
        frozen = self.freeze()
        original = self.ledger.read_bytes()
        self.assertTrue(harvest.freeze_pair(
            ledger=self.ledger,
            repo=self.repo,
            pair_id="fixture-pair",
            base_commit=self.base,
            planning_cutoff=self.cutoff,
            task_a_id="task-a",
            brief_a_file=self.brief_a,
            task_b_id="task-b",
            brief_b_file=self.brief_b,
            choices_file=self.choices,
            confirm_neither_started=True,
        )["reused"])
        self.assertEqual(self.ledger.read_bytes(), original)
        self.assertNotIn(b"Implement the first independent behavior", json.dumps(frozen).encode())
        self.capture_starts()
        self.commit_output(self.work_a, kind="clean", side="a")
        self.commit_output(self.work_b, kind="clean", side="b")
        for task_id, worktree, evidence in (
            ("task-a", self.work_a, self.evidence_a),
            ("task-b", self.work_b, self.evidence_b),
        ):
            completed_at = dt.datetime.now(dt.timezone.utc).isoformat()
            first = harvest.record_head(
                ledger=self.ledger, pair_id="fixture-pair", task_id=task_id,
                worktree=worktree, completed_at=completed_at, completion_evidence=evidence,
            )
            self.assertFalse(first["reused"])
            after_first = self.ledger.read_bytes()
            second = harvest.record_head(
                ledger=self.ledger, pair_id="fixture-pair", task_id=task_id,
                worktree=worktree, completed_at=completed_at, completion_evidence=evidence,
            )
            self.assertTrue(second["reused"])
            self.assertEqual(self.ledger.read_bytes(), after_first)
        result = harvest.replay_pair(ledger=self.ledger, pair_id="fixture-pair", timeout_seconds=20)
        self.assertEqual(result["status"], "CLEAN")
        self.assertEqual(result["label"], "CLEAN")
        self.assertFalse(self.ledger_rows()[-1]["path_labels"]["file_overlap"])
        self.assertEqual(stat.S_IMODE(self.ledger.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(self.private.stat().st_mode), 0o700)

    def test_git_error_is_not_mislabeled_as_clean_or_conflict(self):
        self.record_both("clean")
        error = {"status": "GIT_ERROR", "stage": "fixture", "returncode": 128}
        with mock.patch.object(harvest, "_replay_once", side_effect=[error, error]):
            result = harvest.replay_pair(ledger=self.ledger, pair_id="fixture-pair", timeout_seconds=20)
        self.assertEqual(result["status"], "GIT_ERROR")
        self.assertIsNone(result["label"])
        self.assertFalse(result["qualifies"])

    def test_different_frozen_plan_cannot_clobber_existing_evidence(self):
        self.freeze()
        original = self.ledger.read_bytes()
        self.brief_a.write_text("A changed brief that must not replace the frozen task.\n", encoding="utf-8")
        with self.assertRaises(harvest.HarvestError):
            self.freeze()
        self.assertEqual(self.ledger.read_bytes(), original)

    def test_freeze_requires_unstarted_attestation(self):
        with self.assertRaises(harvest.HarvestError):
            harvest.freeze_pair(
                ledger=self.ledger,
                repo=self.repo,
                pair_id="fixture-pair",
                base_commit=self.base,
                planning_cutoff=self.cutoff,
                task_a_id="task-a",
                brief_a_file=self.brief_a,
                task_b_id="task-b",
                brief_b_file=self.brief_b,
                choices_file=self.choices,
                confirm_neither_started=False,
            )

    def test_ledger_cannot_be_written_inside_source_repository(self):
        private_repo_dir = self.repo / ".private-research"
        private_repo_dir.mkdir(mode=0o700)
        inside_ledger = private_repo_dir / "events.jsonl"
        with self.assertRaises(harvest.HarvestError):
            harvest.freeze_pair(
                ledger=inside_ledger,
                repo=self.repo,
                pair_id="fixture-pair",
                base_commit=self.base,
                planning_cutoff=self.cutoff,
                task_a_id="task-a",
                brief_a_file=self.brief_a,
                task_b_id="task-b",
                brief_b_file=self.brief_b,
                choices_file=self.choices,
                confirm_neither_started=True,
            )
        self.assertFalse(inside_ledger.exists())

    def test_start_capture_rejects_dirty_worktree_and_reuses_clean_capture(self):
        self.freeze()
        (self.work_a / "untracked.txt").write_text("dirty\n", encoding="utf-8")
        with self.assertRaises(harvest.HarvestError):
            harvest.record_start(
                ledger=self.ledger,
                pair_id="fixture-pair",
                task_id="task-a",
                worktree=self.work_a,
                confirm_agent_not_started=True,
            )
        (self.work_a / "untracked.txt").unlink()
        first = harvest.record_start(
            ledger=self.ledger,
            pair_id="fixture-pair",
            task_id="task-a",
            worktree=self.work_a,
            confirm_agent_not_started=True,
        )
        second = harvest.record_start(
            ledger=self.ledger,
            pair_id="fixture-pair",
            task_id="task-a",
            worktree=self.work_a,
            confirm_agent_not_started=True,
        )
        self.assertFalse(first["reused"])
        self.assertTrue(second["reused"])

    def test_patch_replay_uses_verified_shallow_base_for_clean_and_conflict(self):
        shallow_repo = self.prepare_shallow_base()

        clean_a = self.make_patch(kind="clean", side="a")
        clean_b = self.make_patch(kind="clean", side="b")
        self.capture_patch_pair("patch-shallow-clean", clean_a, clean_b, repo=shallow_repo)
        fixture_rows = self.ledger_rows()
        freeze = next(row for row in fixture_rows if row.get("event") == "freeze" and row.get("pair_id") == "patch-shallow-clean")
        slots = next(row for row in fixture_rows if row.get("event") == "patch_slots" and row.get("pair_id") == "patch-shallow-clean")
        captures = {
            row["task_id"]: row for row in fixture_rows
            if row.get("event") == "patch" and row.get("pair_id") == "patch-shallow-clean"
        }
        old_input = harvest._sha256(harvest._canonical({
            "freeze_sha256": freeze["freeze_sha256"],
            "slots_sha256": slots["slots_sha256"],
            "patch_capture_sha256": [captures[task["task_id"]]["patch_capture_sha256"] for task in freeze["tasks"]],
            "protocol": harvest.PROTOCOL,
            "patch_replay": ["git apply --cached", "merge --strategy=ort"],
        }))
        legacy_failure = {
            "event": "patch_replay",
            "pair_id": "patch-shallow-clean",
            "input_sha256": old_input,
            "status": "GIT_ERROR",
            "label": None,
            "outcome_sha256": "0" * 64,
        }
        legacy_row = {
            **legacy_failure,
            "row_sha256": harvest._sha256(harvest._canonical(legacy_failure)),
        }
        with self.ledger.open("ab") as stream:
            stream.write(harvest._canonical(legacy_row) + b"\n")
        clean_result = harvest.replay_patch_pair(
            ledger=self.ledger, pair_id="patch-shallow-clean", timeout_seconds=20,
        )
        self.assertEqual(clean_result["label"], "CLEAN")
        pair_replays = [row for row in self.ledger_rows() if row.get("pair_id") == "patch-shallow-clean" and row.get("event") == "patch_replay"]
        self.assertEqual(pair_replays[0], legacy_row)
        self.assertEqual(pair_replays[0]["status"], "GIT_ERROR")
        clean_event = pair_replays[-1]
        self.assertNotEqual(clean_event["input_sha256"], old_input)
        self.assertNotIn("prior_outcomes_differ", clean_event)
        self.assertEqual(clean_event["method_version"], "patch-replay-v2")
        self.assertEqual(clean_event["history_boundary"]["base_commit"], self.base)
        self.assertEqual(clean_event["history_boundary"]["policy"], "verified-frozen-base-only")
        self.assertEqual(clean_event["history_boundary"]["application_repository"]["shallow_commits"], [self.base])
        self.assertEqual(len(clean_event["history_boundary"]["synthetic_heads"]), 2)
        self.assertTrue(all(
            row["verified"] and row["parents"] == [self.base]
            for row in clean_event["history_boundary"]["synthetic_heads"]
        ))
        self.assertEqual(len(clean_event["history_boundary"]["isolated_merge_repositories"]), 2)
        self.assertTrue(all(
            row["verified"] and row["shallow_commits"] == [self.base]
            for row in clean_event["history_boundary"]["isolated_merge_repositories"]
        ))
        self.assertEqual(clean_event["merge_base_evidence"]["bases"], [self.base])
        self.assertTrue(clean_event["merge_base_evidence"]["verified"])
        self.assertEqual(clean_event["merge_base_evidence"]["returncode"], 0)
        self.assertEqual([run["status"] for run in clean_event["merge_runs"]], ["CLEAN", "CLEAN"])
        self.assertTrue(clean_event["repeat_identical"])
        before_repeat = self.ledger.read_bytes()
        self.assertTrue(harvest.replay_patch_pair(
            ledger=self.ledger, pair_id="patch-shallow-clean", timeout_seconds=20,
        )["reused"])
        self.assertEqual(self.ledger.read_bytes(), before_repeat)

        conflict_a = self.make_patch(kind="conflict", side="a")
        conflict_b = self.make_patch(kind="conflict", side="b")
        self.capture_patch_pair("patch-shallow-conflict", conflict_a, conflict_b, repo=shallow_repo)
        conflict_result = harvest.replay_patch_pair(
            ledger=self.ledger, pair_id="patch-shallow-conflict", timeout_seconds=20,
        )
        self.assertEqual(conflict_result["label"], "TEXT_CONFLICT")
        conflict_event = [row for row in self.ledger_rows() if row.get("pair_id") == "patch-shallow-conflict" and row.get("event") == "patch_replay"][-1]
        self.assertEqual(conflict_event["history_boundary"]["base_commit"], self.base)
        self.assertEqual(conflict_event["history_boundary"]["application_repository"]["shallow_commits"], [self.base])
        self.assertTrue(all(
            row["verified"] and row["shallow_commits"] == [self.base]
            for row in conflict_event["history_boundary"]["isolated_merge_repositories"]
        ))
        self.assertEqual(conflict_event["merge_base_evidence"]["bases"], [self.base])
        self.assertTrue(conflict_event["merge_base_evidence"]["verified"])
        self.assertEqual([run["status"] for run in conflict_event["merge_runs"]], ["TEXT_CONFLICT", "TEXT_CONFLICT"])
        self.assertTrue(conflict_event["repeat_identical"])
        self.assertEqual(conflict_event["merge_runs"][0]["conflict_paths"], ["src/module.py"])

    def test_patch_only_capture_replays_clean_merge_and_path_evidence(self):
        patch_a = self.make_patch(kind="clean", side="a")
        patch_b = self.make_patch(kind="clean", side="b")
        self.capture_patch_pair("patch-clean", patch_a, patch_b)

        result = harvest.replay_patch_pair(ledger=self.ledger, pair_id="patch-clean", timeout_seconds=20)
        self.assertEqual(result["status"], "CLEAN")
        self.assertEqual(result["label"], "CLEAN")
        self.assertTrue(result["qualifies"])
        event = [row for row in self.ledger_rows() if row.get("event") == "patch_replay"][-1]
        self.assertTrue(event["repeat_identical"])
        self.assertEqual(event["path_labels"]["a_changed_paths"], ["README.md"])
        self.assertEqual(event["path_labels"]["b_changed_paths"], ["docs/notes.md"])
        self.assertFalse(event["path_labels"]["file_overlap"])
        self.assertEqual(event["line_labels"]["status"], "complete")
        patch_event = [
            row for row in self.ledger_rows()
            if row.get("event") == "patch" and row.get("pair_id") == "patch-clean"
        ][0]
        artifact = Path(patch_event["patch"]["artifact_path"])
        self.assertEqual(stat.S_IMODE(artifact.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(artifact.parent.stat().st_mode), 0o700)
        before_repeat = self.ledger.read_bytes()
        repeated = harvest.replay_patch_pair(ledger=self.ledger, pair_id="patch-clean", timeout_seconds=20)
        self.assertTrue(repeated["reused"])
        self.assertEqual(self.ledger.read_bytes(), before_repeat)

    def test_patch_only_capture_replays_text_conflict_and_overlap_evidence(self):
        patch_a = self.make_patch(kind="conflict", side="a")
        patch_b = self.make_patch(kind="conflict", side="b")
        self.capture_patch_pair("patch-conflict", patch_a, patch_b)

        result = harvest.replay_patch_pair(ledger=self.ledger, pair_id="patch-conflict", timeout_seconds=20)
        self.assertEqual(result["status"], "TEXT_CONFLICT")
        self.assertEqual(result["label"], "TEXT_CONFLICT")
        event = [row for row in self.ledger_rows() if row.get("event") == "patch_replay"][-1]
        self.assertEqual(event["merge_runs"][0]["conflict_paths"], ["src/module.py"])
        self.assertTrue(event["path_labels"]["file_overlap"])
        self.assertTrue(event["path_labels"]["code_overlap"])
        self.assertTrue(event["line_labels"]["line_overlap"])

    def test_patch_capture_rejects_time_regression_and_different_second_output(self):
        self.freeze("patch-immutable")
        output_a = self.private / "patch-immutable-a.patch"
        output_b = self.private / "patch-immutable-b.patch"
        harvest.prepare_patch_slots(
            ledger=self.ledger, pair_id="patch-immutable", patch_a_file=output_a,
            patch_b_file=output_b, confirm_neither_started=True,
        )
        original_patch = self.make_patch(kind="clean", side="a")
        output_a.write_bytes(original_patch)
        output_a.chmod(0o600)
        patch_b = self.make_patch(kind="clean", side="b")
        output_b.write_bytes(patch_b)
        output_b.chmod(0o600)
        before = self.ledger.read_bytes()
        with self.assertRaises(harvest.HarvestError):
            harvest.capture_patch(
                ledger=self.ledger, pair_id="patch-immutable", task_id="task-a",
                completed_at=(dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=1)).isoformat(),
                completion_evidence=self.evidence_a, confirm_first_output=True,
            )
        self.assertEqual(self.ledger.read_bytes(), before)

        completed_at = dt.datetime.now(dt.timezone.utc).isoformat()
        first = harvest.capture_patch(
            ledger=self.ledger, pair_id="patch-immutable", task_id="task-a",
            completed_at=completed_at, completion_evidence=self.evidence_a, confirm_first_output=True,
        )
        self.assertFalse(first["reused"])
        captured = self.ledger.read_bytes()
        output_a.write_bytes(b"a different later output\n")
        with self.assertRaises(harvest.HarvestError):
            harvest.capture_patch(
                ledger=self.ledger, pair_id="patch-immutable", task_id="task-a",
                completed_at=completed_at, completion_evidence=self.evidence_a, confirm_first_output=True,
            )
        self.assertEqual(self.ledger.read_bytes(), captured)
        output_a.write_bytes(original_patch)
        reused = harvest.capture_patch(
            ledger=self.ledger, pair_id="patch-immutable", task_id="task-a",
            completed_at=completed_at, completion_evidence=self.evidence_a, confirm_first_output=True,
        )
        self.assertTrue(reused["reused"])
        self.assertEqual(self.ledger.read_bytes(), captured)

    def test_patch_capture_statuses_are_not_merge_labels(self):
        valid = self.make_patch(kind="clean", side="a")
        cases = (
            ("patch-unavailable", None, valid, "PATCH_UNAVAILABLE"),
            ("patch-empty", b"", valid, "PATCH_EMPTY"),
            ("patch-invalid", b"not a unified diff\n", valid, "PATCH_INVALID"),
            ("patch-duplicate", valid, valid, "PATCH_DUPLICATE"),
        )
        for pair_id, patch_a, patch_b, expected in cases:
            with self.subTest(expected=expected):
                self.capture_patch_pair(pair_id, patch_a, patch_b)
                result = harvest.replay_patch_pair(ledger=self.ledger, pair_id=pair_id, timeout_seconds=20)
                self.assertEqual(result["status"], expected)
                self.assertIsNone(result["label"])
                self.assertFalse(result["qualifies"])


if __name__ == "__main__":
    unittest.main()
