"""Tests for the sealed split rule, manifest and ledger."""

import copy
import csv
import json
import multiprocessing
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from evaltools import sealed
import freeze_sealed_split as freezer


def rehash_manifest(manifest):
    manifest["dev_ids_sha256"] = sealed._digest(manifest["dev_ids"])
    manifest["test_ids_sha256"] = sealed._digest(manifest["test_ids"])
    manifest["dev_repositories_sha256"] = sealed._digest(manifest["dev_repositories"])
    manifest["test_repositories_sha256"] = sealed._digest(manifest["test_repositories"])
    manifest["manifest_sha256"] = sealed.manifest_digest(manifest)
    return manifest


def make_rows(n_repos=60, per_repo=(1, 2, 3)):
    rows = []
    for r in range(n_repos):
        for k in range(per_repo[r % len(per_repo)]):
            rows.append({"instance_id": f"p-{r:03d}-{k}", "repo": f"Org/Repo{r:03d}",
                         "label": (r + k) % 4 == 0})
    return rows


def _hold_test_run(path, ready, release, outcomes):
    try:
        with sealed.reserve_test_run(path, "manifest"):
            ready.set()
            if not release.wait(10):
                raise RuntimeError("test did not release the reservation")
    except BaseException as exc:
        outcomes.put(type(exc).__name__)
    else:
        outcomes.put("completed")


def _crash_after_test_run(path, ready):
    with sealed.reserve_test_run(path, "manifest"):
        ready.set()
        os._exit(23)


class RuleTests(unittest.TestCase):
    def test_bucket_is_stable_and_case_insensitive(self):
        self.assertEqual(sealed.bucket("Org/Repo"), sealed.bucket("org/repo "))
        self.assertAlmostEqual(sealed.bucket("a/b"), sealed.bucket("a/b"))
        self.assertTrue(0 <= sealed.bucket("a/b") < 1)

    def test_known_value_does_not_drift(self):
        # Pins the rule: changing the hash would silently move repositories across the split.
        self.assertEqual(sealed.side("pallets/flask"), sealed.side("PALLETS/flask"))
        self.assertAlmostEqual(sealed.bucket("pallets/flask"), 0.3243838532, places=9)

    def test_test_fraction_is_roughly_respected(self):
        repos = [f"o/r{i}" for i in range(2000)]
        share = sum(sealed.side(r) == "test" for r in repos) / len(repos)
        self.assertTrue(0.17 < share < 0.23, share)


class FreezeTests(unittest.TestCase):
    def setUp(self):
        self.rows = make_rows()
        self.manifest = sealed.freeze(self.rows, frozen_at="2026-11-30T00:00:00+00:00")

    def test_repositories_never_straddle_the_split(self):
        dev, test = sealed.split_rows(self.manifest, self.rows)
        self.assertFalse({sealed.repo_key(r["repo"]) for r in dev}
                         & {sealed.repo_key(r["repo"]) for r in test})
        self.assertEqual(len(dev) + len(test), len(self.rows))
        self.assertEqual(len(test), self.manifest["counts"]["test"]["pairs"])

    def test_frozen_repository_lists_match_the_pairs(self):
        dev, test = sealed.split_rows(self.manifest, self.rows)
        self.assertEqual(self.manifest["test_repositories"],
                         sorted({sealed.repo_key(r["repo"]) for r in test}))
        self.assertEqual(self.manifest["dev_repositories"],
                         sorted({sealed.repo_key(r["repo"]) for r in dev}))
        self.assertEqual(len(self.manifest["test_repositories"]),
                         self.manifest["counts"]["test"]["repositories"])
        self.assertFalse(set(self.manifest["test_repositories"])
                         & set(self.manifest["dev_repositories"]))

    def test_repository_missing_from_the_frozen_list_is_rejected(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["test_repositories"].pop()
        manifest["test_repositories_sha256"] = sealed._digest(manifest["test_repositories"])
        manifest["manifest_sha256"] = sealed.manifest_digest(manifest)
        with self.assertRaises(sealed.SealedSplitError):
            sealed.split_rows(manifest, self.rows)

    def test_freezing_twice_gives_the_same_assignment(self):
        again = sealed.freeze(self.rows, frozen_at="2026-11-30T00:00:00+00:00")
        self.assertEqual(again, self.manifest)

    def test_row_order_does_not_matter(self):
        shuffled = list(reversed(self.rows))
        again = sealed.freeze(shuffled, frozen_at="2026-11-30T00:00:00+00:00")
        self.assertEqual(again["test_ids"], self.manifest["test_ids"])
        self.assertEqual(again["manifest_sha256"], self.manifest["manifest_sha256"])

    def test_label_changes_do_not_move_pairs(self):
        flipped = [dict(r, label=not r["label"]) for r in self.rows]
        again = sealed.freeze(flipped, frozen_at="2026-11-30T00:00:00+00:00")
        self.assertEqual(again["test_ids"], self.manifest["test_ids"])

    def test_edited_manifest_is_rejected(self):
        for edit in (
            lambda m: m["test_ids"].pop(),
            lambda m: m["dev_ids"].append("extra"),
            lambda m: m["test_repositories"].pop(),
            lambda m: m["dev_repositories"].append("extra/repo"),
            lambda m: m["test_repositories"].append(m["dev_repositories"][0]),
            lambda m: m.__setitem__("test_fraction", 0.5),
            lambda m: m.__setitem__("manifest_sha256", "0" * 64),
        ):
            broken = copy.deepcopy(self.manifest)
            edit(broken)
            with self.assertRaises(sealed.SealedSplitError):
                sealed.verify_manifest(broken)

    def test_unknown_pair_is_rejected(self):
        rows = self.rows + [{"instance_id": "new-pair", "repo": "x/y", "label": 1}]
        with self.assertRaises(sealed.SealedSplitError):
            sealed.split_rows(self.manifest, rows)

    def test_missing_pair_is_rejected_by_full_verification(self):
        with self.assertRaises(sealed.SealedSplitError):
            sealed.verify_against_rows(self.manifest, self.rows[:-3])

    def test_pair_on_the_wrong_side_is_rejected(self):
        moved = copy.deepcopy(self.rows)
        test_ids = set(self.manifest["test_ids"])
        index = next(i for i, r in enumerate(moved) if r["instance_id"] in test_ids)
        dev_repo = next(r["repo"] for r in moved if r["instance_id"] not in test_ids)
        moved[index]["repo"] = dev_repo
        with self.assertRaises(sealed.SealedSplitError):
            sealed.split_rows(self.manifest, moved)

    def test_bad_inputs_fail(self):
        with self.assertRaises(sealed.SealedSplitError):
            sealed.freeze(self.rows, fraction=0)
        with self.assertRaises(sealed.SealedSplitError):
            sealed.freeze(self.rows + self.rows[:1])
        with self.assertRaises(sealed.SealedSplitError):
            sealed.freeze(self.rows[:1])  # one repo cannot fill both sides


class ManifestStructureTests(unittest.TestCase):
    def setUp(self):
        self.rows = make_rows()
        self.manifest = sealed.freeze(
            self.rows, frozen_at="2026-11-30T00:00:00+00:00")

    def test_frozen_manifest_passes_structural_checks(self):
        sealed.verify_manifest(self.manifest)
        dev, test = sealed.verify_against_rows(self.manifest, self.rows)
        self.assertEqual(len(dev), self.manifest["counts"]["dev"]["pairs"])
        self.assertEqual(len(test), self.manifest["counts"]["test"]["pairs"])

    def test_split_rows_keeps_documented_partial_input_semantics(self):
        partial_rows = self.rows[:-3]
        dev, test = sealed.split_rows(self.manifest, partial_rows)
        self.assertEqual(len(dev) + len(test), len(partial_rows))
        with self.assertRaises(sealed.SealedSplitError):
            sealed.verify_against_rows(self.manifest, partial_rows)

    def test_full_verifier_rejects_absent_extra_declared_test_repository(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["test_repositories"].append("absent/repository")
        manifest["counts"]["test"]["repositories"] += 1
        rehash_manifest(manifest)

        # split_rows intentionally accepts partial repository coverage.
        self.assertEqual(len(sealed.split_rows(manifest, self.rows)[1]),
                         len(self.manifest["test_ids"]))
        with self.assertRaisesRegex(sealed.SealedSplitError, "repository names"):
            sealed.verify_against_rows(manifest, self.rows)

    def test_rehashed_duplicate_pair_ids_are_rejected(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["dev_ids"].append(manifest["dev_ids"][0])
        manifest["counts"]["dev"]["pairs"] += 1
        rehash_manifest(manifest)
        with self.assertRaisesRegex(sealed.SealedSplitError, "dev_ids.*duplicate"):
            sealed.verify_manifest(manifest)

    def test_rehashed_normalized_duplicate_repository_names_are_rejected(self):
        manifest = copy.deepcopy(self.manifest)
        repository = manifest["test_repositories"][0]
        manifest["test_repositories"].append("  " + repository.upper() + "  ")
        manifest["counts"]["test"]["repositories"] += 1
        rehash_manifest(manifest)
        with self.assertRaisesRegex(
                sealed.SealedSplitError, "test_repositories.*duplicate"):
            sealed.verify_manifest(manifest)

    def test_rehashed_malformed_or_inconsistent_counts_are_rejected(self):
        mutations = (
            lambda m: m.pop("counts"),
            lambda m: m["counts"].pop("test"),
            lambda m: m["counts"].__setitem__("dev", []),
            lambda m: m["counts"]["dev"].pop("pairs"),
            lambda m: m["counts"]["dev"].__setitem__(
                "pairs", m["counts"]["dev"]["pairs"] - 1),
            lambda m: m["counts"]["test"].__setitem__(
                "repositories", m["counts"]["test"]["repositories"] + 1),
            lambda m: m["counts"]["test"].__setitem__("conflicts", "1"),
            lambda m: m["counts"]["test"].__setitem__("conflicts", True),
            lambda m: m["counts"]["dev"].__setitem__("conflicts", -1),
            lambda m: m["counts"]["test"].__setitem__(
                "conflicts", m["counts"]["test"]["pairs"] + 1),
        )
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                manifest = copy.deepcopy(self.manifest)
                mutate(manifest)
                rehash_manifest(manifest)
                with self.assertRaises(sealed.SealedSplitError):
                    sealed.verify_manifest(manifest)

    def test_conflict_counts_are_bounded_but_not_recomputed_from_rows(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["counts"]["test"]["conflicts"] = 0
        rehash_manifest(manifest)
        sealed.verify_manifest(manifest)


class LedgerTests(unittest.TestCase):
    def test_second_look_needs_an_explicit_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ledger.json"
            self.assertEqual(sealed.read_ledger(path), [])
            sealed.check_unopened([], "abc")
            sealed.append_ledger(path, {"manifest_sha256": "abc", "run_at": "t1"})
            ledger = sealed.read_ledger(path)
            with self.assertRaises(sealed.SealedSplitError):
                sealed.check_unopened(ledger, "abc")
            self.assertEqual(len(sealed.check_unopened(ledger, "abc", allow_rerun=True)), 1)
            sealed.check_unopened(ledger, "different-manifest")
            sealed.append_ledger(path, {"manifest_sha256": "abc", "run_at": "t2"})
            self.assertEqual(len(sealed.read_ledger(path)), 2)

    def test_legacy_entry_without_manifest_digest_blocks_scoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ledger.json"
            sealed.append_ledger(path, {"run_at": "legacy"})
            with self.assertRaises(sealed.SealedSplitError):
                sealed.check_unopened(sealed.read_ledger(path), "abc")

    def test_failure_after_reservation_remains_in_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ledger.json"
            with self.assertRaisesRegex(RuntimeError, "synthetic failure"):
                with sealed.reserve_test_run(path, "abc"):
                    raise RuntimeError("synthetic failure")
            entries = sealed.read_ledger(path)
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0]["status"], "failed")
            with self.assertRaises(sealed.SealedSplitError):
                with sealed.reserve_test_run(path, "abc"):
                    self.fail("a failed run must still block an implicit rerun")
            with sealed.reserve_test_run(path, "abc", allow_rerun=True):
                pass
            entries = sealed.read_ledger(path)
            self.assertEqual([entry["status"] for entry in entries],
                             ["failed", "completed"])

    def test_process_exit_after_reservation_leaves_a_durable_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ledger.json"
            context = multiprocessing.get_context("spawn")
            ready = context.Event()
            process = context.Process(target=_crash_after_test_run,
                                      args=(str(path), ready))
            process.start()
            try:
                self.assertTrue(ready.wait(10), "process did not reserve the ledger")
            finally:
                process.join(10)
                if process.is_alive():
                    process.terminate()
                    process.join(5)
            self.assertEqual(process.exitcode, 23)
            entries = sealed.read_ledger(path)
            self.assertEqual([entry["status"] for entry in entries], ["started"])
            with self.assertRaises(sealed.SealedSplitError):
                with sealed.reserve_test_run(path, "manifest"):
                    self.fail("a crashed run must block an implicit rerun")
            with sealed.reserve_test_run(path, "manifest", allow_rerun=True):
                pass
            self.assertEqual([entry["status"] for entry in sealed.read_ledger(path)],
                             ["started", "completed"])

    def test_manifest_change_before_reservation_aborts_scoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            rows = make_rows()
            original = sealed.freeze(rows, frozen_at="2026-11-30T00:00:00+00:00")
            changed = sealed.freeze(rows, salt="changed",
                                    frozen_at="2026-11-30T00:00:00+00:00")
            manifest_path, ledger = tmp / "manifest.json", tmp / "ledger.json"
            manifest_path.write_text(json.dumps(changed), encoding="utf-8")
            with self.assertRaisesRegex(sealed.SealedSplitError, "manifest changed"):
                with sealed.reserve_test_run(
                        ledger, original["manifest_sha256"], manifest_path=manifest_path):
                    self.fail("a replaced manifest must not be scored")
            self.assertEqual(sealed.read_ledger(ledger), [])

    def test_allow_rerun_cannot_race_an_active_scorer(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ledger.json"
            context = multiprocessing.get_context("spawn")
            ready, release, outcomes = context.Event(), context.Event(), context.Queue()
            process = context.Process(target=_hold_test_run,
                                      args=(str(path), ready, release, outcomes))
            process.start()
            try:
                self.assertTrue(ready.wait(10), "first process did not reserve the ledger")
                with self.assertRaisesRegex(sealed.SealedSplitError, "in progress"):
                    with sealed.reserve_test_run(path, "manifest", allow_rerun=True):
                        self.fail("a rerun raced an active scorer")
                self.assertEqual(len(sealed.read_ledger(path)), 1)
            finally:
                release.set()
                process.join(10)
                if process.is_alive():
                    process.terminate()
                    process.join(5)
            self.assertEqual(process.exitcode, 0)
            self.assertEqual(outcomes.get(timeout=5), "completed")


class FreezeScriptTests(unittest.TestCase):
    def write_pairs(self, directory, rows):
        path = Path(directory) / "pairs.csv"
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["pair_id", "repo", "label"])
            writer.writeheader()
            for row in rows:
                writer.writerow({"pair_id": row["instance_id"], "repo": row["repo"],
                                 "label": "conflict" if row["label"] else "clean"})
        return path

    def test_writes_once_and_refuses_to_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            pairs = self.write_pairs(tmp, make_rows())
            out, ledger = Path(tmp) / "sealed.json", Path(tmp) / "ledger.json"
            repos = Path(tmp) / "repos.txt"
            args = ["--pairs", str(pairs), "--out", str(out), "--ledger", str(ledger),
                    "--repos-out", str(repos)]
            freezer.main(args)
            manifest = json.loads(out.read_text(encoding="utf-8"))
            sealed.verify_manifest(manifest)
            self.assertEqual(repos.read_text(encoding="utf-8").split(),
                             manifest["test_repositories"])
            self.assertEqual(manifest["source_sha256"], freezer.sha256_file(pairs))
            with self.assertRaises(SystemExit):
                freezer.main(args)
            freezer.main(args + ["--force"])

    def test_freeze_cannot_race_an_active_test_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            pairs = self.write_pairs(tmp, make_rows())
            out, ledger = Path(tmp) / "sealed.json", Path(tmp) / "ledger.json"
            with sealed.reserve_test_run(ledger, "active"):
                with self.assertRaises(SystemExit):
                    freezer.main(["--pairs", str(pairs), "--out", str(out),
                                  "--ledger", str(ledger), "--force",
                                  "--repos-out", str(Path(tmp) / "repos.txt")])
                self.assertFalse(out.exists())

    def test_source_hash_ignores_windows_line_endings(self):
        with tempfile.TemporaryDirectory() as tmp:
            unix, windows = Path(tmp) / "unix.csv", Path(tmp) / "windows.csv"
            unix.write_bytes(b"pair_id,repo,label\na,o/r,clean\n")
            windows.write_bytes(b"pair_id,repo,label\r\na,o/r,clean\r\n")
            self.assertEqual(freezer.sha256_file(unix), freezer.sha256_file(windows))

    def test_refuses_after_the_test_set_was_scored(self):
        with tempfile.TemporaryDirectory() as tmp:
            pairs = self.write_pairs(tmp, make_rows())
            out, ledger = Path(tmp) / "sealed.json", Path(tmp) / "ledger.json"
            sealed.append_ledger(ledger, {"manifest_sha256": "x", "run_at": "t"})
            with self.assertRaises(SystemExit):
                freezer.main(["--pairs", str(pairs), "--out", str(out),
                              "--ledger", str(ledger), "--force",
                              "--repos-out", str(Path(tmp) / "repos.txt")])

    def test_committed_manifest_matches_the_public_pair_list(self):
        manifest_path = ROOT / "data/natural-cohort-2026-11/sealed-split.json"
        if not manifest_path.is_file():
            self.skipTest("manifest not frozen yet")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        rows = freezer.read_pairs(freezer.PAIRS)
        sealed.verify_against_rows(manifest, rows)
        self.assertEqual(manifest["source_sha256"], freezer.sha256_file(freezer.PAIRS))
        listed = freezer.REPOS_OUT.read_text(encoding="utf-8").split()
        self.assertEqual(listed, manifest["test_repositories"])


if __name__ == "__main__":
    unittest.main()
