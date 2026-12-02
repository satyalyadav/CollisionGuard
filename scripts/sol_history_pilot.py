"""Compute repository-history features for a natural-cohort history pilot.

The collector clones each repository without blobs and reads history as it
stood before the pair opened. The cut time is the earlier PR creation time.
That time is a retrospective proxy for dispatch, not a dispatch timestamp.

History queries are anchored to a first-parent cutoff commit. Plain
``git log --before=CUT HEAD`` can include commits from branches that were
merged after the cut, because their commit dates precede the merge date. The
anchor is the newest first-parent commit before the cut, and every history
query starts there.

Checkpoints carry a collector schema and a manifest fingerprint, so records
from older semantics are ignored. Clones are serialized per repository and
renamed into place only after validation; broken cache directories are
quarantined instead of reused.

    .venv/bin/python scripts/sol_history_pilot.py \
        --manifest data/history-pilot-manifest.json \
        --out data/history-pilot.json \
        --scratch /scratch/$USER/cg-history --workers 2
"""

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time
import uuid
from collections import Counter
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

COLLECTOR_SCHEMA = "history-first-parent-anchor-v1"
CUT_BASIS = "earliest_pr_created_retrospective_proxy"
WINDOWS = (30, 90, 365)
GITHUB_REPO = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


class GitError(RuntimeError):
    """A local git command failed."""


class CloneError(GitError):
    """A repository clone failed or produced no usable checkout."""


class GitTimeout(TimeoutError):
    """A git command exceeded its per-command cap."""


class LockTimeout(RuntimeError):
    """A per-repository clone lock was not acquired in time."""


def _run(cmd, timeout, cwd=None):
    """Run a command in its own process group and kill the group on timeout."""
    proc = subprocess.Popen(
        cmd, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.communicate()
        raise GitTimeout(f"timed out after {timeout}s: {' '.join(cmd[:4])}")
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)


def _timestamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _iso(value):
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _is_github_repo(source):
    return bool(GITHUB_REPO.match(source))


def _clone_command(source, dest):
    """Return the clone command. Remote GitHub clones go through gh."""
    flags = ["--filter=blob:none", "--no-checkout", "--single-branch", "--quiet"]
    if _is_github_repo(source):
        return ["gh", "repo", "clone", source, str(dest), "--", *flags]
    return ["git", "clone", *flags, source, str(dest)]


def _clone_repo(source, dest, timeout):
    if _is_github_repo(source) and shutil.which("gh") is None:
        raise CloneError("gh CLI is not installed")
    started = time.monotonic()
    proc = _run(_clone_command(source, dest), timeout)
    elapsed = time.monotonic() - started
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()[-500:]
        raise CloneError(detail or f"git clone exited {proc.returncode}")
    return elapsed


def _dir_bytes(root):
    total = 0
    for directory, _dirs, files in os.walk(root):
        for name in files:
            try:
                total += os.lstat(os.path.join(directory, name)).st_size
            except OSError:
                continue
    return total


def _is_valid_repo(repo_dir):
    if not repo_dir.is_dir():
        return False
    proc = _run(["git", "-C", str(repo_dir), "rev-parse", "--verify",
                 "HEAD^{commit}"], 30)
    return proc.returncode == 0


def _pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _lock_stale(path, lock_timeout):
    try:
        age = time.time() - path.stat().st_mtime
    except FileNotFoundError:
        return False
    if age > lock_timeout + 300:
        return True
    try:
        info = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if info.get("host") == socket.gethostname():
        pid = info.get("pid")
        if isinstance(pid, int) and not _pid_alive(pid):
            return True
    return False


@contextmanager
def _repo_lock(path, timeout):
    """Serialize clone and cache repair for one repository slug."""
    path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + max(1.0, timeout)
    token = json.dumps({"pid": os.getpid(), "host": socket.gethostname(),
                        "at": _iso(datetime.now(timezone.utc))})
    while True:
        try:
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                                 0o644)
        except FileExistsError:
            if _lock_stale(path, timeout):
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
                continue
            if time.monotonic() >= deadline:
                raise LockTimeout(f"clone lock busy: {path.name}")
            time.sleep(0.2)
            continue
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(token)
        break
    try:
        yield
    finally:
        try:
            path.unlink()
        except FileNotFoundError:
            pass


def _ensure_repo(repo_dir, source, scratch, clone_timeout):
    """Reuse a valid cache, quarantine a broken one, or clone atomically."""
    lock_path = scratch / "locks" / f"{repo_dir.name}.lock"
    with _repo_lock(lock_path, clone_timeout):
        if _is_valid_repo(repo_dir):
            return {"performed": False, "seconds": 0.0,
                    "bytes": _dir_bytes(repo_dir), "recovered": False}
        recovered = False
        if repo_dir.exists():
            quarantine = scratch / "quarantine"
            quarantine.mkdir(parents=True, exist_ok=True)
            target = quarantine / (
                f"{repo_dir.name}-{int(time.time())}-{uuid.uuid4().hex[:8]}")
            try:
                os.replace(repo_dir, target)
            except OSError:
                shutil.rmtree(repo_dir, ignore_errors=True)
            recovered = True
        temp_root = scratch / "tmp"
        temp_root.mkdir(parents=True, exist_ok=True)
        temp = temp_root / (
            f"{repo_dir.name}-{os.getpid()}-{uuid.uuid4().hex[:8]}")
        try:
            seconds = _clone_repo(source, temp, clone_timeout)
            if not _is_valid_repo(temp):
                raise CloneError("clone has no usable commit")
            repo_dir.parent.mkdir(parents=True, exist_ok=True)
            os.replace(temp, repo_dir)
            return {"performed": True, "seconds": seconds,
                    "bytes": _dir_bytes(repo_dir), "recovered": recovered}
        finally:
            if temp.exists():
                shutil.rmtree(temp, ignore_errors=True)


def _scalar(repo_dir, args, timeout=120):
    proc = _run(["git", "-C", str(repo_dir)] + args, timeout)
    return proc.stdout.strip() if proc.returncode == 0 else ""


def resolve_cutoff(repo_dir, cut):
    """Return the newest first-parent commit at or before the cut."""
    proc = _run(["git", "-C", str(repo_dir), "rev-list", "--first-parent",
                 f"--before={_iso(cut)}", "--max-count=1", "HEAD"], 180)
    if proc.returncode != 0:
        raise GitError(proc.stderr.strip()[-500:] or "rev-list failed")
    commit = proc.stdout.strip().splitlines()[0] if proc.stdout.strip() else ""
    if not commit:
        return None
    stamp = _scalar(repo_dir, ["show", "-s", "--format=%ct", commit])
    committed_at = None
    if stamp:
        committed_at = _iso(datetime.fromtimestamp(int(stamp), timezone.utc))
    return {"commit": commit, "committed_at": committed_at}


def _count(repo_dir, args, timeout=180):
    proc = _run(["git", "-C", str(repo_dir), "rev-list", "--count"] + args,
                timeout)
    if proc.returncode != 0:
        raise GitError(proc.stderr.strip()[-500:] or "rev-list --count failed")
    return int(proc.stdout.strip() or 0)


def _log_stats(repo_dir, anchor, cut, days):
    since = _iso(cut - timedelta(days=days))
    until = _iso(cut)
    cmd = ["git", "-C", str(repo_dir), "log", anchor, f"--since={since}",
           f"--before={until}", "--format=@@%H%x09%an", "--name-only"]
    proc = _run(cmd, 300)
    if proc.returncode != 0:
        raise GitError(proc.stderr.strip()[-500:])
    commits = 0
    authors = []
    paths = Counter()
    for line in proc.stdout.splitlines():
        if line.startswith("@@"):
            commits += 1
            parts = line[2:].split("\t")
            if len(parts) > 1:
                authors.append(parts[1])
        elif line.strip():
            paths[line.strip()] += 1
    author_counts = Counter(authors)
    total_authors = sum(author_counts.values())
    entropy = 0.0
    if total_authors:
        entropy = -sum((count / total_authors) * math.log(count / total_authors)
                       for count in author_counts.values())
    top = paths.most_common(20)
    path_events = sum(paths.values())
    return {
        "commits": commits,
        "authors": len(author_counts),
        "author_entropy": entropy,
        "path_events": path_events,
        "paths": len(paths),
        "top_paths": [{"path": path, "changes": count} for path, count in top],
        "top_path_share": (sum(count for _, count in top) / path_events
                           if path_events else 0.0),
    }


def pair_key(pair):
    fields = ("repo", "pr_a", "pr_b", "created_a", "created_b", "label",
              "language", "tree_files")
    payload = {name: pair.get(name) for name in fields}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]


def _empty_record(pair):
    record = {
        "instance_id": pair["instance_id"],
        "repo": pair["repo"],
        "label": pair["label"],
        "language": pair.get("language"),
        "created_a": pair["created_a"],
        "created_b": pair["created_b"],
        "cut": None,
        "cut_basis": CUT_BASIS,
        "collector_schema": COLLECTOR_SCHEMA,
        "pair_key": pair_key(pair),
        "tree_files": pair.get("tree_files"),
        "clone_ok": False,
        "clone_performed": False,
        "clone_seconds": 0.0,
        "clone_bytes": 0,
        "repo_cache_recovered": False,
        "anchor": None,
        "history_available": False,
        "commits_total_before": 0,
        "merge_commits_90d": 0,
        "repo_age_days": None,
        "default_branch": None,
        "elapsed_seconds": 0.0,
        "error_kind": None,
        "error": None,
    }
    for days in WINDOWS:
        record[f"commits_{days}d"] = 0
        record[f"authors_{days}d"] = 0
        record[f"author_entropy_{days}d"] = 0.0
        record[f"path_events_{days}d"] = 0
        record[f"paths_{days}d"] = 0
        record[f"top_paths_{days}d"] = []
        record[f"top_path_share_{days}d"] = 0.0
    return record


def _error_kind(exc):
    if isinstance(exc, CloneError):
        return "clone_failed"
    if isinstance(exc, GitTimeout):
        return "timeout"
    if isinstance(exc, LockTimeout):
        return "lock_timeout"
    if isinstance(exc, FileNotFoundError):
        return "missing_tool"
    if isinstance(exc, PermissionError):
        return "permission"
    return "git_error"


def process(pair, scratch, clone_timeout, source=None, compare_legacy=False):
    """Collect one pair. ``source`` overrides the clone source for tests."""
    record = _empty_record(pair)
    started = time.monotonic()
    try:
        cut = min(_timestamp(pair["created_a"]),
                  _timestamp(pair["created_b"]))
        record["cut"] = _iso(cut)
        slug = pair["repo"].replace("/", "__")
        repo_dir = scratch / "repos" / slug
        info = _ensure_repo(repo_dir, source or pair["repo"], scratch,
                            clone_timeout)
        record.update({
            "clone_ok": True,
            "clone_performed": info["performed"],
            "clone_seconds": round(info["seconds"], 3),
            "clone_bytes": info["bytes"],
            "repo_cache_recovered": info["recovered"],
        })
        anchor = resolve_cutoff(repo_dir, cut)
        if anchor is None:
            return record
        record["anchor"] = anchor
        record["history_available"] = True
        for days in WINDOWS:
            stats = _log_stats(repo_dir, anchor["commit"], cut, days)
            record[f"commits_{days}d"] = stats["commits"]
            record[f"authors_{days}d"] = stats["authors"]
            record[f"author_entropy_{days}d"] = stats["author_entropy"]
            record[f"path_events_{days}d"] = stats["path_events"]
            record[f"paths_{days}d"] = stats["paths"]
            record[f"top_paths_{days}d"] = stats["top_paths"]
            record[f"top_path_share_{days}d"] = stats["top_path_share"]
        record["commits_total_before"] = _count(
            repo_dir, [anchor["commit"]])
        record["merge_commits_90d"] = _count(
            repo_dir, ["--merges", f"--since={_iso(cut - timedelta(days=90))}",
                       f"--before={_iso(cut)}", anchor["commit"]])
        roots = _scalar(
            repo_dir, ["rev-list", "--max-parents=0", anchor["commit"]]
        ).splitlines()
        first_line = roots[-1] if roots else ""
        if first_line:
            stamp = _scalar(repo_dir, ["show", "-s", "--format=%ct",
                                       first_line])
            if stamp:
                age = (cut - datetime.fromtimestamp(
                    int(stamp), timezone.utc)).total_seconds() / 86400
                record["repo_age_days"] = round(max(0.0, age), 2)
        record["default_branch"] = _scalar(
            repo_dir, ["rev-parse", "--abbrev-ref", "HEAD"])
        if compare_legacy:
            record["legacy_commits_total_before"] = _count(
                repo_dir, [f"--before={_iso(cut)}", "HEAD"])
            record["legacy_commits_90d"] = _count(
                repo_dir, [f"--since={_iso(cut - timedelta(days=90))}",
                           f"--before={_iso(cut)}", "HEAD"])
    except Exception as exc:  # keep the pilot going when one repository fails
        record["error_kind"] = _error_kind(exc)
        record["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        record["elapsed_seconds"] = round(time.monotonic() - started, 3)
    return record


def load_checkpoint(path, pairs, schema=COLLECTOR_SCHEMA):
    """Load only records that match this collector and current manifest row."""
    done = {}
    bad_lines = 0
    stale = 0
    if not path.exists():
        return done, {"bad_lines": 0, "stale_skipped": 0}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            bad_lines += 1
            continue
        pair = pairs.get(record.get("instance_id"))
        if (record.get("collector_schema") != schema or pair is None
                or record.get("pair_key") != pair_key(pair)):
            stale += 1
            continue
        done[record["instance_id"]] = record
    return done, {"bad_lines": bad_lines, "stale_skipped": stale}


def _atomic_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temp.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, indent=2) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def _median(values):
    return round(statistics.median(values), 3) if values else 0.0


def _p90(values):
    if not values:
        return 0.0
    ordered = sorted(values)
    return round(ordered[int((len(ordered) - 1) * 0.9)], 3)


def _manifest_scope(path):
    if path is None:
        return None
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(rows, list):
        return None
    repos = {row.get("repo") for row in rows if row.get("repo")}
    return {"pairs": len(rows), "repositories": len(repos)}


def _public_summary(records, manifest_pairs, full_manifest, elapsed_seconds,
                    checkpoint_stats):
    """Return aggregates only. No repository names or per-pair rows."""
    considered = [record for record in records
                  if record.get("collector_schema") == COLLECTOR_SCHEMA]
    clone_rows = [record for record in considered
                  if record.get("clone_performed")]
    clone_seconds = [record["clone_seconds"] for record in clone_rows
                     if record.get("clone_seconds")]
    clone_bytes = [record["clone_bytes"] for record in clone_rows
                   if record.get("clone_bytes")]
    query_seconds = []
    for record in considered:
        clone = record.get("clone_seconds", 0.0) if record.get(
            "clone_performed") else 0.0
        query_seconds.append(max(0.0, record.get("elapsed_seconds", 0.0)
                                 - clone))
    failures = Counter(record["error_kind"] for record in considered
                       if record.get("error_kind"))
    legacy = [record for record in considered
              if "legacy_commits_total_before" in record]
    legacy_total_gt = sum(
        1 for record in legacy
        if record["legacy_commits_total_before"]
        > record.get("commits_total_before", 0))
    legacy_total_excess = sum(
        max(0, record["legacy_commits_total_before"]
            - record.get("commits_total_before", 0)) for record in legacy)
    legacy_window_gt = sum(
        1 for record in legacy
        if record.get("legacy_commits_90d", 0) > record.get("commits_90d", 0))
    legacy_window_excess = sum(
        max(0, record.get("legacy_commits_90d", 0)
            - record.get("commits_90d", 0)) for record in legacy)
    legacy_total_lt = sum(
        1 for record in legacy
        if record["legacy_commits_total_before"]
        < record.get("commits_total_before", 0))
    legacy_window_lt = sum(
        1 for record in legacy
        if record.get("legacy_commits_90d", 0) < record.get("commits_90d", 0))
    repos = {record["repo"] for record in considered if record.get("repo")}
    common = {
        "generated_at": _iso(datetime.now(timezone.utc)),
        "collector_schema": COLLECTOR_SCHEMA,
        "cut_basis": CUT_BASIS,
        "cut_note": ("The cut is the earlier PR creation time. It is a "
                     "retrospective proxy for dispatch, not the dispatch "
                     "timestamp."),
        "scope": {
            "records": len(considered),
            "repositories": len(repos),
            "manifest_pairs": manifest_pairs,
            "full_manifest": full_manifest,
        },
        "coverage": {
            "ok": sum(1 for record in considered
                      if record.get("clone_ok") and not record.get("error")),
            "failed": sum(1 for record in considered
                          if record.get("error")),
            "clone_ok": sum(1 for record in considered
                            if record.get("clone_ok")),
            "anchor_available": sum(1 for record in considered
                                    if record.get("history_available")),
            "no_anchor": sum(1 for record in considered
                             if record.get("clone_ok")
                             and not record.get("history_available")
                             and not record.get("error")),
            "with_90d_history": sum(1 for record in considered
                                    if record.get("commits_90d", 0) > 0),
        },
        "failures": dict(sorted(failures.items())),
        "clone": {
            "measured": len(clone_rows),
            "reused": sum(1 for record in considered
                          if record.get("clone_ok")
                          and not record.get("clone_performed")),
            "seconds_total": round(sum(clone_seconds), 3),
            "seconds_median": _median(clone_seconds),
            "seconds_p90": _p90(clone_seconds),
            "seconds_max": round(max(clone_seconds), 3) if clone_seconds else 0.0,
            "bytes_total": sum(clone_bytes),
            "bytes_median": int(_median(clone_bytes)),
            "bytes_p90": int(_p90(clone_bytes)),
            "bytes_max": max(clone_bytes) if clone_bytes else 0,
        },
        "history": {
            "records": sum(1 for record in considered
                           if record.get("history_available")),
            "commits_total_before_sum": sum(
                record.get("commits_total_before", 0)
                for record in considered),
            "commits_90d_sum": sum(record.get("commits_90d", 0)
                                   for record in considered),
            "path_events_90d_sum": sum(record.get("path_events_90d", 0)
                                       for record in considered),
            "authors_90d_sum": sum(record.get("authors_90d", 0)
                                   for record in considered),
        },
        "legacy_comparison": ({
            "records": len(legacy),
            "total_commits_greater": legacy_total_gt,
            "total_commits_less": legacy_total_lt,
            "total_commits_excess": legacy_total_excess,
            "window_commits_greater": legacy_window_gt,
            "window_commits_less": legacy_window_lt,
            "window_commits_excess": legacy_window_excess,
        } if legacy else None),
        "runtime": {
            "elapsed_seconds": round(elapsed_seconds, 3),
            "query_seconds_median": _median(query_seconds),
            "query_seconds_p90": _p90(query_seconds),
            "query_seconds_max": (round(max(query_seconds), 3)
                                  if query_seconds else 0.0),
        },
        "checkpoint": checkpoint_stats,
        "caveats": [
            "The cut time is a retrospective proxy for dispatch, not the "
            "dispatch timestamp.",
            "Anchoring excludes branches merged after the cut. A later clone "
            "cannot recover force-pushed or deleted history.",
            "Clone time and size come from the measured blobless, "
            "no-checkout clones. The measured repositories are not a random "
            "sample of the full manifest, so the projection is a coarse "
            "scenario range, not a confidence interval.",
            "Full-run estimates assume measured clone cost scales with the "
            "number of unique repositories and history-query cost with pairs. "
            "Network limits, per-clone caps and scratch quota can change the "
            "result.",
            "This summary contains counts and totals only. Per-pair records "
            "stay in the private scratch checkpoint.",
        ],
    }
    if full_manifest:
        full_pairs = full_manifest["pairs"]
        full_repos = full_manifest["repositories"]
        mean_clone = (sum(clone_seconds) / len(clone_seconds)
                      if clone_seconds else 0.0)
        median_clone = _median(clone_seconds)
        p90_clone = _p90(clone_seconds)
        max_clone = max(clone_seconds) if clone_seconds else 0.0
        mean_bytes = (sum(clone_bytes) / len(clone_bytes)
                      if clone_bytes else 0.0)
        median_bytes = _median(clone_bytes)
        p90_bytes = _p90(clone_bytes)
        query_med = _median(query_seconds)
        query_p90 = _p90(query_seconds)
        query_max = (round(max(query_seconds), 3)
                     if query_seconds else 0.0)
        workers = {}
        for count in (4, 8):
            base = full_pairs * query_med
            lower = ((full_repos * median_clone + base) / count * 1.25)
            central = ((full_repos * mean_clone + base) / count * 1.25)
            upper = ((full_repos * p90_clone
                      + full_pairs * query_p90) / count * 1.25)
            observed_max = ((full_repos * max_clone
                             + full_pairs * query_max) / count * 1.25)
            workers[str(count)] = {
                "wall_seconds_lower": round(lower),
                "wall_seconds_central": round(central),
                "wall_seconds_upper": round(upper),
                "wall_seconds_observed_max": round(observed_max),
            }
        common["full_run_estimate"] = {
            "basis": {
                "measured_clones": len(clone_seconds),
                "unique_repositories": full_repos,
                "pairs": full_pairs,
                "clone_seconds_median": median_clone,
                "clone_seconds_mean": round(mean_clone, 3),
                "clone_seconds_p90": p90_clone,
                "clone_seconds_max": round(max_clone, 3),
                "query_seconds_median": query_med,
                "query_seconds_p90": query_p90,
                "query_seconds_max": query_max,
                "clone_bytes_median": int(median_bytes),
                "clone_bytes_mean": int(mean_bytes),
                "clone_bytes_p90": int(p90_bytes),
            },
            "projected_wall": workers,
            "projected_storage": {
                "lower_bytes": int(full_repos * median_bytes * 1.3),
                "central_bytes": int(full_repos * mean_bytes * 1.3),
                "upper_bytes": int(full_repos * p90_bytes * 1.3),
            },
            "asu_trigger": {
                "condition": ("Pilot has at least 24 of 25 pairs with a valid "
                              "clone and anchor, no timeout or lock failure, "
                              "free cluster scratch above twice the projected "
                              "upper storage, and the 8-worker observed-max "
                              "projection below the 8-hour Slurm limit."),
                "command": "sbatch slurm/history-full.sbatch",
            },
        }
    return common


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--clone-timeout", type=int, default=900)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--public-out", type=Path)
    parser.add_argument("--full-manifest", type=Path)
    parser.add_argument("--compare-legacy", action="store_true")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    started = time.monotonic()
    pairs = json.loads(args.manifest.read_text(encoding="utf-8"))
    if not isinstance(pairs, list):
        raise SystemExit("manifest must be a JSON list")
    if args.limit:
        pairs = pairs[:args.limit]
    pairs_by_id = {pair["instance_id"]: pair for pair in pairs}
    if (any(_is_github_repo(pair["repo"]) for pair in pairs)
            and shutil.which("gh") is None):
        raise SystemExit("gh CLI is required for GitHub clones")
    args.scratch.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out.with_suffix(".jsonl")
    done, checkpoint_stats = load_checkpoint(checkpoint, pairs_by_id)
    if checkpoint_stats["bad_lines"] or checkpoint_stats["stale_skipped"]:
        print(f"checkpoint: skipped {checkpoint_stats['bad_lines']} malformed "
              f"and {checkpoint_stats['stale_skipped']} stale rows", flush=True)
    if done:
        print(f"resuming with {len(done)} valid checkpointed pairs",
              flush=True)
    todo = [pair for pair in pairs
            if pair["instance_id"] not in done
            or done[pair["instance_id"]].get("error")]
    if todo:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = {
                pool.submit(process, pair, args.scratch, args.clone_timeout,
                            None, args.compare_legacy): pair
                for pair in todo
            }
            with checkpoint.open("a", encoding="utf-8") as handle:
                for future in as_completed(futures):
                    pair = futures[future]
                    record = future.result()
                    done[pair["instance_id"]] = record
                    handle.write(json.dumps(record) + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                    status = ("ok" if record["clone_ok"]
                              and not record["error"] else "FAIL")
                    print(f"{status:4} {pair['label']:8} {pair['repo']} "
                          f"{record['elapsed_seconds']:.1f}s "
                          f"{record['clone_bytes'] / 1e6:.1f}MB", flush=True)
    selected = [done[pair["instance_id"]] for pair in pairs
                if pair["instance_id"] in done]
    payload = {
        "collector_schema": COLLECTOR_SCHEMA,
        "cut_basis": CUT_BASIS,
        "generated_at": _iso(datetime.now(timezone.utc)),
        "pairs": len(selected),
        "ok": sum(1 for record in selected
                  if record["clone_ok"] and not record["error"]),
        "failed": sum(1 for record in selected if record["error"]),
        "records": selected,
    }
    _atomic_json(args.out, payload)
    elapsed = time.monotonic() - started
    if args.public_out:
        full_manifest = _manifest_scope(args.full_manifest)
        summary = _public_summary(selected, len(pairs), full_manifest,
                                  elapsed, checkpoint_stats)
        _atomic_json(args.public_out, summary)
    print(f"wrote {args.out} ({len(selected)} pairs) in {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
