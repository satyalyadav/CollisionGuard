"""Compute repository-history features for a small natural-cohort pilot.

The job clones each repository without blobs, cuts history at the pair's
earliest PR creation time, and records churn, hot paths, authors and activity.
It uses only the standard library and the git CLI.

    .venv/bin/python scripts/sol_history_pilot.py \
        --manifest data/history-pilot-manifest.json \
        --out data/history-pilot.json \
        --scratch /scratch/$USER/cg-history --workers 4
"""

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path


def _run(cmd, timeout, cwd=None):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True,
                          timeout=timeout)


def _timestamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _iso(value):
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log_stats(repo_dir, cut, days):
    since = _iso(cut - timedelta(days=days))
    until = _iso(cut)
    cmd = ["git", "-C", str(repo_dir), "log", f"--since={since}",
           f"--before={until}", "--format=@@%H%x09%an", "--name-only"]
    proc = _run(cmd, 300)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip()[-500:])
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


def _scalar(repo_dir, args, timeout=120):
    proc = _run(["git", "-C", str(repo_dir)] + args, timeout)
    return proc.stdout.strip() if proc.returncode == 0 else ""


def process(pair, scratch, clone_timeout):
    repo = pair["repo"]
    cut = min(_timestamp(pair["created_a"]), _timestamp(pair["created_b"]))
    slug = repo.replace("/", "__")
    repo_dir = scratch / "repos" / slug
    record = {
        "instance_id": pair["instance_id"],
        "repo": repo,
        "label": pair["label"],
        "language": pair.get("language"),
        "created_a": pair["created_a"],
        "created_b": pair["created_b"],
        "cut": _iso(cut),
        "tree_files": pair.get("tree_files"),
        "clone_ok": False,
        "error": None,
    }
    try:
        if not repo_dir.exists():
            repo_dir.parent.mkdir(parents=True, exist_ok=True)
            proc = _run(
                ["git", "clone", "--filter=blob:none", "--no-checkout",
                 "--single-branch", "--quiet",
                 f"https://github.com/{repo}.git", str(repo_dir)],
                clone_timeout,
            )
            if proc.returncode != 0:
                raise RuntimeError(proc.stderr.strip()[-500:])
        record["clone_ok"] = True
        for days in (30, 90, 365):
            stats = _log_stats(repo_dir, cut, days)
            record[f"commits_{days}d"] = stats["commits"]
            record[f"authors_{days}d"] = stats["authors"]
            record[f"author_entropy_{days}d"] = stats["author_entropy"]
            record[f"path_events_{days}d"] = stats["path_events"]
            record[f"paths_{days}d"] = stats["paths"]
            record[f"top_paths_{days}d"] = stats["top_paths"]
            record[f"top_path_share_{days}d"] = stats["top_path_share"]
        record["commits_total_before"] = int(
            _scalar(repo_dir, ["rev-list", "--count", f"--before={_iso(cut)}", "HEAD"]) or 0
        )
        record["merge_commits_90d"] = int(
            _scalar(repo_dir, ["rev-list", "--count", "--merges",
                               f"--since={_iso(cut - timedelta(days=90))}",
                               f"--before={_iso(cut)}", "HEAD"]) or 0
        )
        roots = _scalar(repo_dir, ["rev-list", "--max-parents=0", "HEAD"]).splitlines()
        first_line = roots[-1] if roots else ""
        if first_line:
            stamp = _scalar(repo_dir, ["show", "-s", "--format=%ct", first_line])
            if stamp:
                record["repo_age_days"] = round(
                    (cut - datetime.fromtimestamp(int(stamp), timezone.utc)).total_seconds()
                    / 86400, 2
                )
        record["default_branch"] = _scalar(
            repo_dir, ["rev-parse", "--abbrev-ref", "HEAD"])
        record["history_available"] = int(record.get("commits_total_before", 0)) > 0
        if record.get("repo_age_days", 0) < 0:
            record["repo_age_days"] = 0.0
    except Exception as exc:  # keep the pilot going when one repository fails
        record["error"] = f"{type(exc).__name__}: {exc}"
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--clone-timeout", type=int, default=900)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)

    pairs = json.loads(args.manifest.read_text(encoding="utf-8"))
    if args.limit:
        pairs = pairs[:args.limit]
    args.scratch.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out.with_suffix(".jsonl")
    done = {}
    if checkpoint.exists():
        for line in checkpoint.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
                done[record["instance_id"]] = record
            except json.JSONDecodeError:
                continue
        print(f"resuming with {len(done)} checkpointed pairs", flush=True)
    todo = [pair for pair in pairs if pair["instance_id"] not in done]
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(process, pair, args.scratch, args.clone_timeout): pair
                   for pair in todo}
        with checkpoint.open("a", encoding="utf-8") as handle:
            for future in as_completed(futures):
                pair = futures[future]
                record = future.result()
                done[pair["instance_id"]] = record
                handle.write(json.dumps(record) + "\n")
                handle.flush()
                status = "ok" if record["clone_ok"] and not record["error"] else "FAIL"
                print(f"{status:4} {pair['label']:8} {pair['repo']}", flush=True)
    records = sorted(done.values(), key=lambda item: item["instance_id"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "pairs": len(records),
        "ok": sum(1 for item in records if item["clone_ok"] and not item["error"]),
        "failed": sum(1 for item in records if item["error"]),
        "records": records,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out} ({len(records)} pairs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
