#!/usr/bin/env python3
"""Development-only history-localized edit suggestion experiment.

Subcommands are preflight, collect and evaluate. The frozen protocol is
verified before any collection or fit. The checkpoint is private and contains
numeric per-pair features only. The public output is aggregate only.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from collisionguard.prestart_history import (  # noqa: E402
    HistoryError,
    collect,
    evaluate,
    final_coefficients,
    load_history_cohort,
    load_protocol,
    preflight,
    read_checkpoint,
)
from collisionguard.prestart_learned import (  # noqa: E402
    ProtocolError,
    sha256_file,
)

DEFAULT_PROTOCOL = ROOT / "data/natural-cohort-2026-11/prestart-history-localized-protocol.json"
DEFAULT_PRIVATE = Path("/home/satyal/cse-572/Project/data/private")
DEFAULT_WORK = Path("/home/satyal/collisionguard-private/history-localized-dev")
DEFAULT_CHECKPOINT = DEFAULT_WORK / "checkpoint.jsonl"
DEFAULT_OUT = ROOT / "data/natural-cohort-2026-11/prestart-history-localized-experiment.json"


def resolve(path: str, private_root: Path) -> Path:
    value = Path(path)
    if value.exists():
        return value
    prefix = "data/private/"
    if path.startswith(prefix):
        candidate = private_root / path[len(prefix):]
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"pinned input is unavailable: {path}")


def paths(protocol: dict, private_root: Path) -> dict[str, Path]:
    result = {}
    for key in ("sealed_split", "private_table", "history_manifest",
                "stage_manifest"):
        relative = protocol["inputs"][f"{key}_path"]
        path = resolve(relative, private_root)
        expected = protocol["inputs"][f"{key}_sha256"]
        actual = sha256_file(path)
        if actual != expected:
            raise ProtocolError(f"{key} changed since the protocol froze")
        result[key] = path
    result["clone_root"] = Path(protocol["inputs"]["clone_root"])
    return result


def cohort(protocol, private_root):
    pinned = paths(protocol, private_root)
    rows, labels, audit = load_history_cohort(
        protocol, private_root, pinned["clone_root"],
        pinned["private_table"], pinned["sealed_split"],
        pinned["stage_manifest"])
    expected = protocol["cohort"]
    conflicts = sum(labels[row["instance_id"]] for row in rows)
    if len(rows) != expected["pairs"] or conflicts != expected["conflicts"]:
        raise ProtocolError(
            f"history cohort changed: {len(rows)} pairs, {conflicts} conflicts")
    return rows, labels, audit, pinned


def command_preflight(args) -> int:
    protocol = load_protocol(args.protocol)
    private_root = args.private_root
    pinned = paths(protocol, private_root)
    result = preflight(
        protocol, private_root, pinned["clone_root"],
        pinned["private_table"], pinned["sealed_split"],
        pinned["stage_manifest"])
    result["protocol_sha256"] = protocol["protocol_sha256"]
    result["script_sha256"] = sha256_file(Path(__file__))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n",
            encoding="utf-8")
    print(json.dumps({key: result[key] for key in (
        "cohort", "coverage", "tree_paths", "runtime", "blocked")},
        indent=2, sort_keys=True))
    return 0 if not result["blocked"] else 2


def _write_log(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(text + "\n")


def command_collect(args) -> int:
    protocol = load_protocol(args.protocol)
    private_root = args.private_root
    rows, labels, audit, pinned = cohort(protocol, private_root)
    preflight_result = preflight(
        protocol, private_root, pinned["clone_root"],
        pinned["private_table"], pinned["sealed_split"],
        pinned["stage_manifest"])
    if preflight_result["blocked"]:
        print(json.dumps({"blocked": True, "preflight": preflight_result},
                         indent=2, sort_keys=True))
        return 2
    deadline = min(args.deadline, protocol["collection_bounds"][
        "total_deadline_seconds"])
    _write_log(
        args.log,
        f"start_utc={__import__('datetime').datetime.now(
            __import__('datetime').timezone.utc).isoformat()} "
        f"pid={os.getpid()} deadline_seconds={deadline} "
        f"checkpoint={args.checkpoint}")
    result = collect(
        protocol, private_root, pinned["clone_root"],
        pinned["private_table"], pinned["sealed_split"],
        pinned["stage_manifest"], args.checkpoint, deadline)
    result["protocol_sha256"] = protocol["protocol_sha256"]
    result["script_sha256"] = sha256_file(Path(__file__))
    result["cohort"] = {"pairs": len(rows), "conflicts": result["conflicts"],
                        "repositories": len({row["repo"] for row in rows})}
    result.pop("conflicts", None)
    _write_log(args.log, "finish " + json.dumps(
        {key: result[key] for key in ("pairs", "ok_entries", "status_counts",
                                      "elapsed_seconds")}, sort_keys=True))
    print(json.dumps({key: result[key] for key in (
        "pairs", "ok_entries", "history_both", "history_one", "history_none",
        "status_counts", "elapsed_seconds", "checkpoint")},
        indent=2, sort_keys=True))
    return 0


def command_evaluate(args) -> int:
    protocol = load_protocol(args.protocol)
    private_root = args.private_root
    rows, labels, audit, pinned = cohort(protocol, private_root)
    entries = read_checkpoint(args.checkpoint)
    missing = [row["instance_id"] for row in rows
               if row["instance_id"] not in entries]
    if missing:
        raise SystemExit(
            f"checkpoint is incomplete: {len(missing)} rows missing")
    result = evaluate(protocol, rows, labels, entries, args.bootstrap)
    result.update({
        "protocol_version": protocol["protocol_version"],
        "protocol_sha256": protocol["protocol_sha256"],
        "generated_at": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc).isoformat(),
        "script_sha256": sha256_file(Path(__file__)),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "audit": {key: audit[key] for key in (
            "dev_ids", "test_ids", "history_rows", "history_repositories",
            "history_conflicts")},
        "final_model": final_coefficients(rows, labels, entries),
        "commands": {
            "preflight": "python scripts/experiment_prestart_history.py preflight",
            "collect": "python scripts/experiment_prestart_history.py collect",
            "evaluate": ("python scripts/experiment_prestart_history.py "
                         "evaluate --out data/natural-cohort-2026-11/"
                         "prestart-history-localized-experiment.json"),
        },
    })
    text = json.dumps(result)
    for row in rows:
        if row["instance_id"] in text or row["repo"] in text:
            raise SystemExit("aggregate leaked a row identifier")
        if row["task_a"] in text or row["task_b"] in text:
            raise SystemExit("aggregate leaked task text")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "cohort": result["cohort"],
        "strongest_baseline": result["strongest_baseline"],
        "primary_minus_strongest": {
            key: result["primary_minus_strongest"][key]
            for key in ("point", "low", "high")},
        "primary_minus_lexical_logistic": {
            key: result["primary_minus_lexical_logistic"][key]
            for key in ("point", "low", "high")},
        "coverage": result["coverage"],
        "output": str(args.out)}, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--private-root", type=Path, default=DEFAULT_PRIVATE)
    parser.add_argument("--work-root", type=Path, default=DEFAULT_WORK)
    sub = parser.add_subparsers(dest="command", required=True)

    pre = sub.add_parser("preflight", help="coverage and runtime checks")
    pre.add_argument("--out", type=Path, default=None)

    grab = sub.add_parser("collect", help="bounded resumable history collection")
    grab.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    grab.add_argument("--log", type=Path, default=DEFAULT_WORK / "run.log")
    grab.add_argument("--deadline", type=int, default=1800)

    ev = sub.add_parser("evaluate", help="fit and evaluate fixed candidates")
    ev.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    ev.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ev.add_argument("--bootstrap", type=int, default=2000)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "preflight":
            return command_preflight(args)
        if args.command == "collect":
            return command_collect(args)
        return command_evaluate(args)
    except (HistoryError, ProtocolError, FileNotFoundError) as exc:
        raise SystemExit(f"error: {exc}") from exc


if __name__ == "__main__":
    sys.exit(main())
