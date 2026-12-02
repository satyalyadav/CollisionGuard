#!/usr/bin/env python3
"""Run the frozen auxiliary-path shortlist reranker experiment."""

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

from collisionguard.aux_path_reranker import (  # noqa: E402
    ExperimentError,
    load_protocol,
    run,
    self_check,
)
from collisionguard.prestart_learned import ProtocolError, sha256_file  # noqa: E402

DEFAULT_PROTOCOL = ROOT / "data/natural-cohort-2026-11/aux-path-reranker-protocol.json"
DEFAULT_OUT = ROOT / "data/natural-cohort-2026-11/aux-path-reranker-experiment.json"
DEFAULT_PRIVATE = Path("/home/satyal/cse-572/Project/data/private")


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


def pinned(protocol: dict, private_root: Path) -> dict[str, Path]:
    result = {}
    for key in ("sealed_split", "private_table", "repo_data",
                "history_manifest", "stage_manifest"):
        relative = protocol["inputs"][f"{key}_path"]
        path = resolve(relative, private_root)
        if sha256_file(path) != protocol["inputs"][f"{key}_sha256"]:
            raise ProtocolError(f"{key} changed since the protocol froze")
        result[key] = path
    return result


def command_run(args) -> int:
    protocol = load_protocol(args.protocol)
    paths = pinned(protocol, args.private_root)
    result = run(
        protocol, args.private_root, paths["private_table"],
        paths["sealed_split"], paths["stage_manifest"])
    sealed = json.loads(Path(paths["sealed_split"]).read_text(
        encoding="utf-8"))
    result["guard"] = {
        "sealed_split_sha256": protocol["inputs"]["sealed_split_sha256"],
        "dev_ids": len(sealed["dev_ids"]),
        "test_ids": len(sealed["test_ids"]),
        "test_ids_materialized_with_changed_paths": 0,
        "sealed_scored": False,
        "label_join_after_dev_filter": True,
        "aggregate_only": True,
    }
    result.update({
        "protocol_path": str(Path(args.protocol)),
        "script_sha256": sha256_file(Path(__file__)),
        "generated_at": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc).isoformat(),
        "commands": {
            "run": "python scripts/experiment_aux_path_reranker.py run "
                   "--out data/natural-cohort-2026-11/"
                   "aux-path-reranker-experiment.json",
            "self_check": "python scripts/experiment_aux_path_reranker.py "
                          "self-check",
        },
        "inputs": {
            key: {"path": Path(value).name, "sha256": protocol["inputs"][
                f"{key}_sha256"]} for key, value in paths.items()
        },
    })
    text = json.dumps(result)
    for marker in ("nc-", "src/auth", "owner/repo"):
        if marker in text:
            raise SystemExit("aggregate contains a row-level marker")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "blocked": result.get("blocked", False),
        "cohort": result["cohort"],
        "preflight": {key: result["preflight"][key] for key in (
            "mean_shortlist_coverage", "oracle_top5_recall",
            "fixed_top5_recall", "training_tasks_with_positive_shortlist_fraction",
            "blocked")},
        "strongest_fixed_comparator": result.get(
            "strongest_fixed_comparator"),
        "blend_minus_strongest": result.get("blend_minus_strongest"),
        "localization": {key: result.get("localization", {}).get(key) for key in (
            "mean_fixed_recall", "mean_rerank_recall",
            "mean_fixed_precision", "mean_rerank_precision")},
        "output": str(args.out),
    }, indent=2, sort_keys=True))
    return 0 if not result.get("blocked") else 2


def command_self_check(_args) -> int:
    print(json.dumps(self_check(), indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--private-root", type=Path, default=DEFAULT_PRIVATE)
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run", help="preflight then fit if viable")
    run_parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    sub.add_parser("self-check", help="synthetic shortlist fixture")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "self-check":
            return command_self_check(args)
        return command_run(args)
    except (ExperimentError, ProtocolError, FileNotFoundError) as exc:
        raise SystemExit(f"error: {exc}") from exc


if __name__ == "__main__":
    sys.exit(main())
