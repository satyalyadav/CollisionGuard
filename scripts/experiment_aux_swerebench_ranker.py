#!/usr/bin/env python3
"""Frozen external SWE-rebench full-tree pairwise ranker runner.

No stage is read unless an exact manifest SHA-256 and --authorize-run are
supplied. The self-check uses a synthetic 64/32 fixture.
"""

import argparse
import json
import os
import sys
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from collisionguard.aux_swerebench_ranker import (  # noqa: E402
    StageError,
    load_protocol,
    run_stage,
    self_check,
    validate_stage,
)
from collisionguard.prestart_learned import ProtocolError, sha256_file  # noqa: E402

DEFAULT_PROTOCOL = ROOT / "data/natural-cohort-2026-11/aux-swerebench-ranker-protocol.json"
DEFAULT_STAGE = Path("/home/satyal/collisionguard-private/aux-swerebench-dev-20261202")
DEFAULT_OUT = ROOT / "data/natural-cohort-2026-11/aux-swerebench-ranker-check.json"


def command_self_check(_args) -> int:
    print(json.dumps(self_check(), indent=2, sort_keys=True))
    return 0


def command_validate(args) -> int:
    if not args.authorize_run:
        raise SystemExit("--authorize-run is required before reading the stage")
    result = validate_stage(args.stage, args.manifest, args.manifest_sha256,
                            authorized=True)
    print(json.dumps({
        "fit_tasks": len(result["fit"]),
        "check_tasks": len(result["check"]),
        "fit_repositories": result["fit_repositories"],
        "check_repositories": result["check_repositories"],
        "rows_sha256": result["rows_sha256"],
        "manifest_schema": result["manifest"]["schema"],
    }, indent=2, sort_keys=True))
    return 0


def command_run(args) -> int:
    if not args.authorize_run:
        raise SystemExit("--authorize-run is required before reading the stage")
    protocol = load_protocol(args.protocol)
    result = run_stage(args.stage, args.manifest, args.manifest_sha256,
                       authorized=True)
    result.update({
        "protocol_sha256": protocol["protocol_sha256"],
        "protocol_path": str(Path(args.protocol)),
        "script_sha256": sha256_file(Path(__file__)),
        "manifest_sha256": args.manifest_sha256,
        "generated_at": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc).isoformat(),
        "commands": {
            "self_check": "python scripts/experiment_aux_swerebench_ranker.py self-check",
            "validate": "python scripts/experiment_aux_swerebench_ranker.py validate --stage PATH --manifest PATH --manifest-sha256 SHA --authorize-run",
            "run": "python scripts/experiment_aux_swerebench_ranker.py run --stage PATH --manifest PATH --manifest-sha256 SHA --authorize-run --out PATH",
        },
    })
    text = json.dumps(result)
    for marker in ("fixture-task-", "fixture/repo-", "src/auth"):
        if marker in text:
            raise SystemExit("aggregate leaked a row-level marker")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "stage": result["stage"],
        "check": result["check"],
        "stage2_gate": result["stage2_gate"],
        "output": str(args.out),
    }, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("self-check", help="synthetic 64/32 fixture")
    for name in ("validate", "run"):
        child = sub.add_parser(name)
        child.add_argument("--stage", type=Path, default=DEFAULT_STAGE)
        child.add_argument("--manifest", type=Path, required=True)
        child.add_argument("--manifest-sha256", required=True)
        child.add_argument("--authorize-run", action="store_true")
        if name == "run":
            child.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "self-check":
            return command_self_check(args)
        if args.command == "validate":
            return command_validate(args)
        return command_run(args)
    except (StageError, ProtocolError, FileNotFoundError) as exc:
        raise SystemExit(f"error: {exc}") from exc


if __name__ == "__main__":
    sys.exit(main())
