#!/usr/bin/env python3
"""Attrition-tolerant runner for the frozen external full-tree ranker.

The frozen runner requires exactly 64 fit and 32 check rows. The acquisition
stopped with 62 usable fit rows and 31 usable check rows after three pinned
base-identity failures. Amendment A1 was recorded before any check outcome:
fit on every usable assigned fit row, evaluate on every usable assigned check
row, keep the 64/32 assigned denominators and never replace a row.

All features, the pairwise fit, the full-tree scoring and the check metrics come
from the frozen module. This runner changes only the accepted row counts.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from collisionguard.aux_swerebench_adapter import (  # noqa: E402
    AdapterError,
    read_derived,
)
from collisionguard.aux_swerebench_ranker import (  # noqa: E402
    PROTOCOL_VERSION,
    StageError,
    _peak_rss,
    evaluate_check,
    fit_pairwise,
    load_protocol,
    task_candidates,
)
from collisionguard.prestart_learned import ProtocolError, sha256_file  # noqa: E402

DEFAULT_PROTOCOL = ROOT / "data/natural-cohort-2026-11/aux-swerebench-ranker-protocol.json"
DEFAULT_OUT = ROOT / "data/natural-cohort-2026-11/aux-swerebench-ranker-attrition-check.json"
AMENDMENT = "docs/research/aux-swerebench-ranker-amendment.md"


def run_stage(derived_stage, manifest_path, manifest_sha256,
              authorized: bool) -> dict:
    if not authorized:
        raise StageError("--authorize-run is required before reading the stage")
    validated = read_derived(derived_stage, manifest_path, manifest_sha256)
    fit = validated["fit"]
    check = validated["check"]
    manifest = validated["manifest"]
    started = time.perf_counter()
    fit_candidates = {}
    check_candidates = {}
    for row in fit:
        fit_candidates[row["task_id"]] = task_candidates(row)
    for row in check:
        check_candidates[row["task_id"]] = task_candidates(row)
    fit_started = time.perf_counter()
    model = fit_pairwise(fit, fit_candidates)
    fit_seconds = time.perf_counter() - fit_started
    check_result = evaluate_check(check, check_candidates, model)
    check_candidate_seconds = sum(
        check_candidates[row["task_id"]]["seconds"] for row in check)
    gate = (
        check_result["paired"]["conditional_in_tree_recall_delta"]["point"] > 0
        and check_result["paired"]["conditional_in_tree_recall_delta"]["low"] > 0
        and check_result["tasks_with_in_tree_reference"] >= 16
        and check_result["paired"]["all_reference_recall_delta"]["point"] >= 0)
    check_tasks = len(check)
    return {
        "protocol_version": PROTOCOL_VERSION,
        "amendment": {
            "id": "A1-attrition",
            "path": AMENDMENT,
            "rule": (
                "fit on every usable assigned fit row; evaluate on every usable "
                "assigned check row; keep 64/32 assigned denominators; no "
                "replacement, retry, imputation or tuning on check"),
            "frozen_64_32_guard_replaced": True,
        },
        "stage": {
            "fit_tasks": len(fit),
            "check_tasks": check_tasks,
            "assigned_fit_tasks": manifest["assigned_fit_count"],
            "assigned_check_tasks": manifest["assigned_check_count"],
            "fit_attrition": manifest["fit_attrition"],
            "check_attrition": manifest["check_attrition"],
            "fit_repositories": validated["fit_repositories"],
            "check_repositories": validated["check_repositories"],
            "assigned_repositories": manifest["assigned_repositories"],
            "usable_repositories": manifest["usable_repositories"],
            "fit_in_tree_positive_tasks": manifest["fit_in_tree_positive_tasks"],
            "check_in_tree_positive_tasks":
                manifest["check_in_tree_positive_tasks"],
            "rows_sha256": validated["rows_sha256"],
            "derived_manifest_sha256": validated["manifest_sha256"],
            "acquisition_manifest_sha256":
                manifest["acquisition_manifest_sha256"],
            "acquisition_staged_sha256":
                manifest["acquisition_staged_sha256"],
            "selection_sha256": manifest["selection_sha256"],
            "protocol_sha256": manifest["protocol_sha256"],
        },
        "model": model,
        "check": check_result,
        "denominators": {
            "assigned_check_tasks": manifest["assigned_check_count"],
            "usable_check_tasks": check_tasks,
            "check_tasks_with_reference": check_result["tasks"],
            "check_tasks_with_in_tree_reference":
                check_result["tasks_with_in_tree_reference"],
            "check_tasks_without_reference": check_tasks - check_result["tasks"],
            "check_tasks_without_in_tree_reference":
                check_result["tasks"] - check_result["tasks_with_in_tree_reference"],
            "attrition_counts": manifest.get("attrition_counts", {}),
        },
        "stage2_gate": {
            "passed": gate,
            "rule": (
                "conditional recall delta interval above zero on at least 16 "
                "tasks and nonnegative all-reference point estimate"),
            "checked_from_external_check_only": True,
        },
        "stage2_status": "not_run_until_gate_and_separate_authorization",
        "efficiency": {
            "elapsed_seconds": time.perf_counter() - started,
            "fit_seconds": fit_seconds,
            "check_candidate_seconds_total": check_candidate_seconds,
            "processes": 1,
            "blas_threads": 1,
            "peak_rss_kb": _peak_rss(),
            "api_spend_usd": 0.0,
        },
        "privacy": {
            "aggregate_only": True,
            "row_level_outputs": False,
            "binary_model": False,
        },
        "limits": [
            "External development fit/check only; no sealed inputs.",
            "62 of 64 assigned fit rows and 31 of 32 assigned check rows are usable.",
            "The three unusable rows are retained as attrition and were never replaced.",
            "Full tree path inventory is used; no file content or changed path is a feature.",
            "Check labels are used only for evaluation, not for fitting or threshold selection.",
            "Stage 2 is not run and is allowed only if the frozen external gate passes.",
        ],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("validate", "run"):
        child = sub.add_parser(name)
        child.add_argument("--stage", type=Path, required=True)
        child.add_argument("--manifest", type=Path, required=True)
        child.add_argument("--manifest-sha256", required=True)
        child.add_argument("--authorize-run", action="store_true")
        if name == "run":
            child.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    if not args.authorize_run:
        raise SystemExit("--authorize-run is required before reading the stage")
    try:
        if args.command == "validate":
            validated = read_derived(
                args.stage, args.manifest, args.manifest_sha256)
            print(json.dumps({
                "fit_tasks": len(validated["fit"]),
                "check_tasks": len(validated["check"]),
                "fit_repositories": validated["fit_repositories"],
                "check_repositories": validated["check_repositories"],
                "rows_sha256": validated["rows_sha256"],
                "derived_manifest_sha256": validated["manifest_sha256"],
                "assigned_fit_tasks":
                    validated["manifest"]["assigned_fit_count"],
                "assigned_check_tasks":
                    validated["manifest"]["assigned_check_count"],
                "fit_attrition": validated["manifest"]["fit_attrition"],
                "check_attrition": validated["manifest"]["check_attrition"],
            }, indent=2, sort_keys=True))
            return 0
        protocol = load_protocol(args.protocol)
        result = run_stage(args.stage, args.manifest, args.manifest_sha256,
                           authorized=True)
        result.update({
            "protocol_sha256": protocol["protocol_sha256"],
            "protocol_path": str(Path(args.protocol)),
            "script_sha256": sha256_file(Path(__file__)),
            "amendment_sha256": sha256_file(ROOT / AMENDMENT),
            "manifest_sha256": args.manifest_sha256,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "commands": {
                "adapt": (
                    "python scripts/adapt_aux_swerebench_stage.py "
                    "--manifest-sha256 SHA --authorize-adapt write "
                    "--out-dir derived-20261202"),
                "validate": (
                    "python scripts/experiment_aux_swerebench_ranker_attrition.py "
                    "validate --stage STAGE --manifest PATH "
                    "--manifest-sha256 SHA --authorize-run"),
                "run": (
                    "python scripts/experiment_aux_swerebench_ranker_attrition.py "
                    "run --stage STAGE --manifest PATH "
                    "--manifest-sha256 SHA --authorize-run --out PATH"),
            },
        })
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n",
            encoding="utf-8")
        print(json.dumps({
            "stage": result["stage"],
            "denominators": result["denominators"],
            "check": result["check"],
            "stage2_gate": result["stage2_gate"],
            "output": str(args.out),
        }, indent=2, sort_keys=True))
    except (StageError, AdapterError, ProtocolError, FileNotFoundError) as exc:
        raise SystemExit(f"error: {exc}") from exc
    return 0


if __name__ == "__main__":
    sys.exit(main())
