#!/usr/bin/env python3
"""Verify and adapt the private acquisition stage for the frozen ranker.

The acquisition manifest uses a different schema from the ranker. This command
verifies every pinned digest, maps only complete assigned rows and writes a
private derived stage. It never fills a missing row.

Examples:
  python scripts/adapt_aux_swerebench_stage.py \
      --stage /home/satyal/collisionguard-private/aux-swerebench-dev-20261202 \
      --manifest /home/satyal/collisionguard-private/aux-swerebench-dev-20261202/manifest.json \
      --manifest-sha256 SHA --authorize-adapt verify

  python scripts/adapt_aux_swerebench_stage.py \
      --stage /home/satyal/collisionguard-private/aux-swerebench-dev-20261202 \
      --manifest /home/satyal/collisionguard-private/aux-swerebench-dev-20261202/manifest.json \
      --manifest-sha256 SHA --authorize-adapt write --out-dir derived-20261202
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from collisionguard.aux_swerebench_adapter import (  # noqa: E402
    AdapterError,
    adapt,
    read_acquisition,
    write_derived,
)

DEFAULT_STAGE = Path("/home/satyal/collisionguard-private/aux-swerebench-dev-20261202")
DEFAULT_MANIFEST = DEFAULT_STAGE / "manifest.json"
DEFAULT_OUT = "derived-20261202"


def summarize(acquisition: dict, adapted: dict) -> dict:
    return {
        "assigned_fit": adapted["assigned_fit"],
        "assigned_check": adapted["assigned_check"],
        "usable_fit": len(adapted["fit"]),
        "usable_check": len(adapted["check"]),
        "fit_attrition": adapted["fit_attrition"],
        "check_attrition": adapted["check_attrition"],
        "assigned_repositories": adapted["assigned_repositories"],
        "usable_repositories": adapted["usable_repositories"],
        "fit_in_tree_positive_tasks": adapted["fit_in_tree_positive_tasks"],
        "check_in_tree_positive_tasks": adapted["check_in_tree_positive_tasks"],
        "attrition_counts": adapted["attrition_counts"],
        "acquisition_manifest_sha256": acquisition["manifest_sha256"],
        "acquisition_staged_sha256": acquisition["staged_sha256"],
        "selection_sha256": acquisition["selection_sha256"],
        "protocol_sha256": acquisition["protocol_sha256"],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, default=DEFAULT_STAGE)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--authorize-adapt", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("verify", "write"):
        child = sub.add_parser(name)
        if name == "write":
            child.add_argument("--out-dir", default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    if not args.authorize_adapt:
        raise SystemExit("--authorize-adapt is required before reading task text")
    try:
        acquisition = read_acquisition(
            args.stage, args.manifest, args.manifest_sha256)
        adapted = adapt(acquisition)
        result = summarize(acquisition, adapted)
        if args.command == "write":
            written = write_derived(args.stage, args.out_dir, acquisition, adapted)
            result.update({
                "derived_rows_path": written["rows_path"],
                "derived_manifest_path": written["manifest_path"],
                "derived_manifest_sha256": written["manifest_sha256"],
                "derived_rows_sha256":
                    written["derived_manifest"]["rows_sha256"],
                "derived_fit_count":
                    written["derived_manifest"]["fit_count"],
                "derived_check_count":
                    written["derived_manifest"]["check_count"],
            })
        print(json.dumps(result, indent=2, sort_keys=True))
    except (AdapterError, OSError) as exc:
        raise SystemExit(f"error: {exc}") from exc
    return 0


if __name__ == "__main__":
    sys.exit(main())
