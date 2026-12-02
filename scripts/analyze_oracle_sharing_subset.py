"""Post-hoc sharing-subset slice of the oracle diagnostic (not predeclared).

Descriptive only, run after the predeclared oracle readout and recorded in
docs/research/oracle-file-overlap-dev-results.md because it motivated the
item-3 stop decision: restricted to dev pairs whose two changed-path sets
share at least one path, how well do the oracle and predictor scores
separate conflicts? With 4 conflicts in the subset, no interval claim is
supported. Reads only private per-row data; writes nothing.

Usage:
    OMP_NUM_THREADS=1 PYTHONPATH=src:scripts .venv/bin/python \\
        scripts/analyze_oracle_sharing_subset.py --authorize-run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from collisionguard.prestart_learned import attach_dev_labels  # noqa: E402
from evaltools.metrics import average_precision, prevalence  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

PRIVATE_ROOT = Path("/home/satyal/cse-572/Project/data/private")
ROWS = PRIVATE_ROOT / "research/natural-cohort-2026-11/oracle-file-overlap-dev-rows.json"
TABLE = PRIVATE_ROOT / "research/natural-cohort-2026-11/table.json"
SEALED = Path("data/natural-cohort-2026-11/sealed-split.json")
COMPARATORS = (
    "score_oracle_file_jaccard",
    "score_oracle_churn_shared",
    "score_oracle_both_modify",
    "score_embed",
    "score_fixed",
    "score_learned",
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorize-run", action="store_true")
    args = parser.parse_args(argv)
    if not args.authorize_run:
        raise SystemExit("--authorize-run is required")

    rows = json.loads(ROWS.read_text(encoding="utf-8"))["rows"]
    labels = attach_dev_labels(
        [{"instance_id": r["instance_id"], "repo": r["repo"]} for r in rows],
        TABLE, SEALED)

    sharing = [r for r in rows if r["oracle_detail"]["shared_paths"] > 0]
    y = [labels[r["instance_id"]] for r in sharing]
    print(f"sharing subset: {len(sharing)} pairs, {sum(y)} conflicts, "
          f"prevalence {prevalence(y):.3f}")
    for key in COMPARATORS:
        values = [r[key] for r in sharing]
        print(f"  {key:28s} AP {average_precision(y, values):.3f}  "
              f"AUC {roc_auc_score(y, values):.3f}")
    conflicts = sorted(r["oracle_detail"]["shared_paths"]
                       for r in rows if labels[r["instance_id"]])
    clean = sorted(r["oracle_detail"]["shared_paths"] for r in rows
                   if not labels[r["instance_id"]]
                   and r["oracle_detail"]["shared_paths"] > 0)
    print("conflict shared-path counts:", conflicts)
    print("clean (sharing) counts:", clean)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
