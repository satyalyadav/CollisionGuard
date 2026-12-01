"""Freeze the sealed test split for the natural cohort.

    python3 scripts/freeze_sealed_split.py

Reads the public pair list (no task text needed), assigns each repository to the
development or sealed test side with a fixed hash rule, and writes the manifest
to data/natural-cohort-2026-11/sealed-split.json, plus the frozen list of sealed test
repositories to sealed-test-repositories.txt. Commit both before any model is
tuned. Rerunning gives the same assignment; the script refuses to overwrite an
existing manifest, and refuses outright once the sealed test set has been scored.
"""

import argparse
import csv
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaltools import sealed

PAIRS = ROOT / "data/natural-cohort-2026-11/hf/pairs.csv"
OUT = ROOT / "data/natural-cohort-2026-11/sealed-split.json"
LEDGER = ROOT / "data/natural-cohort-2026-11/sealed-test-ledger.json"
REPOS_OUT = ROOT / "data/natural-cohort-2026-11/sealed-test-repositories.txt"


def read_pairs(path):
    with open(path, newline="", encoding="utf-8") as handle:
        rows = [{"instance_id": r["pair_id"], "repo": r["repo"],
                 "label": 1 if r["label"] == "conflict" else 0}
                for r in csv.DictReader(handle)]
    if not rows:
        raise ValueError(f"{path} has no pairs")
    return rows


def sha256_file(path):
    """Hash the file with line endings normalized, so a Windows (CRLF) checkout matches."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def summary_lines(manifest):
    counts = manifest["counts"]
    lines = [f"rule: repositories with hash below {manifest['test_fraction']} go to the sealed test set"]
    for name in ("dev", "test"):
        c = counts[name]
        lines.append(f"{name:<4} {c['pairs']:>4} pairs  {c['conflicts']:>3} conflicts  "
                     f"{c['repositories']:>4} repositories  "
                     f"prevalence {c['conflicts'] / c['pairs']:.3f}")
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, default=PAIRS)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--ledger", type=Path, default=LEDGER)
    parser.add_argument("--repos-out", type=Path, default=REPOS_OUT,
                        help="plain list of the frozen sealed test repositories, one per line")
    parser.add_argument("--test-fraction", type=float, default=sealed.DEFAULT_FRACTION)
    parser.add_argument("--force", action="store_true",
                        help="overwrite an existing manifest (only before the test set is scored)")
    args = parser.parse_args(argv)

    try:
        with sealed.ledger_lock(args.ledger):
            if sealed.read_ledger(args.ledger):
                raise SystemExit(
                    "a sealed test run has started or completed; the split can no longer change")
            if args.out.exists() and not args.force:
                raise SystemExit(f"{args.out} already exists; the freeze is meant to happen once "
                                 "(use --force only before any test run starts)")

            rows = read_pairs(args.pairs)
            try:
                source = str(args.pairs.relative_to(ROOT))
            except ValueError:
                source = str(args.pairs)
            manifest = sealed.freeze(rows, fraction=args.test_fraction, source=source,
                                     source_sha256=sha256_file(args.pairs))
            sealed.verify_against_rows(manifest, rows)
            sealed.write_json_atomic(args.out, manifest)
            sealed.write_text_atomic(
                args.repos_out, "\n".join(manifest["test_repositories"]) + "\n")
    except sealed.SealedSplitError as exc:
        raise SystemExit(str(exc)) from exc
    print("\n".join(summary_lines(manifest)))
    print(f"{len(manifest['test_repositories'])} sealed test repositories listed in {args.repos_out.name}")
    print(f"manifest sha256 {manifest['manifest_sha256']}")
    try:
        print(f"wrote {args.out.relative_to(ROOT)}")
    except ValueError:
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
