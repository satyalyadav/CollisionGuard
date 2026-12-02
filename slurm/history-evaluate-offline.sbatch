#!/bin/bash
#SBATCH -J cg-history-offline
#SBATCH -A class_cse57268549fall2026
#SBATCH -q class
#SBATCH -p public
#SBATCH -t 02:00:00
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH --no-requeue
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

# Offline evaluation for an uploaded full-history archive.
#
# After the collector uploads collisionguard-history-data.tar.gz:
#   mkdir -p logs && sbatch slurm/history-evaluate-offline.sbatch \
#       /path/to/collisionguard-history-data.tar.gz
#
# The archive must contain exactly two regular files at its root:
#   history-full.json  collector output with a non-empty records list
#   SHA256SUMS         one sha256 entry for history-full.json
#
# The job never calls gh, git, or the network. It checks the archive, extracts
# only those two files into a private scratch directory, verifies the checksum,
# runs the fixed evaluator with its default comparisons, writes the aggregate
# to data/natural-cohort-2026-11/history-experiment.json, and removes the
# extracted data. The online collection job is not modified.
#
# CG_OFFLINE_OUT can point the result at another path for a local fixture.
# CG_OFFLINE_REPLACE=1 allows replacing an existing result. Neither is needed
# for the normal uploaded-archive run.
#
# Syntax-checked with bash -n and a synthetic local archive; not submitted to
# ASU Sol.

set -euo pipefail
umask 077

SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$SUBMIT_DIR"

TABLE="data/private/research/natural-cohort-2026-11/table.json"
PRODUCT="data/natural-cohort-2026-11/file-predictor.json"
RESULT_OUT="${CG_OFFLINE_OUT:-data/natural-cohort-2026-11/history-experiment.json}"
SCRATCH="${SCRATCH:-/scratch/$USER}"
RUN_TIMEOUT="${CG_OFFLINE_TIMEOUT:-5400}"
MIN_FREE_GB="${CG_OFFLINE_MIN_FREE_GB:-2}"
WORK=""
PART=""
INSTALLED=0

fail() {
  echo "offline history evaluation failed: $*" >&2
  exit 1
}

cleanup() {
  local code=$?
  if [[ -n "$PART" && -e "$PART" ]]; then
    rm -f -- "$PART" || true
  fi
  if [[ -n "$WORK" && -d "$WORK" ]]; then
    rm -rf -- "$WORK" || true
  fi
  if (( code != 0 )); then
    if (( INSTALLED == 1 )); then
      echo "job failed after installing the result at $RESULT_OUT" >&2
    else
      echo "no result was installed; temporary data was removed" >&2
    fi
  fi
  exit "$code"
}
trap cleanup EXIT

[[ $# -eq 1 && -n "${1:-}" ]] \
  || fail "usage: sbatch slurm/history-evaluate-offline.sbatch /path/to/collisionguard-history-data.tar.gz"
[[ -f "$1" ]] || fail "archive not found: $1"
[[ -r "$1" ]] || fail "archive is not readable: $1"
ARCHIVE="$(realpath -- "$1")" \
  || fail "cannot resolve archive path: $1"
ARCHIVE_BYTES="$(stat -c '%s' "$ARCHIVE")"
(( ARCHIVE_BYTES > 0 )) || fail "archive is empty: $ARCHIVE"

[[ "$RUN_TIMEOUT" =~ ^[1-9][0-9]*$ ]] \
  || fail "CG_OFFLINE_TIMEOUT must be a positive integer number of seconds"
[[ "$MIN_FREE_GB" =~ ^[1-9][0-9]*$ ]] \
  || fail "CG_OFFLINE_MIN_FREE_GB must be a positive integer"
[[ -x .venv/bin/python ]] \
  || fail "missing .venv/bin/python; run this from the repository with its virtualenv"
[[ -f "$TABLE" ]] || fail "missing private cohort table: $TABLE"
[[ -f "$PRODUCT" ]] || fail "missing product cohort rows: $PRODUCT"
[[ -d "$(dirname "$RESULT_OUT")" ]] \
  || fail "result directory is missing: $(dirname "$RESULT_OUT")"
[[ -w "$(dirname "$RESULT_OUT")" ]] \
  || fail "result directory is not writable: $(dirname "$RESULT_OUT")"
if [[ -e "$RESULT_OUT" && "${CG_OFFLINE_REPLACE:-0}" != "1" ]]; then
  fail "result already exists: $RESULT_OUT; set CG_OFFLINE_REPLACE=1 to replace it"
fi

ARCHIVE_SHA="$(sha256sum "$ARCHIVE" | cut -d ' ' -f1)"
echo "owner=${USER} purpose=history-offline-evaluation"
echo "job_id=${SLURM_JOB_ID:-local} host=$(hostname) pid=$$"
echo "start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "deadline=$(date -u -d "@$(( $(date +%s) + RUN_TIMEOUT ))" +%Y-%m-%dT%H:%M:%SZ)"
echo "archive=$ARCHIVE bytes=$ARCHIVE_BYTES sha256=$ARCHIVE_SHA"
echo "table=$TABLE product=$PRODUCT"
echo "result=$RESULT_OUT timeout=${RUN_TIMEOUT}s"
echo "scratch=$SCRATCH min_free_gib=$MIN_FREE_GB"

mkdir -p "$SCRATCH/cg-history-offline" \
  || fail "cannot create scratch root: $SCRATCH/cg-history-offline"
chmod 700 "$SCRATCH/cg-history-offline" \
  || fail "cannot secure scratch root: $SCRATCH/cg-history-offline"
available_kb="$(df -Pk "$SCRATCH/cg-history-offline" | awk 'NR == 2 {print $4}')"
required_kb="$((MIN_FREE_GB * 1024 * 1024))"
if [[ -z "$available_kb" ]] || (( available_kb < required_kb )); then
  fail "scratch $SCRATCH has ${available_kb:-0} KiB free; need ${MIN_FREE_GB} GiB"
fi
WORK="$(mktemp -d "$SCRATCH/cg-history-offline/.work.XXXXXXXX")" \
  || fail "cannot create a private work directory under $SCRATCH/cg-history-offline"
chmod 700 "$WORK" || fail "cannot secure private work directory: $WORK"

.venv/bin/python - "$TABLE" "$PRODUCT" <<'PY'
import sys
from pathlib import Path

sys.path.insert(0, "scripts")
import evaluate_history_experiment as experiment

table = experiment.load_table(Path(sys.argv[1]))
product = experiment.load_product(Path(sys.argv[2]), table)
if len(product) != 652:
    raise SystemExit(
        f"product cohort has {len(product)} pairs; expected 652")
if len(table["pairs"]) < len(product):
    raise SystemExit(
        f"table has {len(table['pairs'])} pairs for {len(product)} product rows")
print(f"cohort_ok product_pairs={len(product)} table_pairs={len(table['pairs'])} "
      f"table_sha256={table['table_sha256']}")
PY

.venv/bin/python - "$ARCHIVE" "$WORK" <<'PY'
import hashlib
import json
import os
import re
import sys
import tarfile
from pathlib import Path, PurePosixPath

ALLOWED = {"history-full.json", "SHA256SUMS"}
MAX_MEMBERS = 4
MAX_JSON_BYTES = 256 * 1024 * 1024
MAX_SUMS_BYTES = 64 * 1024


def fail(message):
    raise SystemExit(f"archive check failed: {message}")


def normalized(name):
    if "\x00" in name or "\\" in name:
        fail(f"unsafe member name {name!r}")
    path = PurePosixPath(name)
    if path.is_absolute():
        fail(f"absolute member name {name!r}")
    parts = [part for part in path.parts if part not in ("", ".")]
    if ".." in parts:
        fail(f"parent-directory member name {name!r}")
    return "/".join(parts)


try:
    with tarfile.open(sys.argv[1], "r:gz") as archive:
        members = archive.getmembers()
        if len(members) > MAX_MEMBERS:
            fail(f"{len(members)} members; expected at most {MAX_MEMBERS}")
        found = {}
        for member in members:
            key = normalized(member.name)
            if key == "":
                if member.isdir():
                    continue
                fail(f"empty member name {member.name!r}")
            if key not in ALLOWED:
                fail(f"unexpected member {member.name!r}; "
                     f"expected history-full.json and SHA256SUMS at the archive root")
            if not member.isreg() or member.issparse():
                fail(f"member {member.name!r} is not a regular file")
            if member.size > MAX_JSON_BYTES:
                fail(f"member {member.name!r} is too large")
            if key in found:
                fail(f"duplicate member {member.name!r}")
            found[key] = member
        missing = ALLOWED - set(found)
        if missing:
            fail("missing " + ", ".join(sorted(missing)))

        with archive.extractfile(found["SHA256SUMS"]) as handle:
            raw_sums = handle.read(MAX_SUMS_BYTES + 1)
        if len(raw_sums) > MAX_SUMS_BYTES:
            fail("SHA256SUMS is too large")
        try:
            text = raw_sums.decode("utf-8")
        except UnicodeDecodeError as exc:
            fail(f"SHA256SUMS is not UTF-8: {exc}")
        entries = []
        for line in text.splitlines():
            if not line.strip():
                continue
            match = re.fullmatch(r"([0-9a-fA-F]{64}) [ *](.+)", line.rstrip())
            if match is None:
                fail(f"malformed SHA256SUMS line {line!r}")
            name = normalized(match.group(2).strip())
            if name != "history-full.json":
                fail(f"SHA256SUMS names {match.group(2)!r}; "
                     f"expected history-full.json")
            entries.append(match.group(1).lower())
        if len(entries) != 1:
            fail(f"SHA256SUMS has {len(entries)} entries; expected one")

        destination = Path(sys.argv[2]) / "history-full.json"
        digest = hashlib.sha256()
        total = 0
        with archive.extractfile(found["history-full.json"]) as source:
            with destination.open("xb") as output:
                while True:
                    chunk = source.read(1024 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_JSON_BYTES:
                        fail("history-full.json is too large")
                    digest.update(chunk)
                    output.write(chunk)
        os.chmod(destination, 0o600)
        actual = digest.hexdigest()
        if actual != entries[0]:
            fail("checksum mismatch for history-full.json: "
                 f"SHA256SUMS says {entries[0]}, file is {actual}")
except (tarfile.TarError, OSError) as exc:
    fail(str(exc))

sys.path.insert(0, "scripts")
from sol_history_pilot import COLLECTOR_SCHEMA, CUT_BASIS

try:
    payload = json.loads(destination.read_text(encoding="utf-8"))
except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
    fail(f"history-full.json is not valid JSON: {exc}")
if not isinstance(payload, dict):
    fail("history-full.json is not a JSON object")
if payload.get("collector_schema") != COLLECTOR_SCHEMA:
    fail(f"collector_schema is {payload.get('collector_schema')!r}; "
         f"expected {COLLECTOR_SCHEMA!r}")
if payload.get("cut_basis") != CUT_BASIS:
    fail(f"cut_basis is {payload.get('cut_basis')!r}; expected {CUT_BASIS!r}")
records = payload.get("records")
if not isinstance(records, list) or not records:
    fail("history-full.json has no non-empty records list")
if payload.get("pairs") is not None and payload["pairs"] != len(records):
    fail(f"history-full.json declares {payload['pairs']} pairs "
         f"for {len(records)} records")
print(f"archive_ok files=2 json_bytes={total} sha256={actual} records={len(records)}")
PY

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

set +e
timeout -k 30 "$RUN_TIMEOUT" \
  .venv/bin/python scripts/evaluate_history_experiment.py \
  --history "$WORK/history-full.json" \
  --out "$WORK/history-experiment.json"
status=$?
set -e
if (( status == 124 || status == 137 )); then
  fail "evaluator exceeded ${RUN_TIMEOUT}s"
fi
(( status == 0 )) || fail "evaluator exited with status $status"
[[ -s "$WORK/history-experiment.json" ]] \
  || fail "evaluator did not write a result"
chmod 600 "$WORK/history-experiment.json" \
  || fail "cannot set private result permissions"

.venv/bin/python - "$WORK/history-experiment.json" <<'PY'
import json
import sys
from pathlib import Path

summary = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if summary.get("protocol_version") != "history-experiment-1":
    raise SystemExit("result has an unexpected protocol version")
models = summary.get("models", {})
for key in ("v02_no_history", "v02_plus_history"):
    if key not in models:
        raise SystemExit(f"result is missing model {key}")
paired = summary.get("paired_ap_change", {})
point = paired.get("point")
if not isinstance(point, (int, float)):
    raise SystemExit("result has no paired AP change")
cohort = summary.get("cohort", {})
print("result_ok",
      f"pairs={cohort.get('pairs')}",
      f"repositories={cohort.get('repositories')}",
      f"ap_no_history={models['v02_no_history']['average_precision']:.3f}",
      f"ap_plus_history={models['v02_plus_history']['average_precision']:.3f}",
      f"paired_ap_change={point:+.3f}")
PY

RESULT_DIR="$(dirname "$RESULT_OUT")"
if [[ -e "$RESULT_OUT" && "${CG_OFFLINE_REPLACE:-0}" != "1" ]]; then
  fail "result already exists: $RESULT_OUT; set CG_OFFLINE_REPLACE=1 to replace it"
fi
PART="$(mktemp "$RESULT_DIR/.history-experiment.json.XXXXXXXX")" \
  || fail "cannot create a result staging file in $RESULT_DIR"
cp -- "$WORK/history-experiment.json" "$PART" \
  || fail "cannot stage the result in $RESULT_DIR"
chmod 644 "$PART" || fail "cannot set staging permissions: $PART"
mv_error=""
if [[ "${CG_OFFLINE_REPLACE:-0}" == "1" ]]; then
  if ! mv_error="$(mv -f -- "$PART" "$RESULT_OUT" 2>&1)"; then
    fail "cannot replace result: $RESULT_OUT (${mv_error:-mv failed})"
  fi
else
  if ! mv_error="$(mv -n -- "$PART" "$RESULT_OUT" 2>&1)"; then
    if [[ -e "$RESULT_OUT" ]]; then
      fail "result appeared while the evaluator ran: $RESULT_OUT; set CG_OFFLINE_REPLACE=1 to replace it"
    fi
    fail "cannot install result: $RESULT_OUT (${mv_error:-mv failed})"
  fi
  if [[ -e "$PART" ]]; then
    fail "result appeared while the evaluator ran: $RESULT_OUT; set CG_OFFLINE_REPLACE=1 to replace it"
  fi
fi
PART=""
INSTALLED=1
chmod 644 "$RESULT_OUT" || fail "cannot set result permissions: $RESULT_OUT"

echo "wrote=$RESULT_OUT bytes=$(stat -c '%s' "$RESULT_OUT")"
echo "finished=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
