#!/bin/bash
#SBATCH -J cg-source-snapshot
#SBATCH -A class_cse57268549fall2026
#SBATCH -q class
#SBATCH -p public
#SBATCH -t 04:00:00
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH --array=0-31%8
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -o slurm/logs/%x-%A_%a.out
#SBATCH -e slurm/logs/%x-%A_%a.err

# Offline source-retrieval shard for the natural cohort.
#
# One array task reads the staged manifest and local tar or directory
# snapshots. It never calls gh, git, or the network. Shard output stays under
# a private run-scoped scratch directory; the aggregate evaluator writes the
# public summary only after the full array finishes.
#
# Submit from the repository root after staging:
#   CG_SOURCE_MANIFEST=/scratch/private/source-stage/manifest.json \
#   CG_SOURCE_OUTPUT=/scratch/private/source-retrieval-issue \
#   sbatch slurm/source-snapshot-array.sbatch
#
# The default array is 32 tasks with at most 8 running. Lower concurrency with
#   sbatch --array=0-31%4 slurm/source-snapshot-array.sbatch
# Keep the array range and CG_SHARD_COUNT in step; this script rejects a
# mismatch. For the PR-title retrospective variant, set CG_TEXT_VARIANT and a
# separate CG_SOURCE_OUTPUT directory. Set CG_PREFLIGHT_ONLY=1 to stop after
# the manifest, array, and free-space checks.
#
# Syntax-checked locally, not submitted to ASU Sol.

set -euo pipefail
umask 077

SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$SUBMIT_DIR"
mkdir -p slurm/logs

MANIFEST="${CG_SOURCE_MANIFEST:-}"
TABLE="${CG_TABLE:-data/private/research/natural-cohort-2026-11/table.json}"
TEXT_VARIANT="${CG_TEXT_VARIANT:-issue}"
SHARD_COUNT="${CG_SHARD_COUNT:-32}"
SHARD_TIMEOUT="${CG_SHARD_TIMEOUT:-12600}"
MIN_FREE_GB="${CG_MIN_FREE_GB:-10}"
SCRATCH="${SCRATCH:-/scratch/$USER}"

fail() {
  echo "preflight failed: $*" >&2
  exit 1
}

INDEX="${SLURM_ARRAY_TASK_ID:-}"
[[ -n "$INDEX" ]] || fail "SLURM_ARRAY_TASK_ID is unset; submit this script as an array"
[[ -n "$MANIFEST" ]] || fail "set CG_SOURCE_MANIFEST to the staged manifest.json"
[[ -f "$MANIFEST" ]] || fail "missing manifest: $MANIFEST"
[[ -f "$TABLE" ]] || fail "missing table: $TABLE"
[[ -x .venv/bin/python ]] || fail "missing .venv/bin/python"
[[ "$TEXT_VARIANT" == "issue" || "$TEXT_VARIANT" == "pr_title" ]] \
  || fail "CG_TEXT_VARIANT must be issue or pr_title"
[[ "$SHARD_COUNT" =~ ^[1-9][0-9]*$ ]] \
  || fail "CG_SHARD_COUNT must be a positive integer"
(( SHARD_COUNT <= 100 )) || fail "CG_SHARD_COUNT must be at most 100"
[[ "$SHARD_TIMEOUT" =~ ^[1-9][0-9]*$ ]] \
  || fail "CG_SHARD_TIMEOUT must be a positive integer number of seconds"
[[ "$MIN_FREE_GB" =~ ^[1-9][0-9]*$ ]] \
  || fail "CG_MIN_FREE_GB must be a positive integer"

TASK_MIN="${SLURM_ARRAY_TASK_MIN:-0}"
TASK_MAX="${SLURM_ARRAY_TASK_MAX:-$((SHARD_COUNT - 1))}"
TASK_COUNT="${SLURM_ARRAY_TASK_COUNT:-$SHARD_COUNT}"
if (( TASK_MIN != 0 || TASK_MAX != SHARD_COUNT - 1 \
      || TASK_COUNT != SHARD_COUNT )); then
  fail "array must be 0-$((SHARD_COUNT - 1)) with $SHARD_COUNT tasks; got $TASK_MIN-$TASK_MAX ($TASK_COUNT tasks)"
fi
(( INDEX >= 0 && INDEX < SHARD_COUNT )) \
  || fail "array index $INDEX is outside 0-$((SHARD_COUNT - 1))"

MANIFEST_SHA="$(sha256sum "$MANIFEST" | cut -d ' ' -f1)"
OUTPUT_DIR="${CG_SOURCE_OUTPUT:-$SCRATCH/cg-source-snapshot/$(id -u)-${MANIFEST_SHA:0:16}/$TEXT_VARIANT}"
SHARD_FILE="$OUTPUT_DIR/$(printf 'shard-%02d-of-%02d.json' "$INDEX" "$SHARD_COUNT")"

on_exit() {
  local code=$?
  if (( code != 0 )); then
    echo "source-snapshot shard $INDEX failed with code $code" >&2
    echo "checkpoint: ${SHARD_FILE:-not-created}" >&2
  fi
}
trap on_exit EXIT

START_EPOCH="$(date +%s)"
DEADLINE_EPOCH=$((START_EPOCH + SHARD_TIMEOUT))
echo "owner=${USER} purpose=source-snapshot-retrieval"
echo "job_id=${SLURM_JOB_ID:-local} array_task=$INDEX host=$(hostname) pid=$$"
echo "start=$(date -u +%Y-%m-%dT%H:%M:%SZ) deadline=$(date -u -d "@$DEADLINE_EPOCH" +%Y-%m-%dT%H:%M:%SZ)"
echo "manifest=$MANIFEST sha256=$MANIFEST_SHA"
echo "text_variant=$TEXT_VARIANT shard=$INDEX/$SHARD_COUNT shard_timeout=${SHARD_TIMEOUT}s"
echo "checkpoint=$SHARD_FILE"
if [[ -f "$SHARD_FILE" ]]; then
  echo "resume_existing=1"
else
  echo "resume_existing=0"
fi

.venv/bin/python - "$MANIFEST" "$TABLE" <<'PY'
import json
import sys
from pathlib import Path

sys.path.insert(0, "scripts")
import source_snapshot_experiment as experiment

manifest_path, table_path = Path(sys.argv[1]), Path(sys.argv[2])
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
table = json.loads(table_path.read_text(encoding="utf-8"))
experiment.verify_table(table)
experiment.validate_manifest(manifest, table)
pairs = manifest["pairs"]
if not 1 <= len(pairs) <= 652:
    raise SystemExit(f"manifest has {len(pairs)} pairs; expected 1..652")
statuses = {}
for row in pairs:
    status = row.get("stage_status", "ready")
    statuses[status] = statuses.get(status, 0) + 1
print("manifest_ok pairs=%d repositories=%d statuses=%s" % (
    len(pairs), len({row["repo"] for row in pairs}), statuses))
PY

mkdir -p "$OUTPUT_DIR"
chmod 700 "$OUTPUT_DIR"
available_kb="$(df -Pk "$OUTPUT_DIR" | awk 'NR == 2 {print $4}')"
required_kb="$((MIN_FREE_GB * 1024 * 1024))"
if [[ -z "$available_kb" ]] || (( available_kb < required_kb )); then
  fail "output filesystem has ${available_kb:-0} KiB free; need $MIN_FREE_GB GiB"
fi
echo "output_free_gib=$((available_kb / 1024 / 1024)) output_required_gib=$MIN_FREE_GB"

if [[ "${CG_PREFLIGHT_ONLY:-0}" == "1" ]]; then
  echo "preflight_only=1; not starting retrieval"
  exit 0
fi

set +e
timeout -k 30 "$SHARD_TIMEOUT" \
  .venv/bin/python scripts/source_snapshot_experiment.py \
  --manifest "$MANIFEST" \
  --table "$TABLE" \
  --output-dir "$OUTPUT_DIR" \
  --shard-index "$INDEX" \
  --shard-count "$SHARD_COUNT" \
  --text-variant "$TEXT_VARIANT"
status=$?
set -e

if (( status == 124 || status == 137 )); then
  echo "shard timed out after ${SHARD_TIMEOUT}s" >&2
  exit "$status"
fi
(( status == 0 )) || exit "$status"
[[ -f "$SHARD_FILE" ]] || fail "shard finished without writing $SHARD_FILE"
chmod 600 "$SHARD_FILE"
echo "wrote=$SHARD_FILE bytes=$(stat -c '%s' "$SHARD_FILE")"
echo "finished=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
