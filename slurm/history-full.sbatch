#!/bin/bash
#SBATCH -J cg-history-full
#SBATCH -A class_cse57268549fall2026
#SBATCH -q class
#SBATCH -p public
#SBATCH -t 08:00:00
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

# Full anchored-history collection for the 652-pair natural cohort.
#
# Private work stays under a run-owned scratch directory. The shared tree gets
# only the aggregate collection summary and the aggregate experiment result.
# The collector checkpoint makes a requeued or resubmitted job resume instead
# of recloning and requerying completed pairs.
#
# Before submitting, verify:
#   - gh is installed and authenticated for github.com
#   - the login/compute node can reach GitHub (VPN or allowed egress)
#   - logs/ exists so Slurm can open logs/%x-%j.out
#   - SCRATCH exists and has at least MIN_FREE_GB free
#   - data/history-full-manifest.json still has 652 pairs and 598 repositories
#
# This script was syntax-checked, not submitted to ASU Sol. A real run still
# needs the cluster preflight below to pass.

set -euo pipefail
umask 077

SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$SUBMIT_DIR"
mkdir -p logs

MANIFEST="data/history-full-manifest.json"
PUBLIC_OUT="data/natural-cohort-2026-11/history-full.json"
EXPERIMENT_OUT="data/natural-cohort-2026-11/history-experiment.json"
SCRATCH="${SCRATCH:-/scratch/$USER}"
WORKERS="${CG_WORKERS:-8}"
CLONE_TIMEOUT="${CG_CLONE_TIMEOUT:-900}"
MIN_FREE_GB="${CG_MIN_FREE_GB:-60}"
CHECKPOINT=""

fail() {
  echo "preflight failed: $*" >&2
  exit 1
}

on_exit() {
  local code=$?
  if (( code != 0 )); then
    echo "history-full failed with code $code" >&2
    echo "checkpoint: ${CHECKPOINT:-not-created}" >&2
  fi
}
trap on_exit EXIT

echo "job_id=${SLURM_JOB_ID:-local}"
echo "host=$(hostname)"
echo "date=$(date -u +%Y-%m-%dT%H:%M:%SZ)"

[[ -f "$MANIFEST" ]] || fail "missing manifest: $MANIFEST"
MANIFEST_SHA="$(sha256sum "$MANIFEST" | cut -d ' ' -f1)"
PRIVATE_ROOT="$SCRATCH/cg-history-full/$(id -u)-${MANIFEST_SHA:0:16}"
CHECKPOINT="$PRIVATE_ROOT/history-full.jsonl"
PRIVATE_OUT="$PRIVATE_ROOT/history-full.json"
CLONES="$PRIVATE_ROOT/clones"

echo "manifest=$MANIFEST sha256=$MANIFEST_SHA"
echo "private_root=$PRIVATE_ROOT"
echo "public_out=$PUBLIC_OUT"
echo "experiment_out=$EXPERIMENT_OUT"
echo "workers=$WORKERS clone_timeout=${CLONE_TIMEOUT}s"

[[ -x .venv/bin/python ]] || fail "missing .venv/bin/python"
command -v gh >/dev/null 2>&1 || fail "gh CLI is not installed"
command -v git >/dev/null 2>&1 || fail "git is not installed"
gh auth status >/dev/null 2>&1 || fail "gh is not authenticated; run gh auth login"
gh api rate_limit >/dev/null 2>&1 || fail "GitHub API egress check failed; check VPN/network"

.venv/bin/python - "$MANIFEST" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
rows = json.loads(path.read_text(encoding="utf-8"))
if not isinstance(rows, list) or not rows:
    raise SystemExit(f"{path}: manifest is not a non-empty list")
required = ("instance_id", "repo", "pr_a", "pr_b", "label",
            "created_a", "created_b", "tree_files")
missing = [index for index, row in enumerate(rows)
           if any(row.get(field) is None for field in required)]
if missing:
    raise SystemExit(f"{path}: {len(missing)} rows lack required fields")
ids = [row["instance_id"] for row in rows]
if len(set(ids)) != len(ids):
    raise SystemExit(f"{path}: duplicate instance IDs")
repositories = {row["repo"] for row in rows}
if len(rows) != 652 or len(repositories) != 598:
    raise SystemExit(
        f"{path}: expected 652 pairs and 598 repositories, "
        f"found {len(rows)} and {len(repositories)}")
print(f"manifest_ok pairs={len(rows)} repositories={len(repositories)}")
PY

mkdir -p "$SCRATCH"
available_kb="$(df -Pk "$SCRATCH" | awk 'NR == 2 {print $4}')"
required_kb="$((MIN_FREE_GB * 1024 * 1024))"
if [[ -z "$available_kb" ]] || (( available_kb < required_kb )); then
  fail "scratch $SCRATCH has ${available_kb:-0} KiB free; need ${MIN_FREE_GB} GiB"
fi
echo "scratch_free_gib=$((available_kb / 1024 / 1024))"
echo "scratch_required_gib=$MIN_FREE_GB"

mkdir -p "$PRIVATE_ROOT" "$CLONES"
chmod 700 "$SCRATCH/cg-history-full" "$PRIVATE_ROOT"
if [[ -f "$CHECKPOINT" ]]; then
  chmod 600 "$CHECKPOINT"
  echo "resume_checkpoint_rows=$(wc -l < "$CHECKPOINT")"
else
  echo "resume_checkpoint_rows=0"
fi

if [[ "${CG_PREFLIGHT_ONLY:-0}" == "1" ]]; then
  echo "preflight_only=1; not starting collection"
  exit 0
fi

.venv/bin/python scripts/sol_history_pilot.py \
  --manifest "$MANIFEST" \
  --out "$PRIVATE_OUT" \
  --scratch "$CLONES" \
  --workers "$WORKERS" \
  --clone-timeout "$CLONE_TIMEOUT" \
  --public-out "$PUBLIC_OUT" \
  --full-manifest "$MANIFEST"

chmod 600 "$PRIVATE_OUT" "$CHECKPOINT"

.venv/bin/python scripts/evaluate_history_experiment.py \
  --history "$PRIVATE_OUT" \
  --out "$EXPERIMENT_OUT"

chmod 644 "$PUBLIC_OUT" "$EXPERIMENT_OUT"

.venv/bin/python - "$PUBLIC_OUT" <<'PY'
import json
import sys
from pathlib import Path

summary = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print("public_summary:",
      f"records={summary['scope']['records']}",
      f"repositories={summary['scope']['repositories']}",
      f"anchor_available={summary['coverage']['anchor_available']}",
      f"failed={summary['coverage']['failed']}")
PY

echo "done: private=$PRIVATE_ROOT public=$PUBLIC_OUT experiment=$EXPERIMENT_OUT"
