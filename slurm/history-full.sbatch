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

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

export SCRATCH="${SCRATCH:-/scratch/$USER}"
.venv/bin/python scripts/sol_history_pilot.py \
  --manifest data/history-full-manifest.json \
  --out data/history-full.json \
  --scratch "$SCRATCH/cg-history-full" \
  --workers 8

tar czf history-full-results.tar.gz \
  data/history-full.json data/history-full.jsonl data/history-full-manifest.json

echo "done: $(pwd)/history-full-results.tar.gz"
