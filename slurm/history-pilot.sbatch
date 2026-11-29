#!/bin/bash
#SBATCH -J cg-history
#SBATCH -A class_cse57268549fall2026
#SBATCH -q class
#SBATCH -p public
#SBATCH -t 04:00:00
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

export SCRATCH="${SCRATCH:-/scratch/$USER}"
.venv/bin/python scripts/sol_history_pilot.py \
  --manifest data/history-pilot-manifest.json \
  --out data/history-pilot.json \
  --scratch "$SCRATCH/cg-history" \
  --workers 4

tar czf history-pilot-results.tar.gz \
  data/history-pilot.json data/history-pilot-manifest.json

echo "done: $(pwd)/history-pilot-results.tar.gz"
