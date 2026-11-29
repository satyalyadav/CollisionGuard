#!/bin/bash
#SBATCH -J cg-smoke
#SBATCH -A class_cse57268549fall2026
#SBATCH -q class
#SBATCH -p public
#SBATCH -t 00:15:00
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

echo "host: $(hostname)"
echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "python: $(python3 --version)"
python3 - <<'PY'
import json
from pathlib import Path
table = Path("data/private/research/natural-cohort-2026-11/table.json")
print("table exists:", table.exists())
if table.exists():
    data = json.loads(table.read_text())
    print("pairs:", len(data["pairs"]))
PY
