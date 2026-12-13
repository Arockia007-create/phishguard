#!/usr/bin/env bash
# Rebuilds every table and figure of the manuscript from the pinned public sources.
# Usage: bash reproduce.sh [EXT_DIR]       (CPU only; several hours on two cores; resumable)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"; EXT="${1:-/tmp/ds}"; export EXT PYTHONPATH="$ROOT:$ROOT/experiments"
# the experiments used the brand list with one extra label (the authors' institution); the released service omits it
export PHISHGUARD_EXPERIMENT_BRANDS=1
cd "$ROOT"
pip install -r requirements-lock.txt
bash scripts/fetch_data.sh "$EXT"
cd results
# first-round analyses (Tables 4 upper part and 11; ROC baselines; stability; adversarial validation)
python ../experiments/paper_experiments.py
python ../experiments/extra_experiments2.py cnn
python ../experiments/extra_experiments3.py
python ../experiments/extra_experiments6_shift.py
cd "$ROOT"
# revision analyses
python experiments/rev_A.py; SKIP_TRANSFORMER=1 python experiments/rev_A2_transformer.py; python experiments/rev_A3_fusion_fix.py
python experiments/rev_B.py
python experiments/rev_D_predictions.py
python experiments/rev_E.py
python experiments/rev_F_rules.py
python experiments/rev_C_latency.py
# third-round analyses (CatBoost re-runs, size-matched group deletion, transformer to convergence)
python experiments/rev_G.py
python experiments/rev_H_transformer.py
python experiments/rev_G2_shortcut.py
# tables (LaTeX + numbers.json) and figures
python experiments/make_tables.py paper_tables
python experiments/make_figures.py paper_fig
echo "Tables in paper_tables/, figures in paper_fig/"
