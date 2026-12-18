#!/bin/bash
# Smoke test before a tuning study, run inside the Pixi environment on one GPU by
# notebooks/model_training/3.04-tp-anunna-hpt-test.ipynb (job "galileo-smoke"):
#
#   sbatch ... --job-name=galileo-smoke hpc/pixi-task-gpu.sbatch bash hpc/hpt-smoke.sh <smoke study name>
#
# 1. tests/integration/test_training_gpu.py: one short epoch of every decoder x patch size x fine-tuning mode, and the
#    largest configurations with the real batch size (prints a SMOKE line per configuration);
# 2. a two-trial study on 32 training / 16 validation sites (journal runs/tuning/<smoke study>.journal), so the
#    workers' code path (tune-galileo, journal, trial attributes) has run once;
# 3. notebook 3.05 executed on that study, as a copy in runs/smoke/ (the results job later executes it in place).
# Any failure ends the job with an error, which cancels the workers that depend on it.
set -euo pipefail
study=${1:?usage: hpt-smoke.sh <smoke study name>}

GPU_SMOKE=1 python -m pytest tests/integration/test_training_gpu.py -s -rA -p no:cacheprovider
python -m tomer_peled_mgi_thesis.training tune --study "$study" --train-sites dev --max-train-sites 32 \
    --max-val-sites 16 --set epochs=2 --max-train-hours 0.25 --n-trials 2 --wandb-mode disabled
HPT_STUDY="$study" jupyter nbconvert --to notebook --execute --output-dir runs/smoke \
    --ExecutePreprocessor.timeout=3000 notebooks/model_training/3.05-tp-hpt-test-results.ipynb
echo "smoke test passed $(date -u +%FT%TZ)"
