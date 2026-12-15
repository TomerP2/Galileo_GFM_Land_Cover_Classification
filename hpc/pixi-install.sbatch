#!/bin/bash -l
# Build (or check) this repository's locked Pixi environment on an Anunna compute node, not on the login node
# (an install writes tens of thousands of files). The environment lives in the clone on Lustre (.pixi/), the
# package cache in PIXI_CACHE_DIR on Lustre. When the environment is already up to date this takes seconds.
#
# Submitted from the clone by notebooks/model_training/3.02-tp-anunna-training-job.ipynb:
#
#   sbatch --comment=<project number> --output=<clone>/runs/slurm/%x_%j.out \
#          --export=ALL,PIXI_BIN=<pixi>,PIXI_CACHE_DIR=<cache> hpc/pixi-install.sbatch
#
# A first install downloads and unpacks a few GB (CUDA PyTorch); 1 hour leaves room for a slow Lustre.
#SBATCH --job-name=pixi-install
#SBATCH --partition=main
#SBATCH --qos=std
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00

set -euo pipefail
: "${PIXI_BIN:?PIXI_BIN (path to the pixi executable on Lustre) is not set}"
cd "$SLURM_SUBMIT_DIR"

# CPU node without an NVIDIA driver: declare CUDA 13 so Pixi installs the GPU build used on the gpu nodes.
export CONDA_OVERRIDE_CUDA=13.0
echo "job $SLURM_JOB_ID on $(hostname), commit $(git rev-parse --short HEAD), $("$PIXI_BIN" --version)"
"$PIXI_BIN" install --locked
"$PIXI_BIN" run --locked python -c "import torch, tomer_peled_mgi_thesis; print('torch', torch.__version__, 'CUDA build', torch.version.cuda)"
