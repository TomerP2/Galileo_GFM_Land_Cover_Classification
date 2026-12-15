#!/bin/bash -l
# Run one Pixi task of this repository on one GPU of Anunna's gpu partition (WUR HPC).
#
# Submitted from the repository clone on Lustre by notebooks/model_training/3.02-tp-anunna-training-job.ipynb,
# which adds the project number, the log file and where Pixi lives:
#
#   sbatch --comment=<project number> --output=<clone>/runs/slurm/%x_%j.out \
#          --export=ALL,PIXI_BIN=<pixi>,PIXI_CACHE_DIR=<cache> hpc/pixi-task-gpu.sbatch check-galileo-training
#
# Resources: one GPU with bf16 (A100, L40S or A6000; the V100s have no bf16), 4 cores for the data loader and
# 16G memory (the ~4,150 preloaded sites of 3.01 take about 2 GB). The time limit is about 1.5x the 2 h that
# 3.01 needs on the 8 GB laptop GPU; a datacentre GPU is faster. 3.01 checkpoints every epoch, so a run that hits
# the limit resumes when resubmitted. Right-size these after the first run (notebook 3.02, section 6).
#SBATCH --job-name=galileo-train
#SBATCH --partition=gpu
#SBATCH --qos=std
#SBATCH --gres=gpu:1
#SBATCH --constraint=A100|L40S|A6000
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00

set -euo pipefail
task=${1:?usage: sbatch [options] hpc/pixi-task-gpu.sbatch <pixi task>}
: "${PIXI_BIN:?PIXI_BIN (path to the pixi executable on Lustre) is not set}"
cd "$SLURM_SUBMIT_DIR"

# Threads match the request; caches and temporary files go to node-local /tmp, removed when the job ends.
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
work=${TMPDIR:-/tmp}/${USER}_galileo_${SLURM_JOB_ID}
mkdir -p "$work"
export XDG_CACHE_HOME=$work/cache MPLCONFIGDIR=$work/matplotlib JUPYTER_RUNTIME_DIR=$work/jupyter
export WANDB_CACHE_DIR=$work/wandb-cache WANDB_DATA_DIR=$work/wandb-data

# GPU use every 5 minutes next to the job log, to check that the GPU is kept busy.
gpu_log=runs/slurm/${SLURM_JOB_NAME}_${SLURM_JOB_ID}_gpu.csv
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total --format=csv -l 300 > "$gpu_log" &
gpu_pid=$!
trap 'kill $gpu_pid 2>/dev/null || true; rm -rf "$work"' EXIT

echo "job $SLURM_JOB_ID on $(hostname), task '$task', commit $(git rev-parse --short HEAD), $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
"$PIXI_BIN" run --locked python -c "import torch; x = torch.ones(2, device='cuda'); \
print('torch', torch.__version__, 'CUDA', torch.version.cuda, torch.cuda.get_device_name(0), 'bf16', torch.cuda.is_bf16_supported(), (x + x).sum().item())"

"$PIXI_BIN" run --locked "$task"
echo "task '$task' finished $(date -u +%FT%TZ)"
