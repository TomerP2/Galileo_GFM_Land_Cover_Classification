#!/bin/bash -l
# Run one Pixi task of this repository on one GPU of Anunna's gpu partition (WUR HPC).
#
# Submitted from the repository clone on Lustre by notebooks/model_training/3.02-tp-anunna-training-job.ipynb,
# which adds the project number, the log file and where Pixi lives:
#
#   sbatch --comment=<project number> --output=<clone>/runs/slurm/%x_%j.out \
#          --export=ALL,PIXI_BIN=<pixi>,PIXI_CACHE_DIR=<cache> hpc/pixi-task-gpu.sbatch check-galileo-training
#
# Arguments after the task name are passed on to it, e.g. a training run or one worker of a tuning study:
#
#   sbatch ... hpc/pixi-task-gpu.sbatch train-galileo --name rq1 --train-sites train
#   sbatch ... hpc/pixi-task-gpu.sbatch tune-galileo --study hpo-1 --n-trials 2 --max-train-hours 3
#
# Resources: one GPU with bf16 (A100, L40S or A6000; the V100s have no bf16), 4 cores and 6G memory, 50 minutes.
# Measured (job 44881511, 2026-12-15, 3.01 with 3,156 train / 1,000 val sites, A100): 24 min, 93 % CPU use of
# 4 cores, peak memory 4.2 GB, GPU use ~88 %. The limit is about 2x that run (an L40S or A6000 is slower than an
# A100). Raise time and memory when 3.01 gets more sites or epochs. 3.01 checkpoints every epoch, so a run that
# hits the limit resumes when resubmitted. Check use after every run (notebook 3.02, section 7).
#SBATCH --job-name=galileo-train
#SBATCH --partition=gpu
#SBATCH --qos=std
#SBATCH --gres=gpu:1
#SBATCH --constraint=A100|L40S|A6000
#SBATCH --cpus-per-task=4
#SBATCH --mem=6G
#SBATCH --time=00:50:00

set -euo pipefail
task=${1:?usage: sbatch [options] hpc/pixi-task-gpu.sbatch <pixi task> [task arguments]}
shift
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

echo "job $SLURM_JOB_ID on $(hostname), task '$task $*', commit $(git rev-parse --short HEAD), $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
"$PIXI_BIN" run --locked python -c "import torch; x = torch.ones(2, device='cuda'); \
print('torch', torch.__version__, 'CUDA', torch.version.cuda, torch.cuda.get_device_name(0), 'bf16', torch.cuda.is_bf16_supported(), (x + x).sum().item())"

"$PIXI_BIN" run --locked "$task" "$@"
echo "task '$task' finished $(date -u +%FT%TZ)"
