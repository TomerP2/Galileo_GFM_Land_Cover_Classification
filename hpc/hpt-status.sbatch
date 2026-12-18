#!/bin/bash -l
# Daily status mail of a tuning study on Anunna: the study's worker jobs (queued, running, ended in the last day,
# with the end of the log of each failed one), its trials (tomer_peled_mgi_thesis.training.status) and the size of
# its checkpoints, mailed to one address.
#
# Submitted from the study's job folder by notebooks/model_training/3.06-tp-anunna-hpt-study.ipynb, one job per day,
# each held until its day with --begin:
#
#   sbatch --begin=2026-12-19T08:00 --output=<job folder>/runs/slurm/%x_%j.out \
#          --export=ALL,PIXI_BIN=<pixi>,PIXI_CACHE_DIR=<cache> hpc/hpt-status.sbatch <study> <mail address>
#
# If no mail program is found or sending fails, the job fails, so that Slurm's own failure mail
# (--mail-type=FAIL) arrives instead. The report is also in the job's log. Resources: the report imports only Optuna
# and pandas (tomer_peled_mgi_thesis.training.status), not PyTorch: on 2026-12-18 (Lustre 99.5 % full), a version
# that imported PyTorch spent over 10 minutes loading it from Lustre with 10 s of CPU. 1 core, 2G and 30 minutes.
#SBATCH --job-name=hpt-status
#SBATCH --partition=main
#SBATCH --qos=std
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:30:00

set -uo pipefail
study=${1:?usage: sbatch [options] hpc/hpt-status.sbatch <study> <mail address>}
to=${2:?usage: sbatch [options] hpc/hpt-status.sbatch <study> <mail address>}
: "${PIXI_BIN:?PIXI_BIN (path to the pixi executable on Lustre) is not set}"
cd "$SLURM_SUBMIT_DIR"
# CPU node without an NVIDIA driver: declare CUDA 13, or Pixi refuses to run the GPU environment (as pixi-install).
export CONDA_OVERRIDE_CUDA=13.0
report=$(mktemp)
errors=$(mktemp)
trap 'rm -f "$report" "$errors"' EXIT

{
    echo "Tuning study $study, $(date '+%F %H:%M %Z'), job folder $SLURM_SUBMIT_DIR"
    echo
    timeout 600 "$PIXI_BIN" run --locked python -m tomer_peled_mgi_thesis.training.status "$study" 2> "$errors" \
        || { echo "(could not read the study's journal:)"; tail -n 8 "$errors"; }
    echo
    echo "Worker jobs queued or running:"
    squeue --me -h -n galileo-tune,galileo-smoke -o "  %i %j %T %M of %l %R" | grep -v "(Dependency)" || true
    echo "  + $(squeue --me -h -n galileo-tune -t PENDING -o '%R' | grep -c Dependency) waiting for the previous job of their chain"
    echo
    echo "Jobs that ended in the last day:"
    ended=$(sacct -X -n -P --starttime=now-1days --name=galileo-tune,galileo-smoke -s CD,F,TO,OOM,NF,CA \
        -o JobID,JobName,State,Elapsed,ExitCode,NodeList)
    echo "${ended:-  none}" | sed 's/^/  /; s/|/  /g'
    for job in $(echo "$ended" | awk -F'|' '$3 !~ /COMPLETED/ {print $1}'); do
        log=$(ls runs/slurm/*_"$job".out 2>/dev/null | head -1)
        [ -n "$log" ] && { echo; echo "End of $log:"; tail -n 8 "$log" | cut -c1-200; }
    done
    echo
    echo "Checkpoints: $(timeout 120 du -sh "runs/models/$study" 2>/dev/null | cut -f1)"
} > "$report" 2>&1

cat "$report"
subject="[$study] status $(date +%F): $(head -n 3 "$report" | tail -n 1 | cut -c1-120)"
if command -v mail > /dev/null; then
    mail -s "$subject" "$to" < "$report"
elif command -v sendmail > /dev/null; then
    { echo "To: $to"; echo "Subject: $subject"; echo; cat "$report"; } | sendmail -t
else
    echo "no mail program (mail, sendmail) on $(hostname): report not sent" >&2
    exit 3
fi
