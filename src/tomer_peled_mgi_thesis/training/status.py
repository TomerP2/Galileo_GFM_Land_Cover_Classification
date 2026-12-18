"""Status of a tuning study, for the daily status mail (`hpc/hpt-status.sbatch`).

Imports only Optuna and pandas, not PyTorch or the training code: on a CPU node that reads the environment from a busy
Lustre, importing PyTorch alone took minutes (2026-12-18), and the status job needs none of it.

Usage:

    pixi run --locked python -m tomer_peled_mgi_thesis.training.status hpt-1
"""

import argparse
import time
from pathlib import Path

import optuna
import pandas as pd
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock

from tomer_peled_mgi_thesis.config import RUNS_DIR

STALE_HOURS = 6.0  # a RUNNING trial without a heartbeat for this long is taken as interrupted: about 3 epochs of the
# slowest configuration (Base patch 2, 2.1 h per epoch), far more than any pause in a live trial


def open_study(study_name: str, storage_path: Path | None = None) -> optuna.Study:
    """Load an existing study from its journal (default `runs/tuning/<study_name>.journal`), without a sampler.

    Raises:
        KeyError: The journal holds no study of that name.
    """
    path = str(storage_path or RUNS_DIR / "tuning" / f"{study_name}.journal")
    return optuna.load_study(study_name=study_name,
                             storage=JournalStorage(JournalFileBackend(path, lock_obj=JournalFileOpenLock(path))))


def study_status(study: optuna.Study, now: float | None = None, hours: float = 24.0) -> str:
    """Plain-text summary of a study for a status mail: trial counts, the best trial, what finished, failed or was
    recovered in the last `hours`, and every running trial with its last heartbeat.

    Args:
        study: The study.
        now: Current time in seconds since the epoch (default: now).
        hours: Window for "recent" trials.

    Returns:
        The summary.

    Examples:
        >>> print(study_status(open_study("hpo-1")))  # doctest: +SKIP
    """
    now = time.time() if now is None else now
    trials = study.get_trials(deepcopy=False)
    since = now - hours * 3600

    def config(t: optuna.trial.FrozenTrial) -> str:
        p = t.params or t.system_attrs.get("fixed_params", {})
        return f"{p.get('model_size', '?')}-p{p.get('patch_size', '?')}-{p.get('decoder', '?')}-{p.get('finetune', '?')}"

    def ended(t: optuna.trial.FrozenTrial) -> bool:
        return t.datetime_complete is not None and t.datetime_complete.timestamp() >= since

    counts = pd.Series([t.state.name for t in trials]).value_counts().to_dict() if trials else {}
    design = sum(t.state == optuna.trial.TrialState.COMPLETE and "design_row" in t.user_attrs for t in trials)
    lines = [f"Study {study.study_name}: {len(trials)} trials {counts}; start design complete: {design}"]
    done = [t for t in trials if t.state == optuna.trial.TrialState.COMPLETE]
    if done:
        best = max(done, key=lambda t: t.value)
        lines.append(f"Best: trial {best.number} {config(best)}, val macro F1 {best.value:.3f} "
                     f"(decoder lr {best.params['decoder_lr']:.1e}, encoder lr {best.params.get('encoder_lr', float('nan')):.1e})")
    lines.append(f"\nFinished in the last {hours:.0f} h:")
    for t in [t for t in done if ended(t)]:
        a = t.user_attrs
        lines.append(f"  trial {t.number:3d} {config(t):28s} F1 {t.value:.3f}  {a.get('epochs_trained', '?')} epochs, "
                     f"{a.get('gpu_hours', float('nan')):.1f} GPU-h, {a.get('stopped', '?')}")
    failed = [t for t in trials if t.state == optuna.trial.TrialState.FAIL and ended(t)]
    if failed:
        lines.append(f"Failed in the last {hours:.0f} h (interrupted ones are queued again to resume):")
        lines += [f"  trial {t.number:3d} {config(t)} on {t.user_attrs.get('node', '?')}" for t in failed]
    lines.append("Running:")
    for t in [t for t in trials if t.state == optuna.trial.TrialState.RUNNING]:
        a = t.user_attrs
        age = (now - a["heartbeat"]) / 3600 if "heartbeat" in a else float("nan")
        lines.append(f"  trial {t.number:3d} {config(t):28s} {a.get('epochs_done', 0)} epochs, last heartbeat "
                     f"{age:.1f} h ago, {a.get('node', '?')} job {a.get('slurm_job', '?')}"
                     + ("  <- stale, recovered at the next trial end" if age > STALE_HOURS else ""))
    waiting = [t for t in trials if t.state == optuna.trial.TrialState.WAITING]
    lines.append(f"Queued: {len(waiting)}" + (f" (next: {config(waiting[0])})" if waiting else ""))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    """Print the summary of the study named on the command line (its journal in `runs/tuning/`)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("study")
    parser.add_argument("--hours", type=float, default=24.0, help="window for recent trials (default 24)")
    args = parser.parse_args(argv)
    print(study_status(open_study(args.study), hours=args.hours))


if __name__ == "__main__":
    main()
