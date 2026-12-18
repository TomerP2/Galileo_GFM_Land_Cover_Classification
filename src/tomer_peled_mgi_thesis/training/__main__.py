"""Command line for Galileo training jobs on Anunna: train one configuration, or be one worker of a tuning study.

Run through Pixi (extra arguments are passed on), e.g. in a Slurm job with `hpc/pixi-task-gpu.sbatch`:

    pixi run --locked train-galileo --name rq1 --train-sites train --set patch_size=8 --set decoder=upernet
    pixi run --locked train-galileo --config runs/configs/rq1.json
    pixi run --locked tune-galileo --study hpo-1 --n-trials 4 --max-train-hours 3
    pixi run --locked tune-galileo --study hpo-1 --max-train-hours 2 --finish-by 2026-12-17T08:30
    pixi run --locked tune-galileo --study hpo-1 --max-train-hours 48 --finish-within 71.5 --finish-by 2027-01-04T08:00
    pixi run --locked tune-galileo --study hpo-1 --max-train-hours 48 --design src/tomer_peled_mgi_thesis/training/start_design.csv

`train` resumes from `runs/models/<name>/last.pt`, so a job that hit its time limit continues when resubmitted
with the same command. `tune` joins (or creates) the study's journal in `runs/tuning/`, so several jobs with the
same `--study` train trials in parallel. Logs go to `runs/` and the console.
"""

import argparse
import dataclasses
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from tomer_peled_mgi_thesis.config import RUNS_DIR
from tomer_peled_mgi_thesis.run_logging import log_run
from tomer_peled_mgi_thesis.targets.build import GEOWIKI_H5
from tomer_peled_mgi_thesis.training.config import TrainConfig, config_from_dict, default_run_name, parse_overrides
from tomer_peled_mgi_thesis.training.dataset import make_datasets, select_sites
from tomer_peled_mgi_thesis.training.finetune import train_model
from tomer_peled_mgi_thesis.training.tuning import (
    enqueue_design, load_study, make_objective, queue_lock_path, recover_stale_trials, run_tuning, start_window_seconds,
)


def build_parser() -> argparse.ArgumentParser:
    """Argument parser with the `train` and `tune` subcommands.

    Examples:
        >>> build_parser().parse_args(["tune", "--study", "s", "--n-trials", "2"]).n_trials
        2
    """
    parser = argparse.ArgumentParser(prog="python -m tomer_peled_mgi_thesis.training",
                                     description="Train Galileo land cover models on the HDF5 site file.")
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", type=Path, help="JSON file with TrainConfig fields (others keep their defaults)")
    common.add_argument("--set", action="append", default=[], metavar="FIELD=VALUE",
                        help="override one TrainConfig field, e.g. --set patch_size=8 --set modalities=S2,S1")
    common.add_argument("--site-file", type=Path, default=GEOWIKI_H5, help="HDF5 site file (default: Geo-Wiki)")
    common.add_argument("--train-sites", choices=("dev", "train"), default="train",
                        help="dev: development-subset sites only; train: all train-split sites (default); "
                             "both only sites with downloaded inputs")
    common.add_argument("--max-train-sites", type=int, help="seeded random subset of the training sites")
    common.add_argument("--max-val-sites", type=int, help="seeded random subset of the validation sites")
    common.add_argument("--num-workers", type=int, default=0, help="data loader worker processes (default 0)")
    common.add_argument("--no-preload", action="store_true", help="read sites from the file per batch instead of memory")
    common.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), help="default: WANDB_MODE or online")

    train = sub.add_parser("train", parents=[common], help="train one configuration (resumable)")
    train.add_argument("--name", help="run name and checkpoint folder (default: from the config)")
    train.add_argument("--stop-after", type=int, help="end after this epoch; rerun without it to continue")

    tune = sub.add_parser("tune", parents=[common], help="run trials of an Optuna study (one worker)")
    tune.add_argument("--study", required=True, help="study name; jobs with the same name share the study")
    tune.add_argument("--n-trials", type=int, help="trials this worker runs (default 1, or unlimited with --finish-by)")
    tune.add_argument("--finish-by", type=datetime.fromisoformat, metavar="YYYY-MM-DDTHH:MM",
                      help="local time by which this worker must be done: it starts no trial that could end later")
    tune.add_argument("--finish-within", type=float, metavar="HOURS",
                      help="hours from now in which this worker must be done, e.g. just under its Slurm time limit; "
                           "with --finish-by, the earlier of the two counts")
    tune.add_argument("--design", type=Path, metavar="CSV",
                      help="start design to queue before the sampler's trials (e.g. the package's start_design.csv, "
                           "notebook 3.07); rows already in the study are skipped")
    tune.add_argument("--sampler-seed", type=int, help="TPE seed (leave unset for parallel workers)")
    tune.add_argument("--max-train-hours", type=float, help="time limit per trial in GPU-hours (required here or as "
                      "--set max_train_hours=...)")
    return parser


def config_from_args(args: argparse.Namespace) -> TrainConfig:
    """Defaults, then the `--config` JSON file, then the `--set` overrides, then `--max-train-hours` (tune).

    Examples:
        >>> config_from_args(build_parser().parse_args(["train", "--set", "epochs=5"])).epochs
        5
    """
    base = config_from_dict(json.loads(args.config.read_text())) if args.config else TrainConfig()
    cfg = parse_overrides(base, args.set)
    if getattr(args, "max_train_hours", None) is not None:
        cfg = dataclasses.replace(cfg, max_train_hours=args.max_train_hours)
    return cfg


def worker_finish_by(args: argparse.Namespace, now: datetime) -> datetime | None:
    """When a tuning worker must be done: the earlier of `--finish-by` and now + `--finish-within`, or None.

    `--finish-within` serves chained Slurm jobs (Anunna's GPU jobs last at most 3 days): each job's worker is done
    before its own time limit, whenever it starts; `--finish-by` is the end of the whole study.

    Args:
        args: Parsed `tune` arguments.
        now: Current local time.

    Returns:
        The local time, or None without either option.

    Examples:
        >>> args = build_parser().parse_args(["tune", "--study", "s", "--finish-within", "70", "--finish-by", "2027-01-04T08:00"])
        >>> worker_finish_by(args, datetime(2027, 1, 1, 8))
        datetime.datetime(2027, 1, 4, 6, 0)
        >>> worker_finish_by(args, datetime(2027, 1, 3, 8))
        datetime.datetime(2027, 1, 4, 8, 0)
    """
    ends = [args.finish_by] if args.finish_by else []
    if args.finish_within is not None:
        ends.append(now + timedelta(hours=args.finish_within))
    return min(ends) if ends else None


def main(argv: list[str] | None = None) -> None:
    """Parse the command line and train, or run tuning trials.

    Side effects: trains on the GPU, writes checkpoints to `runs/models/`, a log to `runs/`, the study journal to
    `runs/tuning/` (tune) and W&B runs.

    Args:
        argv: Command-line arguments (None = `sys.argv`).

    Returns:
        None

    Examples:
        >>> main(["train", "--train-sites", "dev", "--max-train-sites", "16", "--set", "epochs=1"])  # doctest: +SKIP
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    if args.command == "tune" and cfg.max_train_hours is None:
        parser.error("tune needs a time limit per trial: --max-train-hours (or --set max_train_hours=...)")
    run_id = (args.name or default_run_name(cfg)) if args.command == "train" else args.study
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    finish_by = worker_finish_by(args, datetime.now()) if args.command == "tune" else None
    timeout = start_window_seconds(finish_by, cfg.max_train_hours, datetime.now()) if finish_by else None

    with log_run(RUNS_DIR / f"{stamp}-{args.command}-galileo-{run_id}.log") as logger:
        if timeout == 0:  # e.g. a chained worker job that starts after the study's end: skip loading the sites
            logger.info("Worker: no trial fits before %s (limit %s h per trial), nothing to do", finish_by, cfg.max_train_hours)
            return
        train_rows = select_sites(args.site_file, "train", dev_subset_only=args.train_sites == "dev",
                                  max_sites=args.max_train_sites, seed=cfg.seed)
        val_rows = select_sites(args.site_file, "val", max_sites=args.max_val_sites, seed=cfg.seed)
        logger.info("Config: %s", cfg)
        logger.info("Sites in %s: %d training (%s), %d validation", args.site_file, len(train_rows), args.train_sites, len(val_rows))
        train_data, val_data = make_datasets(cfg, args.site_file, train_rows, val_rows, preload=not args.no_preload)
        logger.info("Datasets ready")

        if args.command == "train":
            result = train_model(cfg, train_data, val_data, name=run_id, stop_after=args.stop_after,
                                 num_workers=args.num_workers, wandb_mode=args.wandb_mode)
            logger.info("Best epoch %d: val macro F1 %.3f; %d epochs, %.2f GPU-hours, %s; checkpoint %s; W&B %s",
                        result.best_epoch, result.best_macro_f1, result.epochs_trained, result.gpu_hours,
                        result.stopped, result.checkpoint, result.wandb_url)
        else:
            study = load_study(args.study, sampler_seed=args.sampler_seed)
            lock = queue_lock_path(args.study)
            if args.design:
                n_queued = enqueue_design(study, pd.read_csv(args.design), lock)
                logger.info("Start design %s: %d trials queued now", args.design, n_queued)

            def recover(study, _trial=None) -> None:  # at start and after every trial: resume interrupted trials
                if recovered := recover_stale_trials(study, lock):
                    logger.warning("Interrupted trials %s marked failed and queued again to resume", recovered)

            recover(study)
            objective = make_objective(cfg, train_data, val_data, args.study, num_workers=args.num_workers,
                                       wandb_mode=args.wandb_mode)
            n_trials = args.n_trials if args.n_trials or finish_by else 1
            logger.info("Worker: %s trials, new trials start for %s", n_trials or "unlimited",
                        f"{timeout / 3600:.2f} h (done by {finish_by:%Y-%m-%d %H:%M})" if timeout is not None else "any time")
            run_tuning(study, objective, n_trials, timeout=timeout, callbacks=(recover,))
            done = [t for t in study.trials if t.value is not None]
            best = max(done, key=lambda t: t.value) if done else None
            logger.info("Study %s: %d trials; best so far %s", args.study, len(study.trials),
                        f"trial {best.number}, val macro F1 {best.value:.3f}, {best.params}" if best else "none completed")


if __name__ == "__main__":
    main()
