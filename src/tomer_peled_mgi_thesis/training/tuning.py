"""Hyperparameter tuning with Optuna: single-objective TPE over the proposal's six hyperparameters.

Objective (proposal, section "Hyperparameter Optimization", as changed in 4.4): maximise the best validation macro
F1, with a limit on the training time of every trial. Search space:

| Hyperparameter | Values |
| --- | --- |
| encoder learning rate | 1e-6 to 1e-4, log scale (not used by a frozen encoder) |
| decoder learning rate | 1e-4 to 1e-2, log scale |
| decoder | linear, MLP, U-Net, UPerNet (the MLP of Ball et al. 2026 added to the proposal's three) |
| patch size | 2, 4, 8 |
| model size | Nano, Tiny, Base |
| fine-tuning | frozen, LoRA, full |

All other settings come from a base config, whose `max_train_hours` is the required time limit per trial: a trial
stops before an epoch would exceed it (`finetune.train_model`) and reports the best validation macro F1 it reached
by then. The learning-rate schedule is compressed into the epochs that fit (`finetune.schedule_rate`), so slow
configurations are scored on fewer epochs but with a complete warmup + cosine schedule. The GPU-hours of each trial
are kept as a trial attribute.

Parallel trials on Anunna: every Slurm job is one worker process that runs `tune-galileo` with the same study
name; the workers share one Optuna journal file on Lustre (`runs/tuning/<study>.journal`, with an open-based file
lock, as Optuna recommends for network file systems). The sampler's `constant_liar` keeps parallel workers from
proposing the same configuration. No pruner is used: the time limit is the only early stop.

Start design: instead of TPE's random start-up trials, a study can begin with a fixed, balanced table of
configurations (`START_DESIGN`, made by notebook 3.07): every model size x patch size pair twice, decoders and
fine-tuning modes spread evenly over them, learning rates on a Latin hypercube. `enqueue_design` queues its rows once
per study; workers run queued trials first, in table order, and TPE starts after `N_RANDOM_TRIALS` finished trials.

Interrupted trials: a worker that dies (node failure, a crash, a job killed at its limit) leaves its trial RUNNING in
the journal for good; the sampler would treat it as a poor result forever, and its training would be lost. Every
trial therefore records a heartbeat after each epoch, and every worker, at its start and after each trial, looks for
RUNNING trials whose heartbeat is older than `STALE_HOURS` (`recover_stale_trials`): each is marked failed and queued
again under the same run name, so `finetune.train_model` resumes it after its last saved epoch (`last.pt`); its time
limit counts the GPU-hours of both attempts. `status.study_status` summarises a study for the daily status mail.
"""

import gc
import os
import platform
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import optuna
import pandas as pd
import torch
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock

from tomer_peled_mgi_thesis.training.config import MODELS_DIR, OPTIONS, TUNING_DIR, TrainConfig
from tomer_peled_mgi_thesis.training.dataset import GeowikiGalileoDataset
from tomer_peled_mgi_thesis.training.finetune import train_model
from tomer_peled_mgi_thesis.training.status import STALE_HOURS, study_status  # noqa: F401 (part of this API)

DIRECTION = "maximize"  # best validation macro F1
OBJECTIVE_NAME = "val_macro_f1"
TUNED_DECODERS = ("linear", "mlp", "unet", "upernet")  # the proposal's three plus the MLP of Ball et al. (2026);
# `rf` is left out: it only works with a frozen encoder and has no learning rates or epochs
ENCODER_LR_RANGE = (1e-6, 1e-4)
DECODER_LR_RANGE = (1e-4, 1e-2)
N_RANDOM_TRIALS = 20  # finished trials before TPE (the start design, or random draws): with Optuna's 10, the test
# study (hpt-test-1) settled on the one best random trial and from then on mostly varied its learning rates
START_DESIGN = Path(__file__).with_name("start_design.csv")  # balanced start-up trials, written by notebook 3.07
DESIGN_COLUMNS = ("model_size", "patch_size", "decoder", "finetune", "decoder_lr", "encoder_lr")


def suggest_config(trial: optuna.Trial, base: TrainConfig) -> TrainConfig:
    """Draw one configuration of the search space; every other setting is taken from `base`.

    The encoder learning rate is only drawn when the encoder trains (LoRA or full); a frozen trial keeps `base`'s.

    Args:
        trial: Optuna trial (or `optuna.trial.FixedTrial` to build a given configuration).
        base: Config with the fixed settings.

    Returns:
        The trial's config.

    Examples:
        >>> fixed = optuna.trial.FixedTrial({"model_size": "nano", "patch_size": 8, "decoder": "linear",
        ...                                  "finetune": "frozen", "decoder_lr": 1e-3})
        >>> suggest_config(fixed, TrainConfig()).decoder
        'linear'
    """
    model_size = trial.suggest_categorical("model_size", OPTIONS["model_size"])
    patch_size = trial.suggest_categorical("patch_size", OPTIONS["patch_size"])
    decoder = trial.suggest_categorical("decoder", TUNED_DECODERS)
    finetune = trial.suggest_categorical("finetune", OPTIONS["finetune"])
    decoder_lr = trial.suggest_float("decoder_lr", *DECODER_LR_RANGE, log=True)
    encoder_lr = base.encoder_lr if finetune == "frozen" else trial.suggest_float("encoder_lr", *ENCODER_LR_RANGE, log=True)
    return replace(base, model_size=model_size, patch_size=patch_size, decoder=decoder, finetune=finetune,
                   decoder_lr=decoder_lr, encoder_lr=encoder_lr)


def journal_path(study_name: str, tuning_dir: Path = TUNING_DIR) -> Path:
    """The study's journal file, `<tuning_dir>/<study_name>.journal`."""
    return tuning_dir / f"{study_name}.journal"


def queue_lock_path(study_name: str, tuning_dir: Path = TUNING_DIR) -> Path:
    """Base path of the lock that workers hold while they change the queue (`<journal>.queue.lock` when held)."""
    return Path(f"{journal_path(study_name, tuning_dir)}.queue")


def load_study(study_name: str, storage_path: Path | None = None, sampler_seed: int | None = None) -> optuna.Study:
    """Create the study, or load it if its journal exists (so parallel workers join the same study).

    Side effect: creates the journal file and its folder.

    Args:
        study_name: Study name (also the W&B group and the checkpoint folder of its trials).
        storage_path: Journal file; default `journal_path(study_name)`.
        sampler_seed: Seed of the TPE sampler. Leave None for parallel workers: with one seed they would draw the
            same random start-up trials.

    Returns:
        The study, maximising `OBJECTIVE_NAME` with a TPE sampler whose first `N_RANDOM_TRIALS` finished trials
        are drawn at random.

    Examples:
        >>> study = load_study("demo", storage_path=tmp_path / "demo.journal", sampler_seed=0)  # doctest: +SKIP
    """
    storage_path = storage_path or journal_path(study_name)
    storage_path.parent.mkdir(parents=True, exist_ok=True)
    storage = JournalStorage(JournalFileBackend(str(storage_path), lock_obj=JournalFileOpenLock(str(storage_path))))
    with warnings.catch_warnings():  # multivariate/group TPE and metric names are flagged experimental
        warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
        sampler = optuna.samplers.TPESampler(seed=sampler_seed, n_startup_trials=N_RANDOM_TRIALS, multivariate=True, group=True,
                                             constant_liar=True)
        study = optuna.create_study(study_name=study_name, storage=storage, sampler=sampler,
                                    direction=DIRECTION, load_if_exists=True)
        study.set_metric_names([OBJECTIVE_NAME])
    return study


def design_params(row: Mapping) -> dict:
    """Optuna parameters of one row of a start design, checked against the search space.

    A frozen row gets no `encoder_lr` (`suggest_config` does not draw it). Values become plain Python types, which
    the journal storage can write.

    Args:
        row: One design row with `DESIGN_COLUMNS` (`encoder_lr` may be empty for frozen rows).

    Returns:
        The parameters for `study.enqueue_trial`.

    Raises:
        ValueError: A value is outside the search space.

    Examples:
        >>> design_params({"model_size": "nano", "patch_size": 8, "decoder": "mlp", "finetune": "frozen",
        ...                "decoder_lr": 1e-3, "encoder_lr": None})
        {'model_size': 'nano', 'patch_size': 8, 'decoder': 'mlp', 'finetune': 'frozen', 'decoder_lr': 0.001}
    """
    params = {"model_size": str(row["model_size"]), "patch_size": int(row["patch_size"]), "decoder": str(row["decoder"]),
              "finetune": str(row["finetune"]), "decoder_lr": float(row["decoder_lr"])}
    if params["finetune"] != "frozen":
        params["encoder_lr"] = float(row["encoder_lr"])
    choices = {"model_size": OPTIONS["model_size"], "patch_size": OPTIONS["patch_size"], "decoder": TUNED_DECODERS,
               "finetune": OPTIONS["finetune"]}
    ranges = {"decoder_lr": DECODER_LR_RANGE, "encoder_lr": ENCODER_LR_RANGE}
    bad = [k for k, v in params.items() if (v not in choices[k] if k in choices else not ranges[k][0] <= v <= ranges[k][1])]
    if bad:
        raise ValueError(f"design row outside the search space ({', '.join(bad)}): {params}")
    return params


def enqueue_design(study: optuna.Study, design: pd.DataFrame, lock_path: Path) -> int:
    """Queue the start design's rows that the study does not have yet; workers run queued trials first, in order.

    Every queued trial carries its row number (`design_row`), so a row is queued once per study however often this
    runs: each worker job calls it at start, and a file lock (`<lock_path>.lock`, as the journal's) keeps two workers
    that start together from queueing the table twice. A row whose trial failed is not queued again.

    Args:
        study: The study.
        design: Start design with `DESIGN_COLUMNS`, one row per trial, in the order to run them (`START_DESIGN`).
        lock_path: Base path of the lock file, next to the journal.

    Returns:
        Number of rows queued now.

    Examples:
        >>> enqueue_design(study, pd.read_csv(START_DESIGN), journal_path("hpo-1"))  # doctest: +SKIP
        20
    """
    params = [design_params(row) for _, row in design.iterrows()]  # check every row before queueing any
    lock = JournalFileOpenLock(str(lock_path))
    lock.acquire()
    try:
        have = {t.user_attrs.get("design_row") for t in study.get_trials(deepcopy=False)}
        todo = [(i, p) for i, p in enumerate(params) if i not in have]
        for i, p in todo:
            study.enqueue_trial(p, user_attrs={"design_row": i})
    finally:
        lock.release()
    return len(todo)


def make_objective(base: TrainConfig, train_data: GeowikiGalileoDataset, val_data: GeowikiGalileoDataset,
                   study_name: str, device: torch.device | None = None, num_workers: int = 0,
                   wandb_mode: str | None = None, models_dir: Path = MODELS_DIR) -> Callable[[optuna.Trial], float]:
    """Objective of one trial: train `suggest_config(trial, base)` within the time limit; return the best val macro F1.

    The datasets are built once per worker and shared by its trials (the search space changes no input setting).
    Each trial is a run named `<study>-trial<NNN>` with its checkpoints in `<models_dir>/<study>/`, in W&B group
    `<study>`. Trial attributes record the run name, the worker (node, Slurm job), why training stopped (`"time_budget"` when the limit ended it),
    the GPU-hours, the best epoch, the GPU and the peak GPU memory.

    Args:
        base: Fixed settings, including `max_train_hours` (time limit per trial, required).
        train_data, val_data: Datasets built with `base` (`dataset.make_datasets`).
        study_name: Study name.
        device, num_workers, wandb_mode: As in `finetune.train_model`.
        models_dir: Parent of the study's checkpoint folder.

    Returns:
        A function for `study.optimize`.

    Raises:
        ValueError: `base.max_train_hours` is not set.

    Examples:
        >>> study.optimize(make_objective(base, train_data, val_data, "hpo-1"), n_trials=1)  # doctest: +SKIP
    """
    if base.max_train_hours is None:
        raise ValueError("set max_train_hours in the base config: it is the time limit of every tuning trial")

    def objective(trial: optuna.Trial) -> float:
        cfg = suggest_config(trial, base)
        name = trial.user_attrs.get("resume_of") or f"{study_name}-trial{trial.number:03d}"  # a recovered trial resumes
        trial.set_user_attr("run_name", name)
        trial.set_user_attr("heartbeat", time.time())

        def heartbeat(entry: dict) -> None:  # after every epoch: this trial is alive (see recover_stale_trials)
            trial.set_user_attr("heartbeat", time.time())
            trial.set_user_attr("epochs_done", entry["epoch"])
        trial.set_user_attr("gpu", torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu")
        trial.set_user_attr("node", platform.node())  # worker: node and Slurm job (parallel workers on Anunna)
        trial.set_user_attr("slurm_job", os.environ.get("SLURM_JOB_ID", "none"))
        try:
            result = train_model(cfg, train_data, val_data, name=name, device=device, group=study_name, tags=("tuning",),
                                 num_workers=num_workers, wandb_mode=wandb_mode, models_dir=models_dir / study_name,
                                 callbacks=(heartbeat,))
            trial.set_user_attr("stopped", result.stopped)
            trial.set_user_attr("gpu_hours", result.gpu_hours)
            trial.set_user_attr("best_epoch", result.best_epoch)
            trial.set_user_attr("epochs_trained", result.epochs_trained)
            trial.set_user_attr("peak_gpu_mem_gb", result.peak_gpu_mem_gb)
            trial.set_user_attr("wandb_url", result.wandb_url)
            return result.best_macro_f1
        finally:  # free the trial's model before the next trial of this worker
            result = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return objective


def start_window_seconds(finish_by: datetime, max_train_hours: float, now: datetime, margin_hours: float = 0.25) -> float:
    """Seconds from `now` during which a new trial may still start and end before `finish_by`.

    A trial takes at most about `max_train_hours` plus building the model and the last checkpoint (`margin_hours`),
    so a worker that has to be done by `finish_by` starts no trial after `finish_by - max_train_hours - margin`.
    This is Optuna's `timeout`: checked before each trial, a running trial is never interrupted.

    Args:
        finish_by: When the worker must be done (naive = local time, like `now`).
        max_train_hours: Time limit per trial.
        now: Current time.
        margin_hours: Allowance for model building and checkpointing per trial.

    Returns:
        Seconds, at least 0 (0 = start no trial).

    Examples:
        >>> start_window_seconds(datetime(2026, 1, 2, 8), 2.0, now=datetime(2026, 1, 2, 5, 30))
        900.0
        >>> start_window_seconds(datetime(2026, 1, 2, 8), 2.0, now=datetime(2026, 1, 2, 7))
        0.0
    """
    return max((finish_by - now).total_seconds() - (max_train_hours + margin_hours) * 3600, 0.0)


def recover_stale_trials(study: optuna.Study, lock_path: Path, stale_hours: float = STALE_HOURS,
                         now: float | None = None) -> list[int]:
    """Mark interrupted trials failed and queue them again, to resume from their last saved epoch.

    A RUNNING trial whose heartbeat (or start, if it has none) is older than `stale_hours` belongs to a worker that
    died. It is told FAIL, so the sampler no longer counts it as running, and its parameters are queued again with
    `resume_of` = its run name (the new trial trains in the same folder and W&B run, from `last.pt`), `recovered_from`
    = its number, and its `design_row`, if any. A trial that died before its parameters were drawn is only marked
    failed. Runs under the queue lock, so two workers never recover the same trial.

    Args:
        study: The study.
        lock_path: Base path of the queue lock (`queue_lock_path`).
        stale_hours: Hours without a heartbeat after which a trial counts as interrupted.
        now: Current time in seconds since the epoch (default: now).

    Returns:
        Numbers of the trials recovered.

    Examples:
        >>> recover_stale_trials(load_study("hpo-1"), queue_lock_path("hpo-1"))  # doctest: +SKIP
        [7]
    """
    now = time.time() if now is None else now
    lock = JournalFileOpenLock(str(lock_path))
    lock.acquire()
    try:
        recovered = []
        for t in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.RUNNING,)):
            last = t.user_attrs.get("heartbeat", t.datetime_start.timestamp() if t.datetime_start else now)
            if now - last < stale_hours * 3600:
                continue
            study.tell(t.number, state=optuna.trial.TrialState.FAIL)
            if t.params and "run_name" in t.user_attrs:
                attrs = {"resume_of": t.user_attrs["run_name"], "recovered_from": t.number}
                if "design_row" in t.user_attrs:
                    attrs["design_row"] = t.user_attrs["design_row"]
                study.enqueue_trial(t.params, user_attrs=attrs)
            recovered.append(t.number)
    finally:
        lock.release()
    return recovered


def run_tuning(study: optuna.Study, objective: Callable[[optuna.Trial], float], n_trials: int | None,
               timeout: float | None = None, callbacks: Sequence[Callable] = ()) -> None:
    """Run trials in this process until `n_trials` are done or `timeout` seconds have passed (Optuna's semantics:
    no new trial starts after `timeout`, a running one finishes); a trial that runs out of GPU memory is recorded
    as failed. `callbacks` are Optuna's: called with (study, trial) after every trial.

    Side effects: trains models (see `make_objective`) and writes to the study's journal.

    Examples:
        >>> run_tuning(load_study("hpo-1"), objective, n_trials=2)  # doctest: +SKIP
    """
    study.optimize(objective, n_trials=n_trials, timeout=timeout, catch=(torch.cuda.OutOfMemoryError,),
                   gc_after_trial=True, callbacks=list(callbacks))


def trials_table(study: optuna.Study) -> pd.DataFrame:
    """One row per trial: state, best validation macro F1, hyperparameters and attributes; `best` marks the best trial.

    Examples:
        >>> trials_table(load_study("hpo-1"))  # doctest: +SKIP
    """
    df = study.trials_dataframe(attrs=("number", "state", "value", "params", "user_attrs", "duration"))
    df.columns = [c.replace("params_", "").replace("user_attrs_", "") for c in df.columns]
    df = df.rename(columns={"value": OBJECTIVE_NAME, f"value_{OBJECTIVE_NAME}": OBJECTIVE_NAME})  # with/without metric name
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    df["best"] = df["number"] == (study.best_trial.number if completed else -1)
    return df.set_index("number").sort_values(OBJECTIVE_NAME, ascending=False)
