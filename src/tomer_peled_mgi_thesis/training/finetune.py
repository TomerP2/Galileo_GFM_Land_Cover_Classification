"""Training loop, evaluation, checkpoints and W&B logging of one `TrainConfig`.

It follows Galileo's fine-tuning loop (`src/eval/finetune.py`): AdamW, bf16 autocast, gradient accumulation to
`effective_batch_size` and gradient clipping, with Galileo's `adjust_learning_rate` (linear warmup, half-cycle
cosine to `min_lr`) applied per parameter group, so the encoder and the head have their own peak learning rates.
The loss is cross-entropy on the labelled cells ("Not sure" ignored), optionally with class weights
`n / (K n_c)` from the training sites (sklearn's `class_weight="balanced"`), so every class counts equally in the
loss, in line with macro F1. The validation loss uses the same weights.

`train_model` evaluates the validation sites after every epoch (macro F1, overall accuracy, per-class F1) and
checkpoints to `runs/models/<name>/`:

- `last.pt` every epoch: trained tensors, optimiser state, history, best epoch so far, GPU-hours, W&B id. A
  call with the same name resumes after the last saved epoch, in the same W&B run (the config and the number of
  sites must be unchanged); a finished run is loaded without training.
- `checkpoint.pt`: the best epoch by validation macro F1 (trained tensors and config only).

Both are written to a temporary file and renamed, so an interrupted job (e.g. a Slurm time limit) never leaves a
broken checkpoint. Shuffling, augmentation and dropout are seeded per epoch, so a resumed run sees the same data
order as an uninterrupted one (GPU kernels are not fully deterministic).

For hyperparameter tuning, `cfg.max_train_hours` is a time limit with a budget-aware schedule (in the spirit of
Li et al. 2020, "Budgeted training"): after every epoch, the number of epochs that still fit in the limit is
estimated from that epoch's duration, and the rest of the schedule is compressed into them
(`schedule_rate`), so the learning rate reaches `min_lr` at the last epoch that fits instead of being cut off
halfway down the cosine. Training stops before an epoch would exceed the limit. `callbacks` receive every epoch's
scores (e.g. Optuna's `trial.report`).

The random forest decoder (`decoder="rf"`) has no gradients, so `train_model` hands it to `fit_random_forest`:
one pass over the training sites with the frozen encoder collects the per-pixel embeddings of a random sample of
`rf_max_pixels` labelled cells, a scikit-learn `RandomForestClassifier` is fitted on them (Ball et al. 2026), and
the validation sites are scored as for the other decoders. It is recorded as one "epoch", with the same files,
W&B logging and `TrainResult`, plus `forest.joblib`.
"""

import logging
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import wandb
from einops import rearrange
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from tomer_peled_mgi_thesis import single_file_galileo as sfg
from tomer_peled_mgi_thesis.classes import CLASS_NAMES
from tomer_peled_mgi_thesis.config import RUNS_DIR
from tomer_peled_mgi_thesis.h5store import git_state
from tomer_peled_mgi_thesis.training.config import (
    INPUT_FIELDS, MODELS_DIR, WANDB_ENTITY, WANDB_PROJECT, TrainConfig, default_device, default_run_name,
)
from tomer_peled_mgi_thesis.training.dataset import GeowikiGalileoDataset
from tomer_peled_mgi_thesis.training.metrics import classification_scores
from tomer_peled_mgi_thesis.training.model import (
    FOREST_FILE, N_CLASSES, GalileoSegmenter, count_parameters, trainable_state,
)

logger = logging.getLogger(__name__)


# ---------------- W&B ----------------
WANDB_ATTEMPTS = 3  # online attempts before falling back to offline logging
WANDB_RETRY_SECONDS = 60  # wait before the 2nd attempt, doubled before the 3rd
WANDB_INIT_TIMEOUT = 180  # seconds one attempt may take (W&B's default is 90)


def init_wandb_run(mode: str | None = None, attempts: int = WANDB_ATTEMPTS, retry_seconds: float = WANDB_RETRY_SECONDS,
                   init: Callable = wandb.init, **kwargs) -> wandb.Run:
    """Start a W&B run; if the W&B server cannot be reached, retry, then log offline instead of failing.

    A W&B outage must not end training: on Anunna a tuning worker died when `wandb.init` timed out on an HTTP 500
    from W&B (study hpt-test-1, trial 8). Online attempts are retried after `retry_seconds`, doubling; if all fail, the
    run is started with `mode="offline"` under the same id, so it can be uploaded later with
    `pixi run wandb sync runs/wandb/offline-run-*`. Offline or disabled runs are started once, without retries.

    Args:
        mode: `"online"`, `"offline"`, `"disabled"`, or None (follows `WANDB_MODE`, else online).
        attempts: Online attempts before the offline fallback.
        retry_seconds: Wait before the second attempt; doubled before each further one.
        init: The function that starts the run (`wandb.init`; replaceable in tests).
        **kwargs: Passed on to `init` (project, name, config, id, resume, ...).

    Returns:
        The run.

    Raises:
        wandb.errors.Error: Only if the offline run cannot be started either.

    Examples:
        >>> run = init_wandb_run(project="demo", mode="disabled")  # doctest: +SKIP
    """
    settings = wandb.Settings(init_timeout=WANDB_INIT_TIMEOUT)
    if (mode or os.environ.get("WANDB_MODE", "online")) in ("offline", "disabled", "dryrun"):
        return init(mode=mode, settings=settings, **kwargs)
    for attempt in range(attempts):
        try:
            return init(mode=mode, settings=settings, **kwargs)
        except wandb.errors.Error as err:
            logger.warning("W&B start failed (attempt %d of %d): %s", attempt + 1, attempts, str(err).splitlines()[0])
            if attempt + 1 < attempts:
                time.sleep(retry_seconds * 2**attempt)
    logger.warning("W&B unreachable: logging this run offline; upload it later with `wandb sync`")
    return init(mode="offline", settings=settings, **kwargs)


# ---------------- optimiser, schedule and loss ----------------
def make_optimizer(model: GalileoSegmenter, cfg: TrainConfig) -> torch.optim.AdamW:
    """AdamW with one parameter group for the head (`decoder_lr`) and one for the trainable encoder weights.

    Each group carries its peak learning rate as `max_lr` and its `name`; a frozen encoder has no group.

    Examples:
        >>> [g["name"] for g in make_optimizer(model, cfg).param_groups]  # doctest: +SKIP
        ['decoder', 'encoder']
    """
    groups = [{"params": list(model.head.parameters()), "max_lr": cfg.decoder_lr, "name": "decoder"}]
    encoder_params = [p for p in model.encoder.parameters() if p.requires_grad]
    if encoder_params:
        groups.append({"params": encoder_params, "max_lr": cfg.encoder_lr, "name": "encoder"})
    return torch.optim.AdamW(groups, lr=cfg.decoder_lr, weight_decay=cfg.weight_decay)


def set_learning_rates(opt: torch.optim.Optimizer, epoch: float, cfg: TrainConfig) -> None:
    """Set every group's learning rate for a (fractional) epoch with Galileo's warmup + cosine schedule.

    Side effect: changes `lr` of each parameter group in place. Warmup lasts `int(epochs * warmup_fraction)`
    epochs (Galileo: `int(epochs * 0.1)`); the cosine decays each group from its `max_lr` to `min_lr` (or to
    `max_lr` if that is lower).

    Args:
        opt: Optimiser from `make_optimizer`.
        epoch: Epochs done so far, e.g. 2.5 halfway through the third epoch.
        cfg: Run config.

    Returns:
        None

    Examples:
        >>> opt = torch.optim.SGD([{"params": [torch.zeros(1, requires_grad=True)], "max_lr": 1e-3}], lr=0)
        >>> set_learning_rates(opt, 20, TrainConfig(epochs=20)); opt.param_groups[0]["lr"]
        1e-06
    """
    warmup = int(cfg.epochs * cfg.warmup_fraction)
    for group in opt.param_groups:  # Galileo's schedule, one parameter group at a time
        sfg.adjust_learning_rate(SimpleNamespace(param_groups=[group]), epoch, warmup, cfg.epochs,
                                 group["max_lr"], min(cfg.min_lr, group["max_lr"]))


def epochs_that_fit(epochs_done: int, hours_used: float, epoch_hours: float, cfg: TrainConfig) -> int:
    """Total epochs the run can do: `cfg.epochs`, or fewer if the remaining epochs would exceed `max_train_hours`.

    Each further epoch is assumed to take `epoch_hours` (the last epoch's duration). At least the epochs already
    done.

    Examples:
        >>> cfg = TrainConfig(epochs=20, max_train_hours=1.0)
        >>> epochs_that_fit(2, hours_used=0.2, epoch_hours=0.1, cfg=cfg)  # 8 more epochs fit in the 0.8 h left
        10
        >>> epochs_that_fit(2, hours_used=0.2, epoch_hours=0.1, cfg=TrainConfig(epochs=20))  # no limit
        20
    """
    if not cfg.max_train_hours or epoch_hours <= 0:
        return cfg.epochs
    more = int((cfg.max_train_hours - hours_used) // epoch_hours)
    return max(epochs_done, min(cfg.epochs, epochs_done + more))


def schedule_rate(position: float, epochs_done: int, planned_epochs: int, cfg: TrainConfig) -> float:
    """Schedule epochs per real epoch, so the schedule ends (at `cfg.epochs`) when the last planned epoch ends.

    The schedule (`set_learning_rates`) is defined over `cfg.epochs` "schedule epochs". `position` is how far the
    run has got along it. The remaining part, `cfg.epochs - position`, is spread evenly over the
    `planned_epochs - epochs_done` real epochs left, so the learning rate continues smoothly from where it is and
    reaches `min_lr` at the end of the last planned epoch. Without a time limit, `planned_epochs == cfg.epochs`
    and the rate is 1: Galileo's schedule, unchanged.

    Examples:
        >>> schedule_rate(2.0, epochs_done=2, planned_epochs=20, cfg=TrainConfig(epochs=20))
        1.0
        >>> schedule_rate(1.0, epochs_done=1, planned_epochs=5, cfg=TrainConfig(epochs=20))  # 19 left in 4 epochs
        4.75
    """
    left = planned_epochs - epochs_done
    return (cfg.epochs - position) / left if left > 0 else 1.0


def balanced_class_weights(labels: np.ndarray, n_classes: int = N_CLASSES) -> np.ndarray:
    """Cross-entropy class weights `n / (K n_c)` over the labelled cells (sklearn's `class_weight="balanced"`).

    Args:
        labels: Merged classes 1-K, 0 = Not sure (ignored); any shape.
        n_classes: K.

    Returns:
        float64 weights `(K,)` for classes 1-K (index 0 = class 1); 0 for a class without cells.

    Examples:
        >>> balanced_class_weights(np.array([1, 1, 1, 2, 0]), n_classes=3).round(3).tolist()
        [0.444, 1.333, 0.0]
    """
    counts = np.bincount(labels[labels > 0] - 1, minlength=n_classes).astype(np.float64)
    return np.where(counts > 0, counts.sum() / (n_classes * np.maximum(counts, 1)), 0.0)


def loss_weights(cfg: TrainConfig, train_data: GeowikiGalileoDataset) -> torch.Tensor | None:
    """The run's cross-entropy weights: None (`class_weights="none"`) or balanced weights of the training sites.

    Examples:
        >>> loss_weights(TrainConfig(class_weights="none"), train_data) is None  # doctest: +SKIP
        True
    """
    if cfg.class_weights == "none":
        return None
    return torch.tensor(balanced_class_weights(train_data.inner_labels()), dtype=torch.float32)


# ---------------- one epoch ----------------
def to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    """Move every tensor of a batch to `device` (asynchronously from pinned memory)."""
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def train_one_epoch(model: GalileoSegmenter, loader: DataLoader, opt: torch.optim.Optimizer, cfg: TrainConfig,
                    epoch: float, device: torch.device, weight: torch.Tensor | None = None, rate: float = 1.0) -> float:
    """Train one epoch: bf16 forward, weighted cross-entropy, accumulated gradients, clipping, scheduled steps.

    Side effects: updates the model's weights and the optimiser state; sets the learning rates before each step.

    Args:
        model: The model, on `device`.
        loader: Training batches (`dataset.GeowikiGalileoDataset`).
        opt: Optimiser (`make_optimizer`).
        cfg: Run config (`batch_size`, `effective_batch_size`, `grad_clip`, schedule).
        epoch: Schedule position at the start of this epoch (the zero-based epoch number without a time limit).
        device: Device of the model.
        weight: Class weights on `device`, or None.
        rate: Schedule epochs per real epoch (`schedule_rate`; 1 without a time limit).

    Returns:
        Mean training loss over the batches.

    Examples:
        >>> train_one_epoch(model, train_dl, opt, cfg, epoch=0, device=device)  # doctest: +SKIP
        1.53
    """
    model.train()
    grad_accum = max(1, cfg.effective_batch_size // cfg.batch_size)
    params = [p for p in model.parameters() if p.requires_grad]
    losses = []
    for i, batch in enumerate(loader):
        batch = to_device(batch, device)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            logits = model(batch)
        loss = F.cross_entropy(logits.float(), batch["target"], weight=weight, ignore_index=-1)
        (loss / grad_accum).backward()
        if (i + 1) % grad_accum == 0 or i + 1 == len(loader):
            set_learning_rates(opt, epoch + rate * i / len(loader), cfg)
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            opt.step()
            opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
    return float(np.mean(losses))


@torch.no_grad()
def predict_logits(model: GalileoSegmenter, loader: DataLoader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Logits `(N, C, 10, 10)` (float32, CPU) and targets `(N, 10, 10)` of every batch, in loader order.

    Examples:
        >>> logits, targets = predict_logits(model, val_dl, device)  # doctest: +SKIP
    """
    model.eval()
    logits, targets = [], []
    for batch in loader:
        with torch.autocast(device.type, dtype=torch.bfloat16):
            logits.append(model(to_device(batch, device)).float().cpu())
        targets.append(batch["target"])
    return torch.cat(logits), torch.cat(targets)


def evaluate(model: GalileoSegmenter, loader: DataLoader, device: torch.device, weight: torch.Tensor | None = None) -> dict:
    """Loss, macro F1, overall accuracy and per-class F1 on the labelled cells of a loader's sites.

    Args:
        model: The model.
        loader: Evaluation batches (no augmentation).
        device: Device of the model.
        weight: Class weights of the loss (the training weights, so the losses are comparable), or None.

    Returns:
        `loss`, `macro_f1` (classes present in the reference), `overall_accuracy`, `per_class_f1` (array of
        `N_CLASSES`) and `n_cells`.

    Examples:
        >>> evaluate(model, val_dl, device)["macro_f1"]  # doctest: +SKIP
        0.53
    """
    logits, targets = predict_logits(model, loader, device)
    y, p = targets.flatten().numpy(), logits.argmax(1).flatten().numpy()
    keep = y >= 0
    return {
        "loss": F.cross_entropy(logits, targets, weight=None if weight is None else weight.cpu(), ignore_index=-1).item(),
        **classification_scores(y[keep], p[keep]),
        "per_class_f1": f1_score(y[keep], p[keep], labels=range(N_CLASSES), average=None, zero_division=0),
        "n_cells": int(keep.sum()),
    }


def predict_sites(model: GalileoSegmenter, data: GeowikiGalileoDataset, device: torch.device, batch_size: int = 32) -> np.ndarray:
    """Predicted merged classes (1-7) of the labelled block of every site of a dataset, `(N, 10, 10)`, in row order.

    Examples:
        >>> predict_sites(model, val_data, device).shape  # doctest: +SKIP
        (1000, 10, 10)
    """
    logits, _ = predict_logits(model, DataLoader(data, batch_size=batch_size), device)
    return logits.argmax(1).numpy().astype(np.uint8) + 1


# ---------------- checkpoints ----------------
def save_atomic(obj: dict, path: Path) -> None:
    """`torch.save` via a temporary file that is then renamed, so an interruption never leaves a half-written file."""
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def check_datasets(cfg: TrainConfig, train_data: GeowikiGalileoDataset, val_data: GeowikiGalileoDataset) -> None:
    """Raise if a dataset was built with other input settings, or the training set's augmentation differs from `cfg`.

    Datasets can be reused between runs that only differ in model settings (e.g. tuning trials); this catches a
    reused dataset with other modalities or time steps, which would silently train on the wrong inputs.

    Raises:
        ValueError: A mismatch.
    """
    wanted = {k: getattr(cfg, k) for k in INPUT_FIELDS}
    for label, data in (("training", train_data), ("validation", val_data)):
        if data.input_settings() != wanted:
            raise ValueError(f"{label} dataset built with {data.input_settings()}, the config has {wanted}")
    if train_data.augment != cfg.augment or val_data.augment:
        raise ValueError(f"training augmentation must be {cfg.augment} and validation augmentation off")


@dataclass
class TrainResult:
    """Outcome of `train_model`: scores of the epoch used, the history, and the model with that epoch loaded."""

    epoch: int  # epoch whose weights `model` holds (best or last)
    macro_f1: float  # its validation macro F1
    best_epoch: int
    best_macro_f1: float
    epochs_trained: int
    gpu_hours: float  # training + validation time, summed over resumed jobs
    peak_gpu_mem_gb: float  # NaN when loaded without training or on the CPU
    stopped: str  # "completed", "stop_after" or "time_budget"
    history: pd.DataFrame
    checkpoint: Path
    wandb_url: str | None
    model: GalileoSegmenter


def train_model(cfg: TrainConfig, train_data: GeowikiGalileoDataset, val_data: GeowikiGalileoDataset,
                name: str | None = None, device: torch.device | None = None, group: str | None = None,
                tags: Sequence[str] = (), resume: bool = True, stop_after: int | None = None, use: str = "best",
                num_workers: int = 0, callbacks: Sequence[Callable[[dict], None]] = (),
                wandb_mode: str | None = None, models_dir: Path = MODELS_DIR) -> TrainResult:
    """Train one configuration, checkpointing every epoch to `<models_dir>/<name>/` and resuming from there.

    Side effects: writes `last.pt` and `checkpoint.pt`, logs to W&B (unless `wandb_mode="disabled"`) and to the
    package logger (`log_run` shows it).

    Args:
        cfg: Run config.
        train_data: Training sites, built with `cfg`'s input settings and `augment=cfg.augment`.
        val_data: Validation sites (no augmentation); they also pick the best epoch.
        name: Run name and checkpoint folder; default `default_run_name(cfg)`. To train from scratch, use another
            name or delete the folder.
        device: Default `config.default_device()`.
        group, tags: W&B grouping (e.g. the tuning study or research question).
        resume: Continue from `last.pt` if it exists.
        stop_after: End after this epoch even if `cfg.epochs` is higher; a later call without it continues.
        use: Return the `"best"` validation epoch (`checkpoint.pt`) or the `"last"` one (`last.pt`).
        num_workers: Loader worker processes (0: load in the main process, fastest with preloaded datasets).
        callbacks: Called after every epoch with that epoch's history entry; an exception stops training (the
            epoch's checkpoint is already saved), e.g. `optuna.TrialPruned` from a single-objective study.
        wandb_mode: `"online"`, `"offline"` or `"disabled"`; None follows `WANDB_MODE`.
        models_dir: Parent folder of the run folders.

    Returns:
        The `TrainResult`.

    Raises:
        ValueError: Bad `use`, mismatching datasets, or a `last.pt` from another config or other sites.

    Examples:
        >>> result = train_model(TrainConfig(), train_data, val_data, name="demo", stop_after=1)  # doctest: +SKIP
    """
    if use not in ("best", "last"):
        raise ValueError(f"use must be 'best' or 'last', not {use!r}")
    if cfg.decoder == "rf":
        return fit_random_forest(cfg, train_data, val_data, name=name, device=device, group=group, tags=tags,
                                 resume=resume, num_workers=num_workers, callbacks=callbacks, wandb_mode=wandb_mode,
                                 models_dir=models_dir)
    check_datasets(cfg, train_data, val_data)
    device = device or default_device()
    n_epochs = min(stop_after or cfg.epochs, cfg.epochs)
    name = name or default_run_name(cfg)
    out_dir = models_dir / name
    last_path, best_path = out_dir / "last.pt", out_dir / "checkpoint.pt"
    out_dir.mkdir(parents=True, exist_ok=True)
    data_info = {"site_file": train_data.path.name, "n_train_sites": len(train_data), "n_val_sites": len(val_data)}

    torch.manual_seed(cfg.seed)
    model = GalileoSegmenter(cfg).to(device)
    opt = make_optimizer(model, cfg)
    weight = loss_weights(cfg, train_data)
    weight = None if weight is None else weight.to(device)

    saved = None
    if resume and last_path.exists():
        saved = torch.load(last_path, map_location="cpu", weights_only=True)
        if saved["config"] != asdict(cfg) or saved.get("data", data_info) != data_info:
            raise ValueError(f"{last_path} was trained with another config or other sites; delete {out_dir} or use another name")
        model.load_state_dict(saved["model"], strict=False)
        opt.load_state_dict(saved["optimizer"])
    history = saved["history"] if saved else []
    best = saved["best"] if saved else {"macro_f1": -1.0, "epoch": 0}
    hours_before = saved["gpu_hours"] if saved else 0.0
    wandb_id, url = (saved.get("wandb_id"), saved.get("wandb_url")) if saved else (None, None)
    stopped = saved.get("stopped", "completed") if saved else "completed"
    position = saved.get("schedule_position", float(len(history))) if saved else 0.0  # along the cfg.epochs schedule
    planned = saved.get("planned_epochs", cfg.epochs) if saved else cfg.epochs  # epochs that fit in the time limit
    peak_gb = float("nan")

    if len(history) < n_epochs and stopped != "time_budget":
        logger.info("%s -> %s", f"resuming after epoch {len(history)}" if saved else "training from scratch", out_dir)
        train_dl = DataLoader(train_data, batch_size=cfg.batch_size, shuffle=True, drop_last=len(train_data) > cfg.batch_size,
                              generator=torch.Generator(), num_workers=num_workers, pin_memory=device.type == "cuda")
        val_dl = DataLoader(val_data, batch_size=cfg.batch_size, num_workers=num_workers, pin_memory=device.type == "cuda")
        commit, dirty = git_state()
        run = init_wandb_run(
            project=WANDB_PROJECT, entity=WANDB_ENTITY, name=name, group=group, tags=list(tags), dir=RUNS_DIR,
            id=wandb_id, resume="allow" if wandb_id else None, reinit="finish_previous", mode=wandb_mode,
            config={**asdict(cfg), **data_info, "git_commit": commit, "git_uncommitted_changes": dirty,
                    "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                    "class_weight_values": None if weight is None else dict(zip(CLASS_NAMES, weight.tolist())),
                    **count_parameters(model)},
        )
        wandb_id, url = run.id, run.url
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        start, stopped = time.perf_counter(), "completed" if n_epochs == cfg.epochs else "stop_after"
        try:
            for epoch in range(len(history), n_epochs):
                epoch_start = time.perf_counter()
                torch.manual_seed(cfg.seed + epoch)  # augmentation and dropout of this epoch
                train_dl.generator.manual_seed(cfg.seed + epoch)  # shuffling of this epoch
                rate = schedule_rate(position, epoch, planned, cfg)
                train_loss = train_one_epoch(model, train_dl, opt, cfg, position, device, weight, rate)
                position += rate
                val = evaluate(model, val_dl, device, weight)
                gpu_hours = hours_before + (time.perf_counter() - start) / 3600
                entry = {"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val["loss"],
                         "val_macro_f1": val["macro_f1"], "val_overall_accuracy": val["overall_accuracy"],
                         **{f"lr_{g['name']}": g["lr"] for g in opt.param_groups}, "gpu_hours": gpu_hours,
                         "schedule_position": position}
                entry = {k: v if k == "epoch" else float(v) for k, v in entry.items()}  # plain types: weights_only load
                history.append(entry)

                # Time budget: re-plan the epochs that fit (the schedule is compressed into them); stop if none.
                epoch_hours = (time.perf_counter() - epoch_start) / 3600
                planned = epochs_that_fit(epoch + 1, gpu_hours, epoch_hours, cfg)
                entry["planned_epochs"] = planned
                if cfg.max_train_hours and epoch + 1 == planned < cfg.epochs:
                    stopped = "time_budget"
                if entry["val_macro_f1"] > best["macro_f1"]:
                    best = {"macro_f1": entry["val_macro_f1"], "epoch": epoch + 1, "state": trainable_state(model),
                            "per_class_f1": val["per_class_f1"].tolist()}
                    save_atomic({"config": asdict(cfg), "state_dict": best["state"], "best_epoch": best["epoch"],
                                 "val_macro_f1": best["macro_f1"], "wandb_run": run.path, "data": data_info}, best_path)
                save_atomic({"config": asdict(cfg), "model": trainable_state(model), "optimizer": opt.state_dict(),
                             "history": history, "best": best, "gpu_hours": gpu_hours, "wandb_id": wandb_id,
                             "wandb_url": url, "data": data_info, "stopped": stopped,
                             "schedule_position": position, "planned_epochs": planned}, last_path)
                run.log({**entry, **{f"val_f1/{c}": f for c, f in zip(CLASS_NAMES, val["per_class_f1"])}}, step=epoch + 1)
                logger.info("epoch %d/%d: train loss %.3f, val loss %.3f, val macro F1 %.3f, %.2f GPU-hours",
                            epoch + 1, planned, train_loss, val["loss"], val["macro_f1"], gpu_hours)
                for callback in callbacks:
                    callback(entry)
                if stopped == "time_budget":
                    logger.warning("stopping after epoch %d: the next epoch would exceed max_train_hours=%s",
                                   epoch + 1, cfg.max_train_hours)
                    break
        except BaseException:
            run.finish(exit_code=1)
            raise
        peak_gb = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else float("nan")
        run.summary.update({"best_val_macro_f1": best["macro_f1"], "best_epoch": best["epoch"], "stopped": stopped,
                            "gpu_hours": history[-1]["gpu_hours"], "peak_gpu_mem_gb": peak_gb, "checkpoint": str(best_path)})
        run.finish()
    else:
        logger.info("%d of %d epochs already trained (%s), loading %s without training", len(history), cfg.epochs, stopped, out_dir)

    if use == "best":
        model.load_state_dict(best["state"], strict=False)
        epoch, macro_f1, checkpoint = best["epoch"], best["macro_f1"], best_path
    else:  # the model already holds the latest epoch (trained here or loaded from last.pt)
        epoch, macro_f1, checkpoint = history[-1]["epoch"], history[-1]["val_macro_f1"], last_path
    return TrainResult(epoch=epoch, macro_f1=macro_f1, best_epoch=best["epoch"], best_macro_f1=best["macro_f1"],
                       epochs_trained=len(history), gpu_hours=history[-1]["gpu_hours"], peak_gpu_mem_gb=peak_gb,
                       stopped=stopped, history=pd.DataFrame(history), checkpoint=checkpoint, wandb_url=url, model=model)


# ---------------- random forest decoder ----------------
def forest_training_pixels(model: GalileoSegmenter, loader: DataLoader, cfg: TrainConfig, n_labelled: int,
                           device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel embeddings and classes of a random sample of about `cfg.rf_max_pixels` labelled training cells.

    Every labelled cell is kept with probability `rf_max_pixels / n_labelled` (all of them if there are fewer),
    so the sample keeps the class frequencies of the training sites, as Ball et al.'s per-class subsampling does.

    Args:
        model: Segmenter with a frozen encoder, on `device`.
        loader: Training batches.
        cfg: Run config (`rf_max_pixels`, `seed`).
        n_labelled: Labelled cells of the training sites.
        device: Device of the model.

    Returns:
        Embeddings `(N, D)` float32 and classes `(N,)` (0-6).

    Examples:
        >>> x, y = forest_training_pixels(model, train_dl, cfg, n_labelled=10_000, device=device)  # doctest: +SKIP
    """
    model.eval()
    keep_prob = min(1.0, cfg.rf_max_pixels / max(n_labelled, 1))
    rng = np.random.default_rng(cfg.seed)
    xs, ys = [], []
    for batch in loader:
        with torch.autocast(device.type, dtype=torch.bfloat16):
            emb = model.labelled_embeddings(to_device(batch, device)).float().cpu()
        x = rearrange(emb, "b d h w -> (b h w) d").numpy()
        y = batch["target"].flatten().numpy()
        keep = (y >= 0) & (rng.random(len(y)) < keep_prob)
        xs.append(x[keep])
        ys.append(y[keep])
    return np.concatenate(xs), np.concatenate(ys)


def make_forest(cfg: TrainConfig) -> RandomForestClassifier:
    """The run's unfitted random forest (scikit-learn; all CPU cores of the job).

    Settings follow Ball et al. 2026 (trentino-trees `tune_random_forest.py`, grid: 32-128 trees, depth 20/40/None,
    `max_features` sqrt/None, `min_samples_leaf` 1/2/5, `class_weight` None/balanced); `class_weight` follows
    `cfg.class_weights` like the loss weights of the other decoders.

    Examples:
        >>> make_forest(TrainConfig(decoder="rf", finetune="frozen")).class_weight
        'balanced'
    """
    return RandomForestClassifier(
        n_estimators=cfg.rf_trees, max_depth=cfg.rf_max_depth, min_samples_leaf=cfg.rf_min_samples_leaf,
        max_features=None if cfg.rf_max_features == "none" else cfg.rf_max_features,
        class_weight="balanced" if cfg.class_weights == "balanced" else None, n_jobs=-1, random_state=cfg.seed,
    )


def fit_random_forest(cfg: TrainConfig, train_data: GeowikiGalileoDataset, val_data: GeowikiGalileoDataset,
                      name: str | None = None, device: torch.device | None = None, group: str | None = None,
                      tags: Sequence[str] = (), resume: bool = True, num_workers: int = 0,
                      callbacks: Sequence[Callable[[dict], None]] = (), wandb_mode: str | None = None,
                      models_dir: Path = MODELS_DIR) -> TrainResult:
    """Fit the random forest decoder on frozen Galileo embeddings and score the validation sites (`train_model`).

    Side effects: writes `forest.joblib`, `checkpoint.pt` and `last.pt` to `<models_dir>/<name>/` and logs to
    W&B and the package logger. A finished run with the same config and sites is loaded without fitting.

    Args:
        As in `train_model` (`cfg.decoder` must be `"rf"`).

    Returns:
        The `TrainResult`, with one "epoch" (`train_loss` NaN) and the model with its forest.

    Raises:
        ValueError: Mismatching datasets, or a saved run with another config or other sites.

    Examples:
        >>> result = train_model(TrainConfig(decoder="rf", finetune="frozen"), train_data, val_data)  # doctest: +SKIP
    """
    check_datasets(cfg, train_data, val_data)
    device = device or default_device()
    name = name or default_run_name(cfg)
    out_dir = models_dir / name
    last_path, best_path, forest_path = out_dir / "last.pt", out_dir / "checkpoint.pt", out_dir / FOREST_FILE
    out_dir.mkdir(parents=True, exist_ok=True)
    data_info = {"site_file": train_data.path.name, "n_train_sites": len(train_data), "n_val_sites": len(val_data)}
    torch.manual_seed(cfg.seed)
    model = GalileoSegmenter(cfg).to(device)
    peak_gb = float("nan")

    if resume and last_path.exists() and forest_path.exists():
        saved = torch.load(last_path, map_location="cpu", weights_only=True)
        if saved["config"] != asdict(cfg) or saved.get("data", data_info) != data_info:
            raise ValueError(f"{last_path} was fitted with another config or other sites; delete {out_dir} or use another name")
        logger.info("random forest already fitted, loading %s", out_dir)
        model.head.forest = joblib.load(forest_path)
        history, url = saved["history"], saved.get("wandb_url")
    else:
        logger.info("fitting a random forest decoder -> %s", out_dir)
        pin = device.type == "cuda"
        train_dl = DataLoader(train_data, batch_size=cfg.batch_size, num_workers=num_workers, pin_memory=pin)
        val_dl = DataLoader(val_data, batch_size=cfg.batch_size, num_workers=num_workers, pin_memory=pin)
        commit, dirty = git_state()
        run = init_wandb_run(
            project=WANDB_PROJECT, entity=WANDB_ENTITY, name=name, group=group, tags=list(tags), dir=RUNS_DIR,
            reinit="finish_previous", mode=wandb_mode,
            config={**asdict(cfg), **data_info, "git_commit": commit, "git_uncommitted_changes": dirty,
                    "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                    **count_parameters(model)},
        )
        url = run.url
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        try:
            n_labelled = int((train_data.inner_labels() > 0).sum())
            x, y = forest_training_pixels(model, train_dl, cfg, n_labelled, device)
            logger.info("fitting %d trees on %d pixels x %d features", cfg.rf_trees, *x.shape)
            model.head.forest = make_forest(cfg).fit(x, y)
            weight = loss_weights(cfg, train_data)
            val = evaluate(model, val_dl, device, weight)
            gpu_hours = (time.perf_counter() - start) / 3600
            entry = {"epoch": 1, "train_loss": float("nan"), "val_loss": val["loss"], "val_macro_f1": val["macro_f1"],
                     "val_overall_accuracy": val["overall_accuracy"], "gpu_hours": gpu_hours, "n_train_pixels": len(y)}
            entry = {k: v if k == "epoch" else float(v) for k, v in entry.items()}
            history = [entry]
            joblib.dump(model.head.forest, forest_path.with_suffix(".tmp"))
            forest_path.with_suffix(".tmp").replace(forest_path)
            save_atomic({"config": asdict(cfg), "state_dict": trainable_state(model), "best_epoch": 1,
                         "val_macro_f1": entry["val_macro_f1"], "wandb_run": run.path, "data": data_info}, best_path)
            save_atomic({"config": asdict(cfg), "model": trainable_state(model), "history": history,
                         "best": {"macro_f1": entry["val_macro_f1"], "epoch": 1, "per_class_f1": val["per_class_f1"].tolist()},
                         "gpu_hours": gpu_hours, "wandb_url": url, "data": data_info, "stopped": "completed"}, last_path)
            run.log({**entry, **{f"val_f1/{c}": f for c, f in zip(CLASS_NAMES, val["per_class_f1"])}}, step=1)
            logger.info("random forest: val macro F1 %.3f, %.2f GPU-hours", entry["val_macro_f1"], gpu_hours)
            for callback in callbacks:
                callback(entry)
        except BaseException:
            run.finish(exit_code=1)
            raise
        peak_gb = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else float("nan")
        run.summary.update({"best_val_macro_f1": history[0]["val_macro_f1"], "best_epoch": 1, "stopped": "completed",
                            "gpu_hours": history[0]["gpu_hours"], "peak_gpu_mem_gb": peak_gb, "checkpoint": str(best_path)})
        run.finish()

    f1 = history[0]["val_macro_f1"]
    return TrainResult(epoch=1, macro_f1=f1, best_epoch=1, best_macro_f1=f1, epochs_trained=1,
                       gpu_hours=history[0]["gpu_hours"], peak_gpu_mem_gb=peak_gb, stopped="completed",
                       history=pd.DataFrame(history), checkpoint=best_path, wandb_url=url, model=model.eval())
