"""Tests of the training package: things that would silently corrupt a run or break part of the search space."""

from pathlib import Path

import h5py
import numpy as np
import optuna
import pandas as pd
import pytest
import torch

from tomer_peled_mgi_thesis.training.config import MODALITIES, OPTIONS, TrainConfig, parse_overrides
from tomer_peled_mgi_thesis.training.dataset import SPATIAL_KEYS, dihedral, inner_labels
from tomer_peled_mgi_thesis.training.decoders import build_head
from tomer_peled_mgi_thesis.training.experiments import rq2a_configs, rq2b_configs
from tomer_peled_mgi_thesis.training.finetune import (
    balanced_class_weights, epochs_that_fit, schedule_rate, set_learning_rates,
)
from tomer_peled_mgi_thesis.training.tuning import suggest_config


SMALL_DECODERS = {"unet_channels": (16, 8, 8, 4), "upernet_channels": 8, "mlp_hidden": (8,)}


def fitted_forest_head(dim: int, n_classes: int = 7):
    """A random forest head fitted on random embeddings of every class but the last."""
    from sklearn.ensemble import RandomForestClassifier

    rng = np.random.default_rng(0)
    head = build_head(TrainConfig(decoder="rf", finetune="frozen"), dim=dim, n_classes=n_classes)
    head.forest = RandomForestClassifier(n_estimators=3, random_state=0).fit(rng.normal(size=(60, dim)), np.arange(60) % (n_classes - 1))
    return head


@pytest.mark.parametrize("decoder", OPTIONS["decoder"])
@pytest.mark.parametrize("patch_size", OPTIONS["patch_size"])
def test_every_head_returns_window_logits(decoder: str, patch_size: int) -> None:
    """Every decoder x patch size maps the token grid to logits for every window pixel."""
    grid = 24 // patch_size
    cfg = TrainConfig(decoder=decoder, patch_size=patch_size, finetune="frozen", **SMALL_DECODERS)
    head = fitted_forest_head(16) if decoder == "rf" else build_head(cfg, dim=16, n_classes=7)

    logits = head([torch.randn(2, 16, grid, grid) for _ in range(4)], out_size=(24, 24))

    assert logits.shape == (2, 7, 24, 24)
    assert torch.isfinite(logits).all()


def test_forest_gives_unseen_classes_a_small_probability() -> None:
    """A class missing from the forest's training pixels gets log(1e-6), so losses stay finite and it is never argmax."""
    logits = fitted_forest_head(4)([torch.randn(1, 4, 3, 3)] * 4, out_size=(6, 6))

    assert torch.allclose(logits[:, 6], torch.tensor(np.log(1e-6), dtype=logits.dtype))
    assert (logits.argmax(1) < 6).all()


def test_pyramid_neck_scales_like_terratorch() -> None:
    """The ViT neck gives the 4x, 2x, 1x and 1/2x maps with D/4, D/2, D and D channels (Escofet et al.'s U-Net input)."""
    from tomer_peled_mgi_thesis.training.decoders import LearnedInterpolateToPyramidal

    out = LearnedInterpolateToPyramidal([32] * 4)([torch.randn(1, 32, 6, 6)] * 4)

    assert [tuple(x.shape[1:]) for x in out] == [(8, 24, 24), (16, 12, 12), (32, 6, 6), (32, 3, 3)]


def test_random_forest_needs_a_frozen_encoder() -> None:
    """The forest has no gradients, so a LoRA or full fine-tuning run with it is refused."""
    with pytest.raises(ValueError, match="frozen"):
        TrainConfig(decoder="rf", finetune="lora")


@pytest.mark.parametrize("k", range(8))
def test_augmentation_keeps_inputs_and_target_aligned(k: int) -> None:
    """A flip/rotation moves the inputs, masks and target together, so each pixel keeps its label."""
    pixel_id = torch.arange(16.0).reshape(4, 4)
    sample = {key: pixel_id.clone() for key in SPATIAL_KEYS}
    sample["s_t_x"] = pixel_id[:, :, None, None].expand(4, 4, 3, 2).clone()  # (H, W, T, C)
    sample["t_x"] = torch.ones(3, 6)  # not spatial: unchanged

    out = dihedral(sample, k)

    for key in SPATIAL_KEYS:
        assert torch.equal(out[key][..., 0, 0] if key == "s_t_x" else out[key], out["target"])
    assert torch.equal(out["t_x"], sample["t_x"])
    assert torch.equal(sample["target"], pixel_id)  # input sample unchanged


def test_inner_labels_follow_the_given_row_order(tmp_path: Path) -> None:
    """Rows in any order return their own label blocks (h5py itself needs ascending indices)."""
    path = tmp_path / "sites.h5"
    labels = np.arange(4, dtype=np.uint8)[:, None, None] * np.ones((1, 6, 6), np.uint8)  # site r is all r
    with h5py.File(path, "w") as h5:
        h5.attrs["window_px"], h5.attrs["context_px"] = 6, 1
        h5["labels/class"] = labels

    blocks = inner_labels(path, np.array([3, 0, 2]))

    assert blocks.shape == (3, 4, 4)
    assert blocks[:, 0, 0].tolist() == [3, 0, 2]


def test_learning_rate_schedule_per_group() -> None:
    """Each group warms up linearly to its own peak, then decays by cosine to min_lr at the last epoch."""
    params = [torch.zeros(1, requires_grad=True) for _ in range(2)]
    opt = torch.optim.AdamW([{"params": [params[0]], "max_lr": 1e-3}, {"params": [params[1]], "max_lr": 1e-4}])
    cfg = TrainConfig(epochs=20, warmup_fraction=0.1, min_lr=1e-6)

    lrs = {}
    for epoch in (1, 2, 20):
        set_learning_rates(opt, epoch, cfg)
        lrs[epoch] = [g["lr"] for g in opt.param_groups]

    assert lrs[1] == pytest.approx([5e-4, 5e-5])  # halfway through 2 warmup epochs
    assert lrs[2] == pytest.approx([1e-3, 1e-4])  # peak
    assert lrs[20] == pytest.approx([1e-6, 1e-6])


def test_balanced_weights_give_every_class_the_same_total_weight() -> None:
    """With n / (K n_c) weights, each present class contributes equally to the loss; Not sure is ignored."""
    labels = np.array([1] * 60 + [2] * 30 + [3] * 10 + [0] * 50)

    weights = balanced_class_weights(labels, n_classes=4)
    counts = np.bincount(labels[labels > 0] - 1, minlength=4)

    assert (weights * counts)[:3] == pytest.approx([25.0, 25.0, 25.0])
    assert weights[3] == 0.0


def test_overrides_convert_types() -> None:
    """Command-line overrides become the field types, so a config from Slurm equals one built in Python."""
    cfg = parse_overrides(TrainConfig(), ["patch_size=8", "decoder_lr=3e-4", "augment=false", "modalities=S2,S1",
                                          "max_train_hours=none"])

    assert cfg == TrainConfig(patch_size=8, decoder_lr=3e-4, augment=False, modalities=("S2", "S1"))


def test_research_question_configs() -> None:
    """RQ2a adds modalities in the proposal's order; RQ2b covers the four S1/S2 temporal combinations."""
    base = TrainConfig(patch_size=8, decoder="linear")

    rq2a = list(rq2a_configs(base).values())
    rq2b = list(rq2b_configs(base).values())

    assert [c.modalities for c in rq2a] == [MODALITIES[: k + 1] for k in range(len(MODALITIES))]
    assert {(c.s1_temporal, c.s2_temporal) for c in rq2b} == {(a, b) for a in ("monthly", "yearly") for b in ("monthly", "yearly")}
    assert all(c.patch_size == 8 and c.decoder == "linear" for c in rq2a + rq2b)


def test_frozen_trial_keeps_the_base_encoder_learning_rate() -> None:
    """A frozen encoder does not train, so its trial draws no encoder learning rate."""
    params = {"model_size": "base", "patch_size": 2, "decoder": "upernet", "finetune": "frozen", "decoder_lr": 5e-3}

    cfg = suggest_config(optuna.trial.FixedTrial(params), TrainConfig(encoder_lr=1e-5, epochs=7))

    assert (cfg.model_size, cfg.patch_size, cfg.decoder, cfg.finetune) == ("base", 2, "upernet", "frozen")
    assert (cfg.decoder_lr, cfg.encoder_lr, cfg.epochs) == (5e-3, 1e-5, 7)


def test_tuning_needs_a_time_limit() -> None:
    """Every tuning trial must have a training-time limit (proposal 4.4); a study without one fails before training."""
    from tomer_peled_mgi_thesis.training.tuning import make_objective

    with pytest.raises(ValueError, match="max_train_hours"):
        make_objective(TrainConfig(), train_data=None, val_data=None, study_name="s")


@pytest.mark.parametrize("epochs_fitting", [1, 3, 6, 20])
def test_time_limited_schedule_still_ends_at_min_lr(epochs_fitting: int) -> None:
    """With a time limit, the schedule is compressed into the epochs that fit and still decays to min_lr at the end."""
    cfg = TrainConfig(epochs=20, max_train_hours=float(epochs_fitting), decoder_lr=1e-3, min_lr=1e-6)
    opt = torch.optim.SGD([{"params": [torch.zeros(1, requires_grad=True)], "max_lr": cfg.decoder_lr}], lr=0)
    position, planned, done = 0.0, cfg.epochs, 0
    while done < planned:
        position += schedule_rate(position, done, planned, cfg)
        done += 1
        planned = epochs_that_fit(done, hours_used=float(done), epoch_hours=1.0, cfg=cfg)  # every epoch takes 1 h

    set_learning_rates(opt, position, cfg)

    assert done == epochs_fitting
    if epochs_fitting > 1:  # one epoch only: the run ends during warmup, nothing to compress into
        assert position == pytest.approx(cfg.epochs)
        assert opt.param_groups[0]["lr"] == pytest.approx(cfg.min_lr)


class FakeInit:
    """Stands in for `wandb.init`: fails the first `failures` online calls with a W&B server error."""

    def __init__(self, failures: int):
        self.failures, self.modes = failures, []

    def __call__(self, mode=None, **kwargs):
        import wandb

        self.modes.append(mode)
        if mode != "offline" and len(self.modes) <= self.failures:
            raise wandb.errors.CommError("Timed out while retrying: HTTP 500")
        return mode


@pytest.mark.parametrize(("failures", "modes"), [(0, [None]), (2, [None, None, None]),
                                                 (3, [None, None, None, "offline"])])
def test_wandb_outage_retries_then_logs_offline(monkeypatch, failures: int, modes: list) -> None:
    from tomer_peled_mgi_thesis.training.finetune import init_wandb_run

    monkeypatch.delenv("WANDB_MODE", raising=False)
    init = FakeInit(failures)
    result = init_wandb_run(init=init, retry_seconds=0, project="demo")
    assert init.modes == modes and result == modes[-1]


def test_offline_wandb_is_started_once_without_retries() -> None:
    from tomer_peled_mgi_thesis.training.finetune import init_wandb_run

    init = FakeInit(failures=0)
    init_wandb_run(mode="offline", init=init, retry_seconds=0)
    assert init.modes == ["offline"]


def design_table() -> pd.DataFrame:
    return pd.DataFrame({"model_size": ["base", "nano", "tiny"], "patch_size": [2, 8, 4],
                         "decoder": ["upernet", "mlp", "linear"], "finetune": ["full", "frozen", "lora"],
                         "decoder_lr": [1e-3, 2e-3, 3e-4], "encoder_lr": [1e-5, np.nan, 3e-6]})


def test_start_design_is_queued_once_and_run_first(tmp_path) -> None:
    """Queued rows run first and in order; queueing again (another worker job) adds nothing."""
    from tomer_peled_mgi_thesis.training.tuning import enqueue_design, load_study

    journal = tmp_path / "s.journal"
    study = load_study("s", storage_path=journal, sampler_seed=0)
    lock = tmp_path / "s.journal.design"
    assert enqueue_design(study, design_table(), lock) == 3
    assert enqueue_design(load_study("s", storage_path=journal), design_table(), lock) == 0
    study.optimize(lambda t: suggest_config(t, TrainConfig()).decoder_lr, n_trials=4)
    trials = study.get_trials()
    assert [t.params["model_size"] for t in trials[:3]] == ["base", "nano", "tiny"]
    assert [t.user_attrs.get("design_row") for t in trials] == [0, 1, 2, None]
    assert "encoder_lr" not in trials[1].params and trials[0].params["encoder_lr"] == 1e-5
    assert not (tmp_path / "s.journal.design.lock").exists()


def test_design_outside_the_search_space_is_refused(tmp_path) -> None:
    from tomer_peled_mgi_thesis.training.tuning import enqueue_design, load_study

    bad = design_table().assign(decoder=["upernet", "rf", "linear"])
    study = load_study("s", storage_path=tmp_path / "s.journal", sampler_seed=0)
    with pytest.raises(ValueError, match="decoder"):
        enqueue_design(study, bad, tmp_path / "lock")
    assert not study.get_trials()


def test_interrupted_trial_is_queued_again_and_resumes_under_its_name(tmp_path, monkeypatch) -> None:
    """A worker dies mid-trial: after STALE_HOURS without a heartbeat the trial is failed and re-run as the same run."""
    from types import SimpleNamespace

    from tomer_peled_mgi_thesis.training import tuning

    names = []

    def fake_train(cfg, *args, name, callbacks=(), **kwargs):
        names.append(name)
        for cb in callbacks:
            cb({"epoch": 1})
        return SimpleNamespace(stopped="completed", gpu_hours=0.1, best_epoch=1, epochs_trained=1,
                               peak_gpu_mem_gb=1.0, wandb_url=None, best_macro_f1=0.5)

    monkeypatch.setattr(tuning, "train_model", fake_train)
    study = tuning.load_study("s", storage_path=tmp_path / "s.journal", sampler_seed=0)
    objective = tuning.make_objective(TrainConfig(max_train_hours=1.0), None, None, "s", models_dir=tmp_path)
    lock = tmp_path / "s.journal.queue"

    dead = study.ask()  # the dead worker's trial: parameters drawn, heartbeat set, then nothing
    tuning.suggest_config(dead, TrainConfig())
    dead.set_user_attr("run_name", "s-trial000")
    dead.set_user_attr("heartbeat", 1000.0)
    live = study.ask()
    live.set_user_attr("heartbeat", 1000.0 + 5 * 3600)  # another worker, alive

    assert tuning.recover_stale_trials(study, lock, now=1000.0 + 6.5 * 3600) == [0]
    assert tuning.recover_stale_trials(study, lock, now=1000.0 + 6.5 * 3600) == []  # done once
    assert study.trials[0].state == optuna.trial.TrialState.FAIL
    assert study.trials[1].state == optuna.trial.TrialState.RUNNING
    status = tuning.study_status(study, now=1000.0 + 6.5 * 3600)
    assert "Queued: 1" in status and "trial   1" in status

    study.optimize(objective, n_trials=1)
    resumed = study.trials[2]
    assert names == ["s-trial000"] and resumed.params == study.trials[0].params
    assert resumed.user_attrs["recovered_from"] == 0 and resumed.user_attrs["epochs_done"] == 1
