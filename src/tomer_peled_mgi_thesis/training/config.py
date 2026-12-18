"""One training run as a frozen dataclass, the options it allows, and where models and weights live.

`TrainConfig` fully describes one run: it is the W&B run config, it is stored in every checkpoint, and a
resumed run must have the same config. The defaults are the settings of notebook 3.01 (Tiny, LoRA, patch 4,
U-Net head, class-balanced cross-entropy); the U-Net itself is now the one of Escofet et al. 2025 (`decoders`).
"""

import dataclasses
import os
import typing
from dataclasses import dataclass

import torch

from tomer_peled_mgi_thesis.config import EXTERNAL_DATA_DIR, RUNS_DIR

GALILEO_DIR = EXTERNAL_DATA_DIR / "galileo"  # models/<size>/{config.json, encoder.pt}, config/normalization.json
MODELS_DIR = RUNS_DIR / "models"  # one folder per run: last.pt (every epoch) and checkpoint.pt (best epoch)
TUNING_DIR = RUNS_DIR / "tuning"  # one Optuna journal per study

# W&B team and project; WANDB_ENTITY / WANDB_PROJECT in .env override them, WANDB_MODE=offline keeps runs local.
WANDB_ENTITY = os.environ.get("WANDB_ENTITY", "tomer-a-peled")
WANDB_PROJECT = os.environ.get("WANDB_PROJECT", "Tomer Thesis")

# Galileo inputs in the order of research question 2a: S2 baseline, then S1, DEM, coordinates, TerraClimate, ERA5,
# VIIRS and LandScan (proposal, section "Assessing Different Modalities").
MODALITIES = ("S2", "S1", "SRTM", "location", "TC", "ERA5", "VIIRS", "LS")

# Allowed values of the categorical settings. `mlp` and `rf` (Ball et al. 2026) are extra decoders beside the
# proposal's linear, U-Net and UPerNet; `tuning.TUNED_DECODERS` is the decoder search space.
OPTIONS = {
    "model_size": ("nano", "tiny", "base"),
    "patch_size": (2, 4, 8),
    "decoder": ("linear", "mlp", "rf", "unet", "upernet"),
    "finetune": ("frozen", "lora", "full"),
    "class_weights": ("none", "balanced"),
    "s1_temporal": ("monthly", "yearly"),
    "s2_temporal": ("monthly", "yearly"),
}

# Settings that change the loader's samples: a dataset can only be reused by runs that agree on these.
INPUT_FIELDS = ("modalities", "s1_temporal", "s2_temporal", "timesteps")


@dataclass(frozen=True)
class TrainConfig:
    """Every setting of one training run (see the parameter table in notebook 3.03).

    Raises:
        ValueError: An option outside `OPTIONS`, an unknown modality, more than 24 time steps, or the random
            forest decoder with a trained encoder (it has no gradients).

    Examples:
        >>> TrainConfig().patch_size, TrainConfig(decoder="linear").decoder
        (4, 'linear')
        >>> TrainConfig(patch_size=3)
        Traceback (most recent call last):
        ...
        ValueError: patch_size=3 is not one of (2, 4, 8)
    """

    # model
    model_size: str = "tiny"
    patch_size: int = 4
    decoder: str = "unet"
    finetune: str = "lora"
    encoder_lr: float = 1e-4
    decoder_lr: float = 1e-3
    class_weights: str = "balanced"
    # inputs
    modalities: tuple[str, ...] = MODALITIES
    s1_temporal: str = "monthly"
    s2_temporal: str = "monthly"
    timesteps: int = 24
    # optimisation (Galileo fine-tuning schedule)
    epochs: int = 20
    batch_size: int = 8
    effective_batch_size: int = 32
    weight_decay: float = 0.01
    warmup_fraction: float = 0.1
    min_lr: float = 1e-6
    grad_clip: float = 1.0
    augment: bool = True
    max_train_hours: float | None = None  # stop before an epoch would exceed this (hyperparameter tuning)
    # decoders (Escofet et al. 2025 via TerraTorch; Ball et al. 2026 via trentino-trees) and LoRA
    unet_channels: tuple[int, ...] = (512, 256, 128, 64)  # U-Net blocks, coarse -> fine
    upernet_channels: int = 256
    mlp_hidden: tuple[int, ...] = (64,)  # hidden layer widths of the per-pixel MLP
    rf_trees: int = 128
    rf_max_depth: int | None = None
    rf_min_samples_leaf: int = 1
    rf_max_features: str = "sqrt"
    rf_max_pixels: int = 500_000  # training pixels sampled for the forest (memory and fitting time)
    lora_r: int = 16  # Escofet et al. 2025 (peft-geofm configs): rank 16, alpha 16, peft's default dropout 0
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    seed: int = 42

    def __post_init__(self) -> None:
        for key, allowed in OPTIONS.items():
            if getattr(self, key) not in allowed:
                raise ValueError(f"{key}={getattr(self, key)!r} is not one of {allowed}")
        unknown = set(self.modalities) - set(MODALITIES)
        if unknown or not self.modalities:
            raise ValueError(f"modalities must be a non-empty subset of {MODALITIES}, got {self.modalities}")
        if not 1 <= self.timesteps <= 24:  # Galileo's maximum sequence length
            raise ValueError(f"timesteps must be 1-24, got {self.timesteps}")
        if self.decoder == "rf" and self.finetune != "frozen":
            raise ValueError("the random forest decoder has no gradients: use finetune='frozen'")


def config_from_dict(values: dict) -> TrainConfig:
    """Rebuild a `TrainConfig` from a dict, such as one stored in a checkpoint or a JSON file.

    Lists become tuples (`modalities`, `unet_channels`, `mlp_hidden`). Keys missing from `values` keep their
    defaults, so checkpoints written before a setting was added still load. `decoder_channels` (the width of the
    earlier U-Net / UPerNet heads, before the Escofet et al. decoders) is dropped: those heads no longer exist.

    Args:
        values: Field name -> value.

    Returns:
        The config.

    Raises:
        TypeError: A key that is not a `TrainConfig` field.

    Examples:
        >>> config_from_dict({"patch_size": 8, "modalities": ["S2", "S1"]}).modalities
        ('S2', 'S1')
    """
    return TrainConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in values.items() if k != "decoder_channels"})


def parse_overrides(base: TrainConfig, overrides: list[str]) -> TrainConfig:
    """Apply command-line `key=value` overrides to a config, converting each value to the field's type.

    Tuples (`modalities`, `unet_channels`, `mlp_hidden`) are comma-separated; booleans accept true/false/1/0;
    `none` sets an optional field to None.

    Args:
        base: Config to start from.
        overrides: Strings such as `"patch_size=8"` or `"modalities=S2,S1"`.

    Returns:
        A new config; `base` is unchanged.

    Raises:
        ValueError: A string without `=` or an unknown field.

    Examples:
        >>> cfg = parse_overrides(TrainConfig(), ["patch_size=8", "modalities=S2,S1", "max_train_hours=2.5", "mlp_hidden=32,16"])
        >>> cfg.patch_size, cfg.modalities, cfg.max_train_hours, cfg.mlp_hidden
        (8, ('S2', 'S1'), 2.5, (32, 16))
    """
    hints = typing.get_type_hints(TrainConfig)
    changes = {}
    for item in overrides:
        key, sep, raw = item.partition("=")
        if not sep or key not in hints:
            raise ValueError(f"expected <field>=<value> with a TrainConfig field, got {item!r}")
        kind = hints[key]
        if raw.lower() == "none" and type(None) in typing.get_args(kind):
            changes[key] = None
        elif typing.get_origin(kind) is tuple:
            item_type = typing.get_args(kind)[0]
            changes[key] = tuple(item_type(m.strip()) for m in raw.split(",") if m.strip())
        elif kind is bool:
            changes[key] = raw.lower() in ("1", "true", "yes")
        else:
            scalar = next(t for t in (int, float, str) if t is kind or t in typing.get_args(kind))
            changes[key] = scalar(raw)
    return dataclasses.replace(base, **changes)


def default_run_name(cfg: TrainConfig) -> str:
    """Readable run name from the settings that matter most; also the checkpoint folder name.

    Args:
        cfg: The run's config.

    Returns:
        E.g. `tiny-lora-p4-unet-balanced`, with the input settings added when they are not the defaults.

    Examples:
        >>> default_run_name(TrainConfig())
        'tiny-lora-p4-unet-balanced'
        >>> default_run_name(TrainConfig(modalities=("S2",), s2_temporal="yearly"))
        'tiny-lora-p4-unet-balanced-S2-s2yearly'
    """
    name = f"{cfg.model_size}-{cfg.finetune}-p{cfg.patch_size}-{cfg.decoder}-{cfg.class_weights}"
    if cfg.modalities != MODALITIES:
        name += "-" + "+".join(cfg.modalities)
    for key in ("s1_temporal", "s2_temporal"):
        if getattr(cfg, key) != "monthly":
            name += f"-{key[:2]}{getattr(cfg, key)}"
    return name


def default_device() -> torch.device:
    """The first CUDA GPU if there is one (Anunna's GPU jobs), else the CPU (demonstrations on the laptop).

    Returns:
        A torch device.

    Examples:
        >>> default_device().type in ("cuda", "cpu")
        True
    """
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
