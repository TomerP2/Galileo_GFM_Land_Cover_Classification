"""GalileoSegmenter: pretrained Galileo encoder + segmentation head, with the fine-tuning mode applied.

Fine-tuning modes (`TrainConfig.finetune`):

- `frozen`: the encoder is kept in eval mode (no drop path) without gradients; only the head trains.
- `lora`: peft LoRA adapters (rank 16, alpha 16, no dropout) on the attention query and value projections and both
  feed-forward layers of every block, as Escofet et al. 2025 (IBM/peft-geofm `configs/peft/*/lora.yaml`); only
  those adapters and the head train.
- `full`: every encoder weight trains, with the encoder learning rate.

Only the trained tensors are checkpointed (`trainable_state`); the frozen pretrained weights are reloaded from
`data/external/galileo` when a checkpoint is rebuilt (`load_trained_model`). A random forest decoder is saved
beside the checkpoint as `forest.joblib` (`FOREST_FILE`).
"""

from pathlib import Path

import joblib
import torch
import torch.nn as nn
from peft import LoraConfig, inject_adapter_in_model

from tomer_peled_mgi_thesis.classes import CLASS_NAMES
from tomer_peled_mgi_thesis.targets.grid import CONTEXT_PX, WINDOW_PX
from tomer_peled_mgi_thesis.training.config import GALILEO_DIR, TrainConfig, config_from_dict
from tomer_peled_mgi_thesis.training.dataset import INPUT_KEYS
from tomer_peled_mgi_thesis.training.decoders import build_head, pixel_embeddings
from tomer_peled_mgi_thesis.training.encoder import LevelEncoder, load_level_encoder

N_CLASSES = len(CLASS_NAMES)
FOREST_FILE = "forest.joblib"  # fitted random forest decoder, in the run folder
LORA_TARGETS = r".*\.(attn\.(q|v)|mlp\.(fc1|fc2))"  # Escofet et al. 2025: Q, V and the feed-forward layers (single_file_galileo Attention, Mlp)


def apply_finetune_mode(encoder: LevelEncoder, cfg: TrainConfig) -> nn.Module:
    """Set which encoder weights train: none (`frozen`), LoRA adapters only (`lora`) or all (`full`).

    Side effect: changes `requires_grad` of the encoder's parameters (and, for LoRA, injects adapter layers into
    it in place).

    Args:
        encoder: Pretrained encoder (`load_level_encoder`).
        cfg: Run config (`finetune`, `lora_r`, `lora_alpha`, `lora_dropout`).

    Returns:
        The encoder, with adapters for `lora`.

    Examples:
        >>> enc = apply_finetune_mode(load_level_encoder("nano"), TrainConfig(finetune="frozen"))  # doctest: +SKIP
        >>> any(p.requires_grad for p in enc.parameters())  # doctest: +SKIP
        False
    """
    if cfg.finetune == "frozen":
        encoder.requires_grad_(False)
    elif cfg.finetune == "lora":
        lora = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout, target_modules=LORA_TARGETS)
        encoder = inject_adapter_in_model(lora, encoder)
        for name, p in encoder.named_parameters():
            p.requires_grad = "lora_" in name
    else:  # full
        encoder.requires_grad_(True)
    return encoder


class GalileoSegmenter(nn.Module):
    """Galileo encoder + head; returns logits for the labelled block, `(B, n_classes, 10, 10)`.

    The forward pass takes a batch dict with the keys of `dataset.INPUT_KEYS` (extra keys such as `target` are
    ignored), runs `LevelEncoder.forward_levels`, the head over the whole window, and crops the logits to the
    labelled block in the window centre.

    Args:
        cfg: Run config (model size, patch size, decoder, fine-tuning).
        n_classes: Output classes (the 7 merged classes).
        galileo_dir: Folder with the pretrained weights.
        window_px, context_px: Window side and unlabelled ring (site file layout, `targets.grid`).

    Examples:
        >>> model = GalileoSegmenter(TrainConfig(model_size="nano", patch_size=8))  # doctest: +SKIP
        >>> model(batch).shape  # doctest: +SKIP
        torch.Size([8, 7, 10, 10])
    """

    def __init__(self, cfg: TrainConfig, n_classes: int = N_CLASSES, galileo_dir: Path = GALILEO_DIR,
                 window_px: int = WINDOW_PX, context_px: int = CONTEXT_PX):
        super().__init__()
        self.cfg = cfg
        self.window_px, self.context_px = window_px, context_px
        encoder = load_level_encoder(cfg.model_size, galileo_dir)
        self.head = build_head(cfg, encoder.embedding_size, n_classes)
        self.encoder = apply_finetune_mode(encoder, cfg)

    def train(self, mode: bool = True) -> "GalileoSegmenter":
        super().train(mode)
        if self.cfg.finetune == "frozen":
            self.encoder.eval()  # no drop path in a frozen encoder
        return self

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        args = [batch[k] for k in INPUT_KEYS]
        with torch.set_grad_enabled(self.cfg.finetune != "frozen" and torch.is_grad_enabled()):
            levels = self.encoder.forward_levels(*args, patch_size=self.cfg.patch_size)
        logits = self.head(levels, out_size=(self.window_px, self.window_px))
        c, n = self.context_px, self.window_px - 2 * self.context_px
        return logits[..., c : c + n, c : c + n]

    @torch.no_grad()
    def labelled_embeddings(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Per-pixel embeddings of the labelled block, `(B, D, 10, 10)` float32 (inputs of the random forest).

        Examples:
            >>> model.labelled_embeddings(batch).shape  # doctest: +SKIP
            torch.Size([8, 192, 10, 10])
        """
        levels = self.encoder.forward_levels(*[batch[k] for k in INPUT_KEYS], patch_size=self.cfg.patch_size)
        emb = pixel_embeddings(levels, (self.window_px, self.window_px))
        c, n = self.context_px, self.window_px - 2 * self.context_px
        return emb[..., c : c + n, c : c + n]


def count_parameters(model: GalileoSegmenter) -> dict[str, int]:
    """Parameters of the encoder (all, trainable) and the head.

    Examples:
        >>> count_parameters(model)  # doctest: +SKIP
        {'encoder_total': 5389568, 'encoder_trainable': 110592, 'head': 1108999}
    """
    return {
        "encoder_total": sum(p.numel() for p in model.encoder.parameters()),
        "encoder_trainable": sum(p.numel() for p in model.encoder.parameters() if p.requires_grad),
        "head": sum(p.numel() for p in model.head.parameters()),
    }


def trainable_state(model: GalileoSegmenter) -> dict[str, torch.Tensor]:
    """CPU copies of the tensors that train plus all head tensors (incl. BatchNorm statistics).

    Everything else is the pretrained encoder, which `load_trained_model` reloads from the Galileo weights. For
    full fine-tuning this is the whole encoder.

    Examples:
        >>> sorted(trainable_state(model))[:1]  # doctest: +SKIP
        ['encoder.blocks.0.attn.q.lora_A.default.weight']
    """
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in names or k.startswith("head.")}


def load_trained_model(checkpoint: Path, device: torch.device, galileo_dir: Path = GALILEO_DIR) -> GalileoSegmenter:
    """Rebuild a trained model from a checkpoint: pretrained encoder + the saved trained tensors, in eval mode.

    Accepts a best-epoch `checkpoint.pt` (key `state_dict`) or a latest-epoch `last.pt` (key `model`). A random
    forest decoder is loaded from `forest.joblib` in the same folder. Checkpoints of notebook 3.01 and of the
    earlier U-Net / UPerNet heads no longer load (their head tensors do not exist in the current heads).

    Args:
        checkpoint: Checkpoint file.
        device: Device to put the model on.
        galileo_dir: Folder with the pretrained weights.

    Returns:
        The model, in eval mode.

    Raises:
        KeyError: A saved tensor that the rebuilt model does not have (code or config mismatch).

    Examples:
        >>> load_trained_model(MODELS_DIR / "tiny-lora-p4-unet-balanced" / "checkpoint.pt", default_device())  # doctest: +SKIP
    """
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = saved["state_dict"] if "state_dict" in saved else saved["model"]
    model = GalileoSegmenter(config_from_dict(saved["config"]), galileo_dir=galileo_dir)
    unknown = set(state) - set(model.state_dict())
    if unknown:
        raise KeyError(f"checkpoint tensors not in the model: {sorted(unknown)[:5]}")
    model.load_state_dict(state, strict=False)
    if model.cfg.decoder == "rf":
        model.head.forest = joblib.load(checkpoint.parent / FOREST_FILE)
    return model.to(device).eval()
