"""Galileo's pretrained encoder, returning per-patch features after several blocks for multi-level decoders.

`LevelEncoder` is `single_file_galileo.Encoder` (copied unchanged from the Galileo repository) with one extra
method. It runs Galileo's own steps (`apply_linear_projection`, `apply_encodings`, `remove_masked_tokens`, the
transformer blocks, `add_removed_tokens`, `split_and_expand_hwtc`) and keeps the output after `n_levels` evenly
spaced blocks; the last one is Galileo's normal output. Each level is averaged per spatial patch over all unmasked
tokens (all time steps and modalities) with Galileo's `apply_mask_and_average_tokens_per_patch`, which gives a
`(B, D, H/p, W/p)` grid. When no token of the batch is padded (always the case here, because all samples of a
run share the same masks), no attention mask is passed, so PyTorch can use its memory-efficient attention kernels.
"""

from pathlib import Path

import torch
from einops import rearrange

from tomer_peled_mgi_thesis import single_file_galileo as sfg
from tomer_peled_mgi_thesis.training.config import GALILEO_DIR

N_LEVELS = 4  # encoder depths passed to the decoders (the U-Net and UPerNet heads use all four)


class LevelEncoder(sfg.Encoder):
    """Galileo encoder that also returns per-patch features after several blocks (`forward_levels`)."""

    def forward_levels(self, s_t_x, sp_x, t_x, st_x, s_t_m, sp_m, t_m, st_m, months, patch_size: int,
                       n_levels: int = N_LEVELS) -> list[torch.Tensor]:  # Galileo: single_file_galileo.Encoder.forward + apply_attn (changed: no token exit; returns the layer-normed output of `n_levels` evenly spaced blocks, averaged per patch; no attention mask if no token is padded)
        """Per-patch features `(B, D, H/p, W/p)` after `n_levels` evenly spaced blocks, shallowest first.

        Inputs are Galileo's (`dataset.INPUT_KEYS`, batched). With 12 blocks and 4 levels, blocks 3, 6, 9 and 12
        are kept; with 4 blocks (Nano), every block.

        Examples:
            >>> levels = encoder.forward_levels(*[batch[k] for k in INPUT_KEYS], patch_size=4)  # doctest: +SKIP
            >>> [tuple(x.shape) for x in levels]  # doctest: +SKIP
            [(8, 192, 6, 6), (8, 192, 6, 6), (8, 192, 6, 6), (8, 192, 6, 6)]
        """
        s_t_x, sp_x, t_x, st_x, s_t_m, sp_m, t_m, st_m = self.apply_linear_projection(
            s_t_x, sp_x, t_x, st_x, s_t_m, sp_m, t_m, st_m, patch_size
        )
        _, h, w, t, s_t_c_g, _ = s_t_x.shape
        sp_c_g, t_c_g, st_c_g = sp_x.shape[3], t_x.shape[-2], st_x.shape[-2]
        s_t_x, sp_x, t_x, st_x = self.apply_encodings(s_t_x, sp_x, t_x, st_x, months, patch_size, sfg.BASE_GSD)
        x, m = self.collapse_and_combine_hwtc(s_t_x, sp_x, t_x, st_x, s_t_m, sp_m, t_m, st_m)
        x, indices, new_m = self.remove_masked_tokens(x, m >= 1)
        attn_mask = ~new_m.bool() if new_m.any() else None  # changed: no mask when nothing is padded

        depth = len(self.blocks)
        keep = {round(depth * (i + 1) / n_levels) - 1 for i in range(n_levels)}  # changed: several exits
        levels = []
        for i_blk, blk in enumerate(self.blocks):
            x = blk(x=x, y=None, attn_mask=attn_mask)
            if i_blk in keep:
                tokens, _ = self.add_removed_tokens(self.norm(x), indices, new_m)
                parts = self.split_and_expand_hwtc(tokens, h, w, t, s_t_c_g, sp_c_g, t_c_g, st_c_g)
                pooled = self.apply_mask_and_average_tokens_per_patch(*parts, s_t_m, sp_m, t_m, st_m)
                levels.append(rearrange(pooled, "b (h w) d -> b d h w", h=h, w=w))
        return levels


def load_level_encoder(model_size: str, galileo_dir: Path = GALILEO_DIR) -> LevelEncoder:
    """Load a pretrained Galileo encoder (`nano`, `tiny` or `base`) on the CPU, with Galileo's own loader.

    Args:
        model_size: Folder name in `<galileo_dir>/models/`.
        galileo_dir: Folder with the Galileo weights (see its README).

    Returns:
        The encoder, in training mode, all parameters trainable.

    Examples:
        >>> load_level_encoder("nano").embedding_size  # doctest: +SKIP
        128
    """
    return LevelEncoder.load_from_folder(galileo_dir / "models" / model_size, torch.device("cpu"))
