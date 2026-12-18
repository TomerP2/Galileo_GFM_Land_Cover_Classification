"""Segmentation heads: Galileo feature levels `(B, D, H/p, W/p)` -> per-pixel class logits `(B, C, H, W)`.

All heads take the list of encoder levels (shallowest first, `encoder.N_LEVELS`; with 12 blocks these are blocks
3, 6, 9 and 12, the layers [2, 5, 8, 11] that Escofet et al. 2025 select) and the window size, and return logits
for every pixel of the window; `model.GalileoSegmenter` crops them to the labelled block.

- `LinearHead`: Galileo's segmentation head (one linear layer per token -> `C x p x p` logits), last level only.
- `MLPHead`: per-pixel MLP on the last level (Ball et al. 2026, tree species from GFM embeddings): standardised
  embedding -> hidden ReLU layers -> class logits. Galileo gives one embedding per token, so each pixel gets the
  bilinear interpolation of the token grid at its centre.
- `RandomForestHead`: a scikit-learn random forest on the same per-pixel embeddings (Ball et al. 2026's baseline).
  It has no gradients: `finetune.fit_random_forest` fits it on a frozen encoder instead of the training loop.
- `UNetHead` and `UPerNetHead`: the U-Net and UPerNet decoders as Escofet et al. 2025 ("Fine-tune smarter, not
  harder") used them for ViT foundation models, through TerraTorch: the `LearnedInterpolateToPyramidal` neck turns
  the four single-scale levels into a pyramid (x4, x2, x1, x1/2), then TerraTorch's `UNetDecoder` (around
  segmentation_models_pytorch's `UnetDecoder`, channels 512, 256, 128, 64) or `UperNetDecoder` (from
  MMSegmentation, 256 channels), TerraTorch's `SegmentationHead` (a 1 x 1 convolution) and a bilinear rescale to
  the window (TerraTorch `PixelWiseModel`, `rescale=True`). Escofet et al. found the U-Net decoder best overall.

Copied code is marked like Galileo code (`inputs.galileo_ee`): `# TerraTorch: <file> (verbatim | changed: ...)`
for https://github.com/IBM/terratorch (Apache-2.0), `# smp:` for https://github.com/qubvel-org/
segmentation_models.pytorch (MIT), with the configuration of https://github.com/IBM/peft-geofm
(`configs/decoders/*/unet.yaml`, `upernet.yaml`). The MLP and random forest follow
https://github.com/PatBall1/trentino-trees (`src/model/mlp_pytorch_tuner.py`, `production_model.py`,
`tune_random_forest.py`).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from tomer_peled_mgi_thesis.training.config import TrainConfig
from tomer_peled_mgi_thesis.training.encoder import N_LEVELS


def resize(x: torch.Tensor, size: tuple[int, int], align_corners: bool = False) -> torch.Tensor:
    """Bilinear resize of a `(B, C, H, W)` map to `size`.

    Examples:
        >>> resize(torch.zeros(1, 2, 3, 3), (24, 24)).shape
        torch.Size([1, 2, 24, 24])
    """
    return F.interpolate(x, size=size, mode="bilinear", align_corners=align_corners)


def pixel_embeddings(levels: list[torch.Tensor], out_size: tuple[int, int]) -> torch.Tensor:
    """Per-pixel embeddings `(B, D, H, W)`: the last level, bilinearly interpolated from the token grid to the pixels.

    Examples:
        >>> pixel_embeddings([torch.randn(2, 16, 3, 3)] * 4, (24, 24)).shape
        torch.Size([2, 16, 24, 24])
    """
    return resize(levels[-1].float(), out_size)


# ---------------- Galileo linear head ----------------
class LinearHead(nn.Module):  # Galileo: src/eval/finetune.py EncoderWithHead, segmentation branch (changed: takes the token grid, returns pixels; features are standardised first by a non-affine BatchNorm, as in MAE linear probing)
    """Galileo's linear segmentation head: each token of the last level -> class logits for its `p x p` pixels.

    The features are first standardised per channel by a non-affine BatchNorm. Without it, Galileo's features,
    which vary little between sites compared with their per-channel offsets, led a briefly trained linear head to
    predict the same map for every site (notebook 3.01).

    Examples:
        >>> head = LinearHead(dim=16, n_classes=7, patch_size=4)
        >>> head([torch.randn(2, 16, 6, 6)] * 4, out_size=(24, 24)).shape
        torch.Size([2, 7, 24, 24])
    """

    def __init__(self, dim: int, n_classes: int, patch_size: int):
        super().__init__()
        self.n_classes, self.patch_size = n_classes, patch_size
        self.norm = nn.BatchNorm2d(dim, affine=False)  # changed: standardised features
        self.head = nn.Linear(dim, n_classes * patch_size * patch_size)

    def forward(self, levels: list[torch.Tensor], out_size: tuple[int, int]) -> torch.Tensor:
        b, d, h, w = levels[-1].shape
        logits = self.head(rearrange(self.norm(levels[-1].float()), "b d h w -> b (h w) d"))
        p = self.patch_size
        return rearrange(logits, "b (h w) (c i j) -> b c (h i) (w j)", h=h, w=w, c=self.n_classes, i=p, j=p)


# ---------------- per-pixel classifiers on embeddings (Ball et al. 2026) ----------------
class MLPHead(nn.Module):
    """Per-pixel MLP on the last level's embedding (Ball et al. 2026): standardise -> [Linear, ReLU] x n -> Linear.

    As in trentino-trees' `FlexibleMLP` (built to match their scikit-learn `MLPClassifier`): ReLU, Xavier-uniform
    weights and zero biases, no BatchNorm or dropout between layers; the inputs are standardised per feature (their
    `StandardScaler`; here a non-affine BatchNorm, which learns the training statistics). Their production default
    is one hidden layer of 64 units; their tuning searched 16-128 units in one or two layers. The layers are
    1 x 1 convolutions, i.e. the same MLP for every pixel. Their L2 penalty is the run's `weight_decay` here, and
    gradients reach the encoder, so the MLP also works with LoRA and full fine-tuning.

    Examples:
        >>> head = MLPHead(dim=16, n_classes=7, hidden=(8,))
        >>> head([torch.randn(2, 16, 3, 3)] * 4, out_size=(24, 24)).shape
        torch.Size([2, 7, 24, 24])
    """

    def __init__(self, dim: int, n_classes: int, hidden: tuple[int, ...] = (64,)):
        super().__init__()
        self.norm = nn.BatchNorm2d(dim, affine=False)
        layers, width = [], dim
        for h in hidden:
            layers += [nn.Conv2d(width, h, 1), nn.ReLU(inplace=True)]
            width = h
        layers.append(nn.Conv2d(width, n_classes, 1))
        self.mlp = nn.Sequential(*layers)
        for m in self.mlp:
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, levels: list[torch.Tensor], out_size: tuple[int, int]) -> torch.Tensor:
        return self.mlp(resize(self.norm(levels[-1].float()), out_size))


class RandomForestHead(nn.Module):
    """Random forest on the per-pixel embeddings (`pixel_embeddings`), returning log class probabilities.

    The forest is a scikit-learn `RandomForestClassifier` fitted by `finetune.fit_random_forest` and stored as
    `forest.joblib` beside the checkpoint. Classes the forest never saw get probability 1e-6. The head has no
    parameters and runs on the CPU (NumPy) whatever the device of the levels.

    Examples:
        >>> from sklearn.ensemble import RandomForestClassifier
        >>> head = RandomForestHead(n_classes=3)
        >>> head.forest = RandomForestClassifier(n_estimators=2, random_state=0).fit(np.eye(4), [0, 2, 0, 2])
        >>> head([torch.randn(1, 4, 2, 2)] * 4, out_size=(4, 4)).shape
        torch.Size([1, 3, 4, 4])
    """

    def __init__(self, n_classes: int):
        super().__init__()
        self.n_classes = n_classes
        self.forest = None  # sklearn.ensemble.RandomForestClassifier, set when fitted or loaded

    def forward(self, levels: list[torch.Tensor], out_size: tuple[int, int]) -> torch.Tensor:
        if self.forest is None:
            raise RuntimeError("the random forest is not fitted (finetune.fit_random_forest) or loaded")
        emb = pixel_embeddings(levels, out_size)
        b, d, h, w = emb.shape
        x = rearrange(emb, "b d h w -> (b h w) d").cpu().numpy()
        proba = np.full((len(x), self.n_classes), 1e-6, dtype=np.float32)
        proba[:, self.forest.classes_] = np.maximum(self.forest.predict_proba(x), 1e-6)
        out = torch.from_numpy(np.log(proba)).to(levels[-1].device)
        return rearrange(out, "(b h w) c -> b c h w", b=b, h=h, w=w)


# ---------------- ViT -> pyramid neck, U-Net and UPerNet (Escofet et al. 2025 via TerraTorch) ----------------
def conv_module(c_in: int, c_out: int, k: int, padding: int = 0) -> nn.Sequential:  # TerraTorch: models/decoders/utils.py ConvModule (changed: a function returning conv (no bias) + BatchNorm + ReLU)
    """Convolution without bias + BatchNorm + ReLU (MMSegmentation's `ConvModule`).

    Examples:
        >>> conv_module(4, 8, 3, padding=1)(torch.zeros(2, 4, 6, 6)).shape
        torch.Size([2, 8, 6, 6])
    """
    return nn.Sequential(nn.Conv2d(c_in, c_out, k, padding=padding, bias=False), nn.BatchNorm2d(c_out), nn.ReLU())


class LearnedInterpolateToPyramidal(nn.Module):  # TerraTorch: models/necks.py LearnedInterpolateToPyramidal (verbatim apart from the MPS workaround)
    """ViT levels at one resolution -> a feature pyramid at 4x, 2x, 1x and 1/2x the token grid.

    Level 1: two 2 x 2 transposed convolutions (with BatchNorm + GELU between), channels D -> D/4; level 2: one,
    D -> D/2; level 3 unchanged; level 4: 2 x 2 max pooling (a 3 x 3 grid becomes 1 x 1).

    Examples:
        >>> neck = LearnedInterpolateToPyramidal([16] * 4)
        >>> [tuple(x.shape) for x in neck([torch.randn(1, 16, 6, 6)] * 4)]
        [(1, 4, 24, 24), (1, 8, 12, 12), (1, 16, 6, 6), (1, 16, 3, 3)]
    """

    def __init__(self, channel_list: list[int]):
        super().__init__()
        if len(channel_list) != 4:
            raise ValueError("This class can only handle exactly 4 input embeddings")
        self.fpn1 = nn.Sequential(
            nn.ConvTranspose2d(channel_list[0], channel_list[0] // 2, 2, 2),
            nn.BatchNorm2d(channel_list[0] // 2),
            nn.GELU(),
            nn.ConvTranspose2d(channel_list[0] // 2, channel_list[0] // 4, 2, 2),
        )
        self.fpn2 = nn.Sequential(nn.ConvTranspose2d(channel_list[1], channel_list[1] // 2, 2, 2))
        self.fpn3 = nn.Sequential(nn.Identity())
        self.fpn4 = nn.Sequential(nn.MaxPool2d(kernel_size=2, stride=2))
        self.embedding_dim = [channel_list[0] // 4, channel_list[1] // 2, channel_list[2], channel_list[3]]

    def forward(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        return [self.fpn1(features[0]), self.fpn2(features[1]), self.fpn3(features[2]), self.fpn4(features[3])]


class UnetDecoderBlock(nn.Module):  # smp: decoders/unet/decoder.py UnetDecoderBlock (changed: no attention option, BatchNorm fixed)
    """Upsample (nearest) to the skip's size, concatenate the skip, then two 3 x 3 conv + BatchNorm + ReLU."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = conv_module(in_channels + skip_channels, out_channels, 3, padding=1)
        self.conv2 = conv_module(out_channels, out_channels, 3, padding=1)

    def forward(self, x: torch.Tensor, size: tuple[int, int], skip: torch.Tensor | None = None) -> torch.Tensor:
        x = F.interpolate(x, size=size, mode="nearest")
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        return self.conv2(self.conv1(x))


class UNetHead(nn.Module):  # TerraTorch: models/decoders/unet_decoder.py UNetDecoder + smp UnetDecoder (changed: neck, segmentation head and rescale included; smp's encoder-channel bookkeeping written out)
    """U-Net decoder of Escofet et al. 2025: pyramid neck, four U-Net blocks, 1 x 1 classifier, bilinear rescale.

    As TerraTorch's `UNetDecoder` (which duplicates the finest pyramid level so smp's `UnetDecoder` uses it): the
    blocks start at the coarsest level (1/2x) and go to 1x, 2x and 4x the token grid, concatenating the pyramid
    level of that size; a fourth block refines at 4x without a skip. Weights are initialised as in smp
    (`initialize_decoder`: Kaiming-uniform convolutions, BatchNorm 1 and 0). The 4x map is rescaled bilinearly to
    the window (patch 4: 24 -> 24, patch 8: 12 -> 24, patch 2: 48 -> 24).

    Examples:
        >>> head = UNetHead(dim=16, n_classes=7, channels=(16, 8, 8, 4))
        >>> head([torch.randn(2, 16, 3, 3)] * 4, out_size=(24, 24)).shape
        torch.Size([2, 7, 24, 24])
    """

    def __init__(self, dim: int, n_classes: int, channels: tuple[int, ...] = (512, 256, 128, 64)):
        super().__init__()
        if len(channels) != N_LEVELS:
            raise ValueError(f"the U-Net needs {N_LEVELS} decoder channel sizes, got {channels}")
        self.neck = LearnedInterpolateToPyramidal([dim] * N_LEVELS)
        e = self.neck.embedding_dim  # 4x, 2x, 1x, 1/2x
        skips = [e[2], e[1], e[0], 0]  # smp: encoder channels reversed after the head, then no skip
        ins = [e[3], *channels[:-1]]
        self.blocks = nn.ModuleList([UnetDecoderBlock(i, s, o) for i, s, o in zip(ins, skips, channels)])
        for m in self.blocks.modules():  # smp: base/initialization.py initialize_decoder
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, mode="fan_in", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        self.classifier = nn.Conv2d(channels[-1], n_classes, 1)  # TerraTorch: models/heads/segmentation_head.py (dropout 0)

    def forward(self, levels: list[torch.Tensor], out_size: tuple[int, int]) -> torch.Tensor:
        f4, f2, f1, f_half = self.neck(levels)
        x = f_half
        for block, skip in zip(self.blocks, (f1, f2, f4, None)):
            x = block(x, (f4 if skip is None else skip).shape[-2:], skip)
        return resize(self.classifier(x), out_size)  # TerraTorch: PixelWiseModel rescale


class PPM(nn.ModuleList):  # TerraTorch: models/decoders/upernet_decoder.py PPM (verbatim)
    """Pooling Pyramid Module used in PSPNet: adaptive average pools + 1 x 1 ConvModule, upsampled back."""

    def __init__(self, pool_scales: tuple[int, ...], in_channels: int, channels: int, align_corners: bool):
        super().__init__()
        self.pool_scales, self.align_corners = pool_scales, align_corners
        for pool_scale in pool_scales:
            self.append(nn.Sequential(nn.AdaptiveAvgPool2d(pool_scale), conv_module(in_channels, channels, 1)))

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        return [resize(ppm(x), x.shape[2:], self.align_corners) for ppm in self]


class UPerNetHead(nn.Module):  # TerraTorch: models/decoders/upernet_decoder.py UperNetDecoder (changed: neck, segmentation head and rescale included)
    """UPerNet decoder of Escofet et al. 2025: pyramid neck, MMSegmentation's UPerNet, 1 x 1 classifier, rescale.

    A pyramid pooling module (pool sizes 1, 2, 3, 6) on the coarsest level and a 3 x 3 bottleneck; lateral 1 x 1
    convolutions and a top-down pathway over the other levels, each refined by a 3 x 3 convolution; all levels
    resized to the finest (4x) and fused by a 3 x 3 convolution (`channels` wide, 256 in Escofet et al.); bilinear
    resizing with `align_corners=True` as in TerraTorch; the logits are rescaled to the window.

    Examples:
        >>> head = UPerNetHead(dim=16, n_classes=7, channels=8)
        >>> head([torch.randn(2, 16, 3, 3)] * 4, out_size=(24, 24)).shape
        torch.Size([2, 7, 24, 24])
    """

    def __init__(self, dim: int, n_classes: int, channels: int = 256, pool_scales: tuple[int, ...] = (1, 2, 3, 6),
                 align_corners: bool = True):
        super().__init__()
        self.neck = LearnedInterpolateToPyramidal([dim] * N_LEVELS)
        embed_dim = self.neck.embedding_dim
        self.align_corners = align_corners
        self.psp_modules = PPM(pool_scales, embed_dim[-1], channels, align_corners)
        self.bottleneck = conv_module(embed_dim[-1] + len(pool_scales) * channels, channels, 3, padding=1)
        self.lateral_convs = nn.ModuleList([conv_module(c, channels, 1) for c in embed_dim[:-1]])
        self.fpn_convs = nn.ModuleList([conv_module(channels, channels, 3, padding=1) for _ in embed_dim[:-1]])
        self.fpn_bottleneck = conv_module(len(embed_dim) * channels, channels, 3, padding=1)
        self.classifier = nn.Conv2d(channels, n_classes, 1)  # TerraTorch: models/heads/segmentation_head.py (dropout 0)

    def forward(self, levels: list[torch.Tensor], out_size: tuple[int, int]) -> torch.Tensor:
        inputs = self.neck(levels)
        top = inputs[-1]
        laterals = [conv(inputs[i]) for i, conv in enumerate(self.lateral_convs)]
        laterals.append(self.bottleneck(torch.cat([top, *self.psp_modules(top)], dim=1)))
        for i in range(len(laterals) - 1, 0, -1):  # top-down path
            laterals[i - 1] = laterals[i - 1] + resize(laterals[i], laterals[i - 1].shape[2:], self.align_corners)
        outs = [self.fpn_convs[i](laterals[i]) for i in range(len(laterals) - 1)] + [laterals[-1]]
        outs = [outs[0]] + [resize(o, outs[0].shape[2:], self.align_corners) for o in outs[1:]]
        feats = self.fpn_bottleneck(torch.cat(outs, dim=1))
        return resize(self.classifier(feats), out_size)  # TerraTorch: PixelWiseModel rescale


def build_head(cfg: TrainConfig, dim: int, n_classes: int) -> nn.Module:
    """The segmentation head named by `cfg.decoder`, sized by the config's decoder settings.

    Args:
        cfg: Run config (`decoder`, `patch_size`, `unet_channels`, `upernet_channels`, `mlp_hidden`).
        dim: Encoder embedding size.
        n_classes: Number of output classes.

    Returns:
        The head module (`RandomForestHead` unfitted).

    Examples:
        >>> type(build_head(TrainConfig(decoder="upernet", upernet_channels=8), dim=16, n_classes=7)).__name__
        'UPerNetHead'
    """
    heads = {
        "linear": lambda: LinearHead(dim, n_classes, cfg.patch_size),
        "mlp": lambda: MLPHead(dim, n_classes, cfg.mlp_hidden),
        "rf": lambda: RandomForestHead(n_classes),
        "unet": lambda: UNetHead(dim, n_classes, cfg.unet_channels),
        "upernet": lambda: UPerNetHead(dim, n_classes, cfg.upernet_channels),
    }
    return heads[cfg.decoder]()
