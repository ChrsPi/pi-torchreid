"""What backbones, heads, losses and trainers pass to each other."""

from dataclasses import dataclass, field

from torch import Tensor

__all__ = ["BackboneOutput", "Batch", "FeatureInfo", "ReIDOutput"]


@dataclass
class BackboneOutput:
    """What every backbone returns.

    ``P`` and ``C`` often differ: OSNet x0_25 has 128-channel patches and a 512-wide
    pooled feature.
    """

    pooled: Tensor  # [B, P], the backbone's own pooling
    patches: Tensor  # [B, C, H, W], always a spatial map, CNN or ViT
    cls: Tensor | None = None  # [B, C], None if there is no class token
    extras: dict[str, Tensor] = field(default_factory=dict)  # e.g. an earlier layer


@dataclass
class FeatureInfo:
    """What a head needs to know about its backbone to build its layers."""

    pooled_dim: int  # P
    patch_dim: int  # C
    grid: tuple[int, int]  # H, W
    has_cls: bool


@dataclass
class ReIDOutput:
    """What every head, and so every model, returns in both train and eval mode."""

    embedding: Tensor  # [B, D], compare images with this; not normalised by the library
    logits: dict[str, Tensor]  # stream name -> [B, num_ids]
    metric_features: dict[str, Tensor]  # stream name -> features for triplet-style losses
    extras: dict[str, Tensor] = field(default_factory=dict)  # for a matching custom loss


@dataclass
class Batch:
    """One training batch, as given to every loss."""

    images: Tensor  # [B, 3, H, W]
    pids: Tensor  # [B]
    camids: Tensor  # [B]
    dsetids: Tensor  # [B]
    paths: list[str]
