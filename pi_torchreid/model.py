"""The ReID model: a backbone plus a head."""

from typing import Literal

import torch
from torch import Tensor, nn

from pi_torchreid.backbones.base import Backbone
from pi_torchreid.config import ModelConfig
from pi_torchreid.preprocess import Preprocess
from pi_torchreid.registry import BACKBONES, HEADS
from pi_torchreid.types import BackboneOutput, FeatureInfo, ReIDOutput

__all__ = ["ReIDModel", "autocast", "build_model", "measure_features"]


class ReIDModel(nn.Module):
    """Returns a :class:`ReIDOutput` with the same fields in train and eval mode.

    ``images`` are ``[B, 3, H, W]``, prepared by :attr:`preprocess`.
    """

    def __init__(self, backbone: Backbone, head: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = head

    @property
    def preprocess(self) -> Preprocess:
        return self.backbone.preprocess

    def forward(self, images: Tensor) -> ReIDOutput:
        return self.head(self.backbone(images))

    def embed(self, images: Tensor) -> Tensor:
        """Returns ``forward(images).embedding`` without the work that only training needs.

        This is what evaluation and extraction call. A head can define
        ``embed(features: BackboneOutput) -> Tensor`` to skip its classifiers.

        The equality is exact, but in train mode it needs the same random state, because
        dropout still applies, and layers that are skipped do not update their batch-norm
        statistics.
        """
        features = self.backbone(images)
        if _has_own_embed(self.head):
            return self.head.embed(features)
        return self.head(features).embedding


def _has_own_embed(head: nn.Module) -> bool:
    """Tells whether a head's ``embed`` belongs to its ``forward``.

    It does not if a subclass replaced only ``forward``, or if ``embed`` is a layer.
    """
    for cls in type(head).__mro__:
        if "embed" in vars(cls):
            return True
        if "forward" in vars(cls):
            return False
    return False


def build_model(config: ModelConfig, num_classes: int) -> ReIDModel:
    """Builds a model from the ``model`` section of a config.

    If ``init`` is a file, see :func:`pi_torchreid.checkpoint.load_for_finetuning`.
    """
    backbone = BACKBONES.build(
        config.backbone.name, config.input_size, config.init == "pretrained", **config.backbone.options
    )
    if not isinstance(backbone, Backbone):
        raise TypeError(f"Backbone {config.backbone.name!r} must extend pi_torchreid.Backbone, got {type(backbone)}")
    if config.input_size is not None and backbone.preprocess.size != config.input_size:
        raise ValueError(
            f"Backbone {config.backbone.name!r} was asked for input size {config.input_size}, "
            f"but its preprocessing gives {backbone.preprocess.size}"
        )
    head = HEADS.build(config.head.name, measure_features(backbone), num_classes, **config.head.options)
    model = ReIDModel(backbone, head)
    if config.init not in ("pretrained", "random"):
        from pi_torchreid.checkpoint import load_for_finetuning  # imports this module

        load_for_finetuning(model, config.init)
    return model


def autocast(device: torch.device, precision: Literal["fp32", "bf16", "fp16"]) -> torch.autocast:
    """Returns the context in which a model calculates in ``precision``, whatever the caller uses."""
    dtypes = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}
    if precision not in dtypes:
        raise ValueError(f"Unknown precision {precision!r}. Use one of {', '.join(dtypes)}")
    return torch.autocast(device.type, dtype=dtypes[precision], enabled=precision != "fp32")


def measure_features(backbone: Backbone) -> FeatureInfo:
    """Finds a backbone's feature sizes by sending one blank image through it.

    Batch-norm statistics, the mode of every submodule and PyTorch's random state are
    left as they were.
    """
    height, width = backbone.preprocess.size
    like = next(backbone.parameters(), torch.empty(0))
    image = torch.zeros(1, 3, height, width, device=like.device, dtype=like.dtype)

    # Set the flag itself: train() and eval() may be overridden, or do more than this.
    modes = {module: module.training for module in backbone.modules()}
    try:
        for module in modes:
            module.training = False
        # Not inference_mode, whose tensors could not be used for training if a backbone
        # caches one, such as a position table.
        with torch.no_grad(), torch.random.fork_rng(devices=[like.device] if like.is_cuda else []):
            features = backbone(image)
    finally:
        for module, training in modes.items():
            module.training = training

    _check_features(features, type(backbone).__name__)
    return FeatureInfo(
        pooled_dim=features.pooled.shape[1],
        patch_dim=features.patches.shape[1],
        grid=(features.patches.shape[2], features.patches.shape[3]),
        has_cls=features.cls is not None,
    )


def _check_features(features: BackboneOutput, name: str) -> None:
    if not isinstance(features, BackboneOutput):
        raise TypeError(f"{name} must return a BackboneOutput, got {type(features).__name__}")
    for field, layout in (("pooled", "[B, P]"), ("patches", "[B, C, H, W]"), ("cls", "[B, C]")):
        value = getattr(features, field)
        if value is None and field == "cls":
            continue
        if value.ndim != layout.count(",") + 1 or value.shape[0] != 1:
            raise ValueError(f"{name} must return {field} as {layout}, got {list(value.shape)} for one image")
    if features.cls is not None and features.cls.shape[1] != features.patches.shape[1]:
        raise ValueError(
            f"{name} must return cls and patches with equal widths, "
            f"got {features.cls.shape[1]} and {features.patches.shape[1]}"
        )
