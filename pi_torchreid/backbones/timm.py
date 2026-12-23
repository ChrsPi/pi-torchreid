"""Any supported timm model as a backbone.

``import timm`` means the installed package here, not this file, because imports are
absolute. It is slow to import, so it is only imported inside functions; a test checks this.
"""

import difflib
import logging
from typing import Any

import torch
from torch import Tensor

from pi_torchreid.backbones.base import Backbone, weight_decay_groups
from pi_torchreid.preprocess import Preprocess
from pi_torchreid.registry import BACKBONES
from pi_torchreid.types import BackboneOutput

_logger = logging.getLogger(__name__)

# Options of timm.create_model that would break this class, and what to do instead.
_RESERVED = {
    "img_size": "set input_size instead",
    "in_chans": "images always have three channels",
    "num_classes": "the head classifies",
    "features_only": "it removes timm's pooling",
    "checkpoint_path": "it would be read again each time a saved model is rebuilt",
    "patch_drop_rate": "patches must stay a complete map",
}


@BACKBONES.register("timm")
class TimmBackbone(Backbone):
    """A timm model whose features are a map: ViTs with a plain patch grid, and CNNs.

    ``model`` is the timm name with its weights tag, such as
    ``vit_small_patch16_dinov3.lvd1689m``. Other options go to ``timm.create_model``.

    ``pooled`` is exactly what the timm model returns without a classifier. ``patches`` is
    the map that pooling starts from. Models that normalise after pooling (ConvNeXt, and
    some average-pooled ViTs) therefore have patches that are not normalised.
    """

    def __init__(self, input_size: tuple[int, int] | None, pretrained: bool, model: str, **options: Any) -> None:
        super().__init__()
        import timm
        from timm.data import resolve_model_data_config

        for name in _RESERVED.keys() & options.keys():
            raise ValueError(f"The timm backbone does not accept {name!r}: {_RESERVED[name]}")
        if ":" in model:  # "hf-hub:..." downloads the model's configuration, even with pretrained=False
            raise ValueError(f"Give the name of a model included in timm, not {model!r}")

        # ViTs are built for one size, and resample their position embeddings to it when
        # the weights load. CNNs take any size, and no such argument.
        published = _published(model)
        if input_size is not None and published is not None and published.fixed_input_size:
            options["img_size"] = input_size
        if published is not None and published.fixed_input_size and "dinov3" in published.architecture:
            # By default these ViTs accept any size, and so rebuild their rotary position
            # table on the CPU for every batch. The size is fixed here, so build it once.
            options.setdefault("dynamic_img_size", False)
        try:
            self.net = timm.create_model(model, pretrained=pretrained, num_classes=0, **options)
        except TypeError as error:  # each model has its own options, so they cannot be checked before
            raise TypeError(f"timm cannot build {model!r} with the options {options}: {error}") from error

        config = self.net.pretrained_cfg
        self.source = config.get("hf_hub_id") or config.get("url") or None
        self.licence = config.get("license")
        if (self.licence or "").startswith("dinov3"):
            _logger.warning(
                "%s is under Meta's DINOv3 License. If you share it or anything derived from it, such as fine-tuned "
                "weights, you must do so under that licence and include a copy: "
                "https://ai.meta.com/resources/models-and-libraries/dinov3-license/",
                self.source,
            )

        data = resolve_model_data_config(self.net)
        native_size = tuple(data["input_size"][1:])
        self.preprocess = Preprocess(input_size or native_size, data["mean"], data["std"], data["interpolation"])

        # Token models only: the patch grid, and how many tokens come before the patches.
        # Registers also come first, so a prefix does not imply a class token.
        self._grid: tuple[int, int] | None = None
        self._prefix = getattr(self.net, "num_prefix_tokens", 0)
        self._has_cls = getattr(self.net, "cls_token", None) is not None
        self._check_layout(model, native_size)

    def _check_layout(self, model: str, native_size: tuple[int, int]) -> None:
        """Finds the grid, and rejects models and sizes that would give wrong features."""
        size = self.preprocess.size
        self.net.eval()  # batch-norm statistics must not change
        with torch.no_grad():
            features = self.net.forward_features(next(self.net.parameters()).new_zeros(1, 3, *size))
        self.net.train()

        shape = tuple(features.shape) if isinstance(features, Tensor) else ()
        patch_embed = getattr(self.net, "patch_embed", None)
        token_grid = getattr(patch_embed, "grid_size", None)
        if len(shape) == 4 and shape[1] == self.net.num_features:  # channels last fails this
            grid = shape[2:]
            stride = (self.net.feature_info[-1]["reduction"],) * 2
        elif len(shape) == 3 and token_grid and shape[1] == self._prefix + token_grid[0] * token_grid[1]:
            grid = self._grid = tuple(token_grid)
            # At the full rate, a pretrained ViT can lose what it knows in the first epochs, or
            # not, depending on the seed. CNNs learn more slowly with less, and do not need it.
            self.relative_lr = 0.1
            stride = patch_embed.feat_ratio(as_scalar=False)
        else:
            raise ValueError(
                f"timm model {model!r} is not supported: it returns {list(shape) or type(features).__name__}, "
                "not a [B, C, H, W] map or class and register tokens followed by one token per patch"
            )

        # Padding makes most CNNs round the grid up, which is harmless. Rounding down means
        # the bottom or right edge is ignored. Some CNNs do so slightly at their native size.
        cropped = any(s % r and g * r < s for s, r, g in zip(size, stride, grid, strict=True))
        if cropped and size != native_size:
            raise ValueError(
                f"timm model {model!r} would ignore the edge of a {size[0]}x{size[1]} image: "
                f"the height must be a multiple of {stride[0]} and the width of {stride[1]}"
            )

    def forward(self, images: Tensor) -> BackboneOutput:
        features = self.net.forward_features(images)
        pooled = self.net.forward_head(features, pre_logits=True)
        if self._grid is None:
            return BackboneOutput(pooled, features)
        patches = features[:, self._prefix :].transpose(1, 2).unflatten(2, self._grid)  # a view: nothing is copied
        return BackboneOutput(pooled, patches, features[:, 0] if self._has_cls else None)

    def param_groups(self, lr: float, weight_decay: float, layer_decay: float | None = None) -> list[dict[str, Any]]:
        rates: dict[int, float] = {}
        if layer_decay is not None:
            if not hasattr(self.net, "group_matcher"):
                raise ValueError(f"timm does not define the layers of {type(self.net).__name__} for layer_decay")
            from timm.models import group_parameters

            # The last layer keeps the full rate, because the head is a separate module.
            layer_of = group_parameters(self.net, self.net.group_matcher(coarse=False), reverse=True)
            last = max(layer_of.values())
            rates = {id(p): lr * layer_decay ** (last - layer_of[name]) for name, p in self.net.named_parameters()}

        # timm also knows position parameters with unusual names, such as relative position biases.
        exempt = self.net.no_weight_decay() if hasattr(self.net, "no_weight_decay") else set()
        spared = {id(p) for name, p in self.net.named_parameters() if name in exempt}

        groups: dict[tuple[float, float], list[Tensor]] = {}
        for group in weight_decay_groups(self, lr, weight_decay):
            for parameter in group["params"]:
                decay = 0.0 if id(parameter) in spared else group["weight_decay"]
                groups.setdefault((rates.get(id(parameter), lr), decay), []).append(parameter)
        return [{"params": params, "lr": rate, "weight_decay": decay} for (rate, decay), params in groups.items()]


def _published(model: str) -> Any:
    """Returns what timm says about a model's weights, or None. A wrong name is an error."""
    import timm

    architecture, _, tag = model.partition(".")
    if not timm.is_model(architecture):
        close = difflib.get_close_matches(architecture, timm.list_models())
        advice = f". Did you mean {' or '.join(close)}?" if close else "; timm.list_models() names all"
        raise ValueError(f"Unknown model {model!r} in timm {timm.__version__}{advice}")
    try:
        return timm.models.get_pretrained_cfg(model)
    except RuntimeError as error:
        tags = ", ".join(name.partition(".")[2] for name in timm.list_models(f"{architecture}.*", pretrained=True))
        raise ValueError(f"timm model {architecture!r} has no weights {tag!r}. Available: {tags or 'none'}") from error
