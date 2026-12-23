"""ResNet-50, plain and with IBN-a or IBN-b.

Based on https://github.com/pytorch/vision and https://github.com/XingangPan/IBN-Net.
"""

import re
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional

from pi_torchreid._init import init_weights
from pi_torchreid.backbones.base import Backbone
from pi_torchreid.preprocess import Preprocess
from pi_torchreid.registry import BACKBONES
from pi_torchreid.types import BackboneOutput

__all__ = ["ResNet50"]

# Tensors of the ImageNet file that a model has no use for: the ImageNet classifier, and the
# batch norms that IBN replaces. IBN-b's first instance norm does take over the scale and
# offset of the batch norm it replaces, as in torchreid.
_UNUSED_WEIGHTS = {
    None: r"fc\..*",
    "a": r"fc\..*|layer[123]\.\d\.bn1\..*",
    "b": r"fc\..*|bn1\.running_.*",
}
# Layers that the file cannot fill: our own fc, and IBN's.
_NEW_LAYERS = r"fc\..*|.*\.(IN|BN)\..*"


class IBN(nn.Module):
    """Instance norm for the first half of the channels and batch norm for the rest."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.IN = nn.InstanceNorm2d(channels // 2, affine=True)
        self.BN = nn.BatchNorm2d(channels - channels // 2)

    def forward(self, x: Tensor) -> Tensor:
        first, rest = x.split([self.IN.num_features, self.BN.num_features], 1)
        # Copies keep the normalisation on its fast path, which needs contiguous input.
        return torch.cat((self.IN(first.contiguous()), self.BN(rest.contiguous())), 1)


class Bottleneck(nn.Module):
    def __init__(self, in_channels: int, channels: int, stride: int, ibn: Literal["a", "b"] | None) -> None:
        super().__init__()
        out_channels = 4 * channels
        self.conv1 = nn.Conv2d(in_channels, channels, 1, bias=False)
        self.bn1 = IBN(channels) if ibn == "a" else nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.conv3 = nn.Conv2d(channels, out_channels, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.IN = nn.InstanceNorm2d(out_channels, affine=True) if ibn == "b" else None
        self.relu = nn.ReLU(inplace=True)
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False), nn.BatchNorm2d(out_channels)
            )

    def forward(self, x: Tensor) -> Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out += x if self.downsample is None else self.downsample(x)
        if self.IN is not None:
            out = self.IN(out)
        return self.relu(out)


@BACKBONES.register("resnet50")
class ResNet50(Backbone):
    """ResNet-50 with the changes that ReID models make to it.

    Args:
        input_size: ``(height, width)``, by default 256x128.
        pretrained: whether to load the ImageNet weights.
        ibn: ``"a"`` or ``"b"`` mixes instance norm into the early layers, for better
            results on unseen datasets. The changed layers start untrained.
        last_stride: 1 doubles the height and width of the feature map.
        fc_dim: if given, a layer of this width follows the pooling.

    The torchreid models are these options: ``resnet50_fc512`` is ``last_stride=1,
    fc_dim=512``, ``resnet50_ibn_a`` is ``ibn="a"``, ``resnet50_ibn_b`` is ``ibn="b"``,
    and ``pcb_p4`` and ``pcb_p6`` are ``last_stride=1`` with the ``pcb`` head.

    References:
        - He et al. Deep Residual Learning for Image Recognition. CVPR 2016.
        - Pan et al. Two at Once: Enhancing Learning and Generalization Capacities via
          IBN-Net. ECCV 2018.
    """

    # The tensors of torchreid's resnet50-19c8e357.pth, in a file that weights-only loading can read.
    source = "https://download.pytorch.org/models/resnet50-0676ba61.pth"
    licence = "bsd-3-clause"
    channels_last = True

    def __init__(
        self,
        input_size: tuple[int, int] | None,
        pretrained: bool,
        ibn: Literal["a", "b"] | None = None,
        last_stride: int = 2,
        fc_dim: int | None = None,
    ) -> None:
        super().__init__()
        if ibn not in (None, "a", "b"):
            raise ValueError(f"ibn must be 'a', 'b' or None, got {ibn!r}")
        if last_stride not in (1, 2):
            raise ValueError(f"last_stride must be 1 or 2, got {last_stride!r}")
        self.preprocess = Preprocess(input_size or (256, 128))

        self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.InstanceNorm2d(64, affine=True) if ibn == "b" else nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        # IBN-a changes every block of the first three stages, IBN-b the last block of two.
        a = "a" if ibn == "a" else None
        b = "b" if ibn == "b" else None
        self.layer1 = _stage(64, 64, 1, [a, a, a or b])
        self.layer2 = _stage(256, 128, 2, [a, a, a, a or b])
        self.layer3 = _stage(512, 256, 2, [a] * 6)
        self.layer4 = _stage(1024, 512, last_stride, [None] * 3)
        self.fc = None
        if fc_dim is not None:
            self.fc = nn.Sequential(nn.Linear(2048, fc_dim), nn.BatchNorm1d(fc_dim), nn.ReLU(inplace=True))

        init_weights(self)
        if pretrained:
            self._load_imagenet(ibn)

    def forward(self, images: Tensor) -> BackboneOutput:
        x = self.maxpool(self.relu(self.bn1(self.conv1(images))))
        patches = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        pooled = functional.adaptive_avg_pool2d(patches, 1).flatten(1)
        return BackboneOutput(pooled if self.fc is None else self.fc(pooled), patches)

    def _load_imagenet(self, ibn: Literal["a", "b"] | None) -> None:
        weights = torch.hub.load_state_dict_from_url(
            self.source, map_location="cpu", check_hash=True, weights_only=True
        )
        weights = {name: value for name, value in weights.items() if not re.fullmatch(_UNUSED_WEIGHTS[ibn], name)}
        missing, unexpected = self.load_state_dict(weights, strict=False)
        missing = [name for name in missing if not re.fullmatch(_NEW_LAYERS, name)]
        if missing or unexpected:
            raise RuntimeError(f"{self.source} does not fit ResNet-50: missing {missing}, unexpected {unexpected}")


def _stage(in_channels: int, channels: int, stride: int, ibn: list[Literal["a", "b"] | None]) -> nn.Sequential:
    """One block per entry of ``ibn``, the first with the stride."""
    blocks = [Bottleneck(in_channels, channels, stride, ibn[0])]
    blocks += [Bottleneck(4 * channels, channels, 1, kind) for kind in ibn[1:]]
    return nn.Sequential(*blocks)
