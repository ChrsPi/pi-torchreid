"""OSNet, OSNet-IBN and OSNet-AIN."""

from collections import OrderedDict
from functools import partial
import os
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional

from pi_torchreid._init import init_weights
from pi_torchreid.backbones.base import Backbone
from pi_torchreid.preprocess import Preprocess
from pi_torchreid.registry import BACKBONES
from pi_torchreid.types import BackboneOutput

__all__ = ["VARIANTS", "OSNet"]

_IMAGENET_URLS = {
    "osnet_x1_0": "https://drive.google.com/uc?id=1LaG1EJpHrxdAxKnSCJ_i0u-nbxSAeiFY",
    "osnet_x0_75": "https://drive.google.com/uc?id=1uwA9fElHOk3ZogwbeY5GkLI6QPTX70Hq",
    "osnet_x0_5": "https://drive.google.com/uc?id=16DGLbZukvVYgINws8u8deSaOqjybZ83i",
    "osnet_x0_25": "https://drive.google.com/uc?id=1rb8UN5ZzPKRc_xvtHlyDh-cSz88YX9hs",
    "osnet_ibn_x1_0": "https://drive.google.com/uc?id=1sr90V6irlYYDd4_4ISU2iruoRG8J__6l",
    "osnet_ain_x1_0": "https://drive.google.com/uc?id=1-CaioD9NaqbHK_kzSMW8VE4_3KcsRjEo",
    "osnet_ain_x0_75": "https://drive.google.com/uc?id=1apy0hpsMypqstfencdH-jKIUEFOW4xoM",
    "osnet_ain_x0_5": "https://drive.google.com/uc?id=1KusKvEYyKGDTUBVRxRiz55G31wkihB6l",
    "osnet_ain_x0_25": "https://drive.google.com/uc?id=1SxQt2AvmEcgWNhaRb2xC4rP6ZwVDP0Wt",
}
VARIANTS = tuple(_IMAGENET_URLS)

_CHANNELS = {
    "1_0": (64, 256, 384, 512),
    "0_75": (48, 192, 288, 384),
    "0_5": (32, 128, 192, 256),
    "0_25": (16, 64, 96, 128),
}
# Which of the two blocks in conv2, conv3 and conv4 use instance norm. For AIN, an
# architecture search chose them.
_INSTANCE_NORM = {
    "osnet": ((False, False), (False, False), (False, False)),
    "osnet_ibn": ((True, True), (False, False), (False, False)),
    "osnet_ain": ((True, True), (False, True), (True, False)),
}


class ConvNorm(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 1,
        stride: int = 1,
        norm: type[nn.Module] | None = nn.BatchNorm2d,
        relu: bool = True,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride=stride, padding=kernel_size // 2, bias=False
        )
        if norm is not None:
            self.bn = norm(out_channels, affine=True)
        if relu:
            self.relu = nn.ReLU(inplace=True)


class LightConv(nn.Sequential):
    """A 3x3 convolution split into a pointwise and a depthwise one."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 1, bias=False)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)


class ChannelGate(nn.Module):
    """Weights each channel by what the whole image shows."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.fc1 = nn.Conv2d(channels, channels // 16, 1)
        self.fc2 = nn.Conv2d(channels // 16, channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        gates = functional.relu(self.fc1(functional.adaptive_avg_pool2d(x, 1)), inplace=True)
        return x * torch.sigmoid(self.fc2(gates))


class OSBlock(nn.Module):
    """Four streams with growing receptive fields, merged by one shared gate.

    With ``instance_norm``, AIN normalises the residual branch and IBN the block's output.
    """

    def __init__(self, in_channels: int, out_channels: int, instance_norm: bool, ain: bool) -> None:
        super().__init__()
        channels = out_channels // 4
        streams = [nn.Sequential(*(LightConv(channels) for _ in range(depth))) for depth in (1, 2, 3, 4)]

        self.conv1 = ConvNorm(in_channels, channels)
        # The published weights of the two families name the same streams differently.
        if ain:
            self.conv2 = nn.ModuleList(nn.Sequential(OrderedDict(layers=stream)) for stream in streams)
        else:
            self.conv2a = streams[0][0]
            self.conv2b, self.conv2c, self.conv2d = streams[1:]
        self.gate = ChannelGate(channels)
        residual_norm = None if ain and instance_norm else nn.BatchNorm2d
        self.conv3 = ConvNorm(channels, out_channels, norm=residual_norm, relu=False)
        self.downsample = ConvNorm(in_channels, out_channels, relu=False) if in_channels != out_channels else None
        self.IN = nn.InstanceNorm2d(out_channels, affine=True) if instance_norm else None
        self.ain = ain

    def forward(self, x: Tensor) -> Tensor:
        streams = self.conv2 if self.ain else (self.conv2a, self.conv2b, self.conv2c, self.conv2d)
        reduced = self.conv1(x)
        a, b, c, d = (self.gate(stream(reduced)) for stream in streams)
        out = self.conv3(a + b + c + d)
        if self.IN is not None and self.ain:
            out = self.IN(out)
        out = out + (x if self.downsample is None else self.downsample(x))
        if self.IN is not None and not self.ain:
            out = self.IN(out)
        return functional.relu(out, inplace=True)


class OSNet(Backbone):
    """Omni-Scale Network, registered under each name in ``VARIANTS``.

    The pooled feature is 512 wide in every variant. IBN and AIN use instance norm in some
    layers, for better results on unseen datasets.

    References:
        - Zhou et al. Omni-Scale Feature Learning for Person Re-Identification. ICCV 2019.
        - Zhou et al. Learning Generalisable Omni-Scale Representations for Person
          Re-Identification. TPAMI 2021.
    """

    licence = "mit"

    def __init__(self, variant: str, input_size: tuple[int, int] | None, pretrained: bool) -> None:
        super().__init__()
        self.preprocess = Preprocess(input_size or (256, 128))
        self.source = _IMAGENET_URLS[variant]
        self.channels_last = variant == "osnet_x1_0"  # narrower and AIN variants are not faster

        family, width = variant.split("_x")
        ain = family == "osnet_ain"
        stem, first, second, third = _CHANNELS[width]
        norm2, norm3, norm4 = _INSTANCE_NORM[family]
        stem_norm = nn.BatchNorm2d if family == "osnet" else nn.InstanceNorm2d

        self.conv1 = ConvNorm(3, stem, kernel_size=7, stride=2, norm=stem_norm)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.conv2, self.pool2 = _shrinking_stage(stem, first, norm2, ain)
        self.conv3, self.pool3 = _shrinking_stage(first, second, norm3, ain)
        self.conv4 = nn.Sequential(*_blocks(second, third, norm4, ain))
        self.conv5 = ConvNorm(third, third)
        self.fc = nn.Sequential(nn.Linear(third, 512), nn.BatchNorm1d(512), nn.ReLU(inplace=True))

        init_weights(self)
        if pretrained:
            self._load_imagenet(variant)

    def forward(self, images: Tensor) -> BackboneOutput:
        x = self.maxpool(self.conv1(images))
        x = self.pool2(self.conv2(x))
        x = self.pool3(self.conv3(x))
        patches = self.conv5(self.conv4(x))
        return BackboneOutput(self.fc(functional.adaptive_avg_pool2d(patches, 1).flatten(1)), patches)

    def _load_imagenet(self, variant: str) -> None:
        # The folder and file names of torchreid, so that its downloads are reused.
        torch_home = os.getenv("TORCH_HOME") or Path(os.getenv("XDG_CACHE_HOME") or "~/.cache") / "torch"
        path = Path(torch_home).expanduser() / "checkpoints" / f"{variant}_imagenet.pth"
        if not path.exists():
            import gdown

            path.parent.mkdir(parents=True, exist_ok=True)
            gdown.download(self.source, str(path), quiet=False)
        weights = torch.load(path, map_location="cpu", weights_only=True)
        weights = {name.removeprefix("module."): value for name, value in weights.items()}
        self.load_state_dict({name: value for name, value in weights.items() if not name.startswith("classifier.")})


def _blocks(in_channels: int, out_channels: int, instance_norm: tuple[bool, bool], ain: bool) -> list[OSBlock]:
    first, second = instance_norm
    return [OSBlock(in_channels, out_channels, first, ain), OSBlock(out_channels, out_channels, second, ain)]


def _shrinking_stage(
    in_channels: int, out_channels: int, instance_norm: tuple[bool, bool], ain: bool
) -> tuple[nn.Module, nn.Module]:
    """Two blocks, and the layers that then halve the height and width."""
    blocks = _blocks(in_channels, out_channels, instance_norm, ain)
    shrink = nn.Sequential(ConvNorm(out_channels, out_channels), nn.AvgPool2d(2))
    # As in OSBlock, only the names differ between the families.
    if ain:
        return nn.Sequential(*blocks), shrink
    return nn.Sequential(*blocks, shrink), nn.Identity()


for _variant in VARIANTS:
    BACKBONES.register(_variant)(partial(OSNet, _variant))
