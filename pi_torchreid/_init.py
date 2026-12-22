"""The weight initialisation shared by OSNet, ResNet-50 and their original heads."""

from torch import nn

__all__ = ["init_weights"]


def init_weights(module: nn.Module) -> None:
    """Initialises convolutions and linear layers as torchreid does.

    Normalisation layers need nothing, because PyTorch starts them at one and zero.
    """
    for child in module.modules():
        if isinstance(child, nn.Conv2d):
            nn.init.kaiming_normal_(child.weight, mode="fan_out", nonlinearity="relu")
        elif isinstance(child, nn.Linear):
            nn.init.normal_(child.weight, 0, 0.01)
        else:
            continue
        if child.bias is not None:
            nn.init.zeros_(child.bias)
