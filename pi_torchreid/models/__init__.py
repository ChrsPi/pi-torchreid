from typing import Literal

import torch
from torch import nn

from pi_torchreid.utils.logging_config import logger

from .osnet import osnet_ibn_x1_0, osnet_x0_5, osnet_x0_25, osnet_x0_75, osnet_x1_0
from .osnet_ain import osnet_ain_x0_5, osnet_ain_x0_25, osnet_ain_x0_75, osnet_ain_x1_0
from .pcb import pcb_p4, pcb_p6
from .resnet import resnet50, resnet50_fc512
from .resnet_ibn_a import resnet50_ibn_a
from .resnet_ibn_b import resnet50_ibn_b

__model_factory = {
    # ResNet baselines
    "resnet50": resnet50,
    "resnet50_fc512": resnet50_fc512,
    "resnet50_ibn_a": resnet50_ibn_a,
    "resnet50_ibn_b": resnet50_ibn_b,
    # reid-specific models
    "pcb_p6": pcb_p6,
    "pcb_p4": pcb_p4,
    "osnet_x1_0": osnet_x1_0,
    "osnet_x0_75": osnet_x0_75,
    "osnet_x0_5": osnet_x0_5,
    "osnet_x0_25": osnet_x0_25,
    "osnet_ibn_x1_0": osnet_ibn_x1_0,
    "osnet_ain_x1_0": osnet_ain_x1_0,
    "osnet_ain_x0_75": osnet_ain_x0_75,
    "osnet_ain_x0_5": osnet_ain_x0_5,
    "osnet_ain_x0_25": osnet_ain_x0_25,
}


def show_avai_models() -> None:
    """Displays available models.

    Examples::
        >>> from pi_torchreid import models
        >>> models.show_avai_models()
    """
    logger.info("%s", list(__model_factory.keys()))


def build_model(
    name: str,
    num_classes: int,
    loss: Literal["softmax", "triplet"] = "softmax",
    pretrained: bool = True,
    use_gpu: bool = True,
) -> nn.Module:
    """A function wrapper for building a model.

    Args:
        name (str): model name.
        num_classes (int): number of training identities.
        loss (str, optional): loss function to optimize the model. Currently
            supports "softmax" and "triplet". Default is "softmax".
        pretrained (bool, optional): whether to load ImageNet-pretrained weights.
            Default is True.
        use_gpu (bool, optional): whether to use gpu. Default is True.

    Returns:
        nn.Module

    Examples::
        >>> from pi_torchreid import models
        >>> model = models.build_model('resnet50', 751, loss='softmax')
    """
    avai_models = list(__model_factory.keys())
    if name not in avai_models:
        raise KeyError(f"Unknown model: {name}. Must be one of {avai_models}")
    return __model_factory[name](num_classes=num_classes, loss=loss, pretrained=pretrained, use_gpu=use_gpu)
