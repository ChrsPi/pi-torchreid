"""A small backbone and head, so that the core can be tested without any real model."""

import pytest
import torch
from torch import nn

from pi_torchreid import BACKBONES, HEADS, Backbone, BackboneOutput, Preprocess, ReIDOutput


class ToyBackbone(Backbone):
    source = "toy/weights"
    licence = "mit"

    def __init__(self, input_size, pretrained, width=8, cls_token=False):
        super().__init__()
        self.preprocess = Preprocess(input_size or (32, 16))
        self.pretrained = pretrained
        self.conv = nn.Conv2d(3, width, 3, stride=4, padding=1)
        self.bn = nn.BatchNorm2d(width)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(width, 2 * width)
        self.cls_token = nn.Parameter(torch.randn(1, 1, width)) if cls_token else None

    def forward(self, images):
        patches = self.dropout(self.bn(self.conv(images)))
        cls = None if self.cls_token is None else self.cls_token[:, 0].expand(len(images), -1)
        return BackboneOutput(self.fc(patches.mean((2, 3))), patches, cls)


class ToyHead(nn.Module):
    def __init__(self, info, num_classes, scale=1.0):
        super().__init__()
        self.info = info
        self.scale = scale
        self.classifier = nn.Linear(info.pooled_dim, num_classes)

    def forward(self, features):
        embedding = features.pooled * self.scale
        return ReIDOutput(embedding, {"global": self.classifier(embedding)}, {"global": embedding})


@pytest.fixture
def toy_components(monkeypatch):
    """Registers ``toy`` as a backbone and a head for one test."""
    monkeypatch.setitem(BACKBONES._factories, "toy", ToyBackbone)
    monkeypatch.setitem(HEADS._factories, "toy", ToyHead)
