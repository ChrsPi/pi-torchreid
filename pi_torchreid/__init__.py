from pi_torchreid import (
    backbones,
    data,
    datasets,
    engine,
    evaluation,
    heads,
    losses,
    metrics,
    models,
    optim,
    training,
    transforms,
    utils,
)
from pi_torchreid.backbones import Backbone
from pi_torchreid.benchmarking import benchmark
from pi_torchreid.config import Config, load_config
from pi_torchreid.datasets import Dataset
from pi_torchreid.evaluation import evaluate
from pi_torchreid.extraction import extract
from pi_torchreid.model import ReIDModel, build_model, measure_features
from pi_torchreid.preprocess import Preprocess
from pi_torchreid.registry import BACKBONES, DATASETS, HEADS, LOSSES, TRAINERS, TRANSFORMS
from pi_torchreid.training import Trainer, resume, train
from pi_torchreid.types import BackboneOutput, Batch, EmbeddingSet, FeatureInfo, ReIDOutput

__version__ = "1.4.0"
__author__ = "Kaiyang Zhou"
__homepage__ = "https://github.com/ChrsPi/pi-torchreid"
__description__ = "Pi-Torchreid: deep learning person re-identification in PyTorch"
__url__ = "https://github.com/ChrsPi/pi-torchreid"
