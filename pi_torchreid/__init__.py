"""Object re-identification: any backbone with any head, trained, evaluated and exported."""

from pi_torchreid import backbones, datasets, evaluation, heads, losses, training, transforms
from pi_torchreid.backbones import Backbone
from pi_torchreid.benchmarking import benchmark
from pi_torchreid.config import Config, load_config
from pi_torchreid.datasets import Dataset
from pi_torchreid.evaluation import evaluate
from pi_torchreid.export import export_onnx
from pi_torchreid.extraction import extract
from pi_torchreid.feature_extractor import FeatureExtractor
from pi_torchreid.model import ReIDModel, build_model, measure_features
from pi_torchreid.preprocess import Preprocess
from pi_torchreid.registry import BACKBONES, DATASETS, HEADS, LOSSES, TRAINERS, TRANSFORMS
from pi_torchreid.training import Trainer, resume, train
from pi_torchreid.types import BackboneOutput, Batch, EmbeddingSet, FeatureInfo, ReIDOutput

__version__ = "2.0.0b1"
