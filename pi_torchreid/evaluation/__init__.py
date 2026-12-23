"""Embedding images, comparing them and scoring the result."""

from pi_torchreid.evaluation.activation_maps import save_activation_maps
from pi_torchreid.evaluation.distance import distance_function
from pi_torchreid.evaluation.embedding import embed_images
from pi_torchreid.evaluation.evaluator import evaluate
from pi_torchreid.evaluation.ranked_images import save_ranked_images
from pi_torchreid.evaluation.reranking import rerank
from pi_torchreid.evaluation.scoring import cmc_and_map, single_shot_cmc_and_map

__all__ = [
    "cmc_and_map",
    "distance_function",
    "embed_images",
    "evaluate",
    "rerank",
    "save_activation_maps",
    "save_ranked_images",
    "single_shot_cmc_and_map",
]
