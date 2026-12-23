"""Embedding images from within a program."""

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn

from pi_torchreid import Config, FeatureExtractor, Preprocess, build_model
from pi_torchreid.checkpoint import save_model
from pi_torchreid.config import ModelConfig
from pi_torchreid.evaluation import embed_images

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"))]
SIZE = (64, 32)
MODELS = {
    "resnet50": {"backbone": {"name": "resnet50"}, "head": {"name": "linear"}},
    "pcb": {"backbone": {"name": "resnet50", "last_stride": 1}, "head": {"name": "pcb"}},
    "narrow osnet": {"backbone": {"name": "osnet_ain_x0_25"}, "head": {"name": "bnneck"}},
    "vit": {
        "backbone": {
            **{"name": "timm", "model": "vit_pe_core_small_patch16_384.fb"},
            **{"depth": 2, "embed_dim": 64, "num_heads": 2},
        }
    },
}


def make_model(name):
    torch.manual_seed(0)
    return build_model(ModelConfig(init="random", input_size=SIZE, **MODELS[name]), num_classes=3)


@pytest.fixture
def model(toy_components):
    torch.manual_seed(0)
    return build_model(ModelConfig(init="random", input_size=SIZE, backbone={"name": "toy"}), num_classes=3)


@pytest.fixture(scope="module")
def pictures(tmp_path_factory):
    """Images of different sizes, as paths of lossless files."""
    folder = tmp_path_factory.mktemp("pictures")
    random = np.random.default_rng(0)
    paths = []
    for number in range(9):
        height, width = random.integers(20, 150, 2)
        squares = random.integers(0, 256, (5, 4, 3), np.uint8)
        paths.append(folder / f"{number}.png")
        Image.fromarray(squares).resize((width, height)).save(paths[-1])
    return paths


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", MODELS)
def test_equals_evaluation(name, device, pictures):
    """To the last bit, if the batches are the same."""
    model = make_model(name).to(device)
    expected = embed_images(model, [(str(path), 0, 0, 0) for path in pictures], batch_size=4, workers=0).embeddings
    embeddings = FeatureExtractor(model, batch_size=4)(pictures)
    assert torch.equal(embeddings, expected)
    assert (embeddings.dtype, embeddings.device.type, len(embeddings)) == (torch.float32, "cpu", 9)
    assert not embeddings.requires_grad


def test_every_kind_of_image_gives_the_same_embedding(model, pictures):
    extractor = FeatureExtractor(model)
    expected = extractor(pictures)
    assert len(expected.unique(dim=0)) == len(pictures)

    images = [Image.open(path) for path in pictures]
    arrays = [np.asarray(image) for image in images]
    # A crop is a view of a larger array, and one with blue first can be turned by another view.
    padded = [np.pad(array, ((3, 4), (5, 6), (0, 0)))[3:-4, 5:-6] for array in arrays]
    turned = [array[..., ::-1].copy()[..., ::-1] for array in arrays]
    batch = torch.stack([model.preprocess.resize(image) for image in images])
    for kind in ([str(path) for path in pictures], images, arrays, padded, turned, batch, iter(images)):
        assert torch.allclose(extractor(kind), expected, atol=1e-6)
    mixed = [str(pictures[0]), pictures[1], images[2], arrays[3]]
    assert torch.allclose(extractor(mixed), expected[:4], atol=1e-6)
    for one in (str(pictures[0]), pictures[0], images[0], arrays[0], batch[:1]):
        assert torch.allclose(extractor(one), expected[:1], atol=1e-6)


def test_an_opened_file_can_occur_several_times(model, pictures):
    """PIL reads an opened file when it is first used, and two threads must not do that together."""
    extractor = FeatureExtractor(model)
    expected = extractor(pictures)
    for _ in range(10):
        a, b = (Image.open(path) for path in pictures[:2])
        assert torch.allclose(extractor([a, b] * 4), expected[[0, 1] * 4], atol=1e-6)
    assert torch.allclose(extractor([Image.open(pictures[0])] * 3), expected[[0] * 3], atol=1e-6)


def test_images_of_other_modes_become_rgb(model, pictures):
    image = Image.open(pictures[0])
    transparent = image.copy()
    transparent.putalpha(7)
    extractor = FeatureExtractor(model)
    assert torch.equal(extractor(transparent), extractor(image))
    assert torch.equal(extractor(image.convert("L")), extractor(image.convert("L").convert("RGB")))


def test_a_frame_without_crops_gives_no_rows(model):
    extractor = FeatureExtractor(model)
    for nothing in ([], torch.empty(0, 3, *SIZE, dtype=torch.uint8)):
        assert extractor(nothing).shape == (0, 16)

    model.embed = None  # only the first of such frames may cost anything
    assert extractor([]).shape == (0, 16)


def test_from_a_file(model, pictures, tmp_path):
    """The preprocessing and the metric are those in the file."""
    model.backbone.preprocess = Preprocess(SIZE, (0.1, 0.2, 0.3), (0.4, 0.5, 0.6), "bicubic")
    config = Config.model_validate(
        {"model": {"init": "random", "input_size": SIZE, "backbone": {"name": "toy"}}, "eval": {"metric": "euclidean"}}
    )
    save_model(tmp_path / "model.safetensors", model, config, 3)
    extractor = FeatureExtractor(tmp_path / "model.safetensors", device="cpu")
    assert extractor.metric == "euclidean"
    assert extractor.model.preprocess == model.preprocess
    assert torch.equal(extractor(pictures), FeatureExtractor(model)(pictures))
    assert FeatureExtractor(model).metric is None


def test_a_given_model_is_used_in_eval_mode(model, pictures):
    extractor = FeatureExtractor(model.train())
    assert extractor.model is model
    assert torch.equal(extractor(pictures), extractor(pictures))  # without dropout


@pytest.mark.parametrize(
    ("images", "error", "message"),
    [
        ([np.zeros((9, 9, 3), np.uint8), np.zeros((9, 9, 3))], ValueError, r"Image 1 .*uint8 \[H, W, 3\].*float64"),
        (np.zeros((9, 9), np.uint8), ValueError, r"Image 0 .*uint8 \[9, 9\]"),
        (np.zeros((2, 9, 9, 3), np.uint8), ValueError, r"Image 0 .*uint8 \[2, 9, 9, 3\]"),
        ([np.zeros((0, 9, 3), np.uint8)], ValueError, r"Image 0 .*uint8 \[0, 9, 3\]"),  # a box outside the frame
        ([torch.zeros(3, 9, 9, dtype=torch.uint8)], TypeError, "Image 0 .*got Tensor"),
        ([None], TypeError, "Image 0 .*got NoneType"),
        (torch.zeros(2, 3, *SIZE), ValueError, r"uint8 \[B, 3, 64, 32\].*float32 \[2, 3, 64, 32\]"),
        (torch.zeros(2, 3, 9, 9, dtype=torch.uint8), ValueError, r"uint8 \[B, 3, 64, 32\].*as a list of arrays"),
        (torch.zeros(3, *SIZE, dtype=torch.uint8), ValueError, r"uint8 \[B, 3, 64, 32\]"),
        (["missing.png"], OSError, r"Cannot read the image missing\.png"),
    ],
)
def test_what_is_not_an_image_is_an_error(model, images, error, message):
    with pytest.raises(error, match=message):
        FeatureExtractor(model)(images)


def test_an_embedding_that_is_not_finite_names_the_image(model):
    class Broken(nn.Module):
        def forward(self, features):
            raise NotImplementedError

        def embed(self, features):
            return torch.arange(-3.0, 9 - 3)[: len(features.pooled), None].reciprocal()

    model.head = Broken()
    with pytest.raises(ValueError, match="embedding of image 3 is not finite"):
        FeatureExtractor(model)([np.zeros((9, 9, 3), np.uint8)] * 5)


def test_batch_size_is_checked(model):
    with pytest.raises(ValueError, match="batch_size must be at least 1, got 0"):
        FeatureExtractor(model, batch_size=0)


def test_precision(model, pictures):
    extractor = FeatureExtractor(model, precision="bf16")
    embeddings = extractor(pictures)
    exact = FeatureExtractor(model)(pictures)
    assert embeddings.dtype == torch.float32
    assert not torch.equal(embeddings, exact)
    assert torch.allclose(embeddings, exact, atol=0.05 * exact.abs().max())
    with pytest.raises(ValueError, match="fp16 needs a GPU"):
        FeatureExtractor(model, precision="fp16", device="cpu")
