from dataclasses import asdict
import json

import numpy as np
from PIL import Image
import pytest
import torch

from pi_torchreid.preprocess import Preprocess


@pytest.fixture
def image():
    return Image.fromarray(np.random.default_rng(0).integers(0, 256, (97, 41, 3), dtype=np.uint8))


@pytest.mark.parametrize("interpolation", ["bilinear", "bicubic"])
def test_pixels_are_those_of_pil(image, interpolation):
    """As torchreid trained. By default, the numbers of ImageNet normalise them."""
    pixels = np.asarray(image.resize((128, 256), Image.Resampling[interpolation.upper()])) / 255
    expected = (pixels - (0.485, 0.456, 0.406)) / (0.229, 0.224, 0.225)
    prepared = Preprocess((256, 128), interpolation=interpolation)(image)
    assert prepared.dtype == torch.float32
    assert np.allclose(prepared.permute(1, 2, 0), expected, atol=1e-6)


def test_resize_gives_uint8_at_the_input_size(image):
    preprocess = Preprocess((64, 48), interpolation="bicubic")
    tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1)
    for source in (image, image.convert("L"), image.convert("RGBA"), tensor):
        resized = preprocess.resize(source)
        assert type(resized) is torch.Tensor
        assert resized.dtype == torch.uint8
        assert resized.shape == (3, 64, 48)


@pytest.mark.parametrize("interpolation", ["bilinear", "bicubic"])
def test_shrinking_a_tensor_averages_like_pil(interpolation):
    """Without antialiasing, a fine checkerboard becomes a coarse pattern instead of grey."""
    board = (np.indices((512, 256)).sum(0) % 2 * 255).astype(np.uint8)
    board = np.stack([board] * 3, axis=-1)
    preprocess = Preprocess((60, 28), interpolation=interpolation)
    from_pil = preprocess.resize(Image.fromarray(board)).int()
    from_tensor = preprocess.resize(torch.from_numpy(board).permute(2, 0, 1)).int()
    assert (from_pil - 128).abs().max() < 10
    assert (from_tensor - from_pil).abs().max() <= 2


def test_whole_image_is_kept():
    left_black = np.full((100, 100, 3), 255, dtype=np.uint8)
    left_black[:, :10] = 0
    resized = Preprocess((40, 40)).resize(Image.fromarray(left_black))
    assert resized[:, :, 0].max() == 0


def test_normalize_works_on_a_batch(image):
    preprocess = Preprocess((32, 16), mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    images = torch.stack([preprocess.resize(image), torch.full((3, 32, 16), 255, dtype=torch.uint8)])
    batch = preprocess.normalize(images)
    assert torch.equal(batch[0], preprocess(image))
    assert torch.equal(batch[1], torch.ones(3, 32, 16))
    assert images.dtype == torch.uint8


def test_survives_json():
    preprocess = Preprocess((224, 224), mean=(0.5, 0.4, 0.3), std=(0.1, 0.2, 0.3), interpolation="bicubic")
    assert Preprocess(**json.loads(json.dumps(asdict(preprocess)))) == preprocess


@pytest.mark.parametrize(
    "values",
    [
        {"size": (256,)},
        {"size": (256, 0)},
        {"size": (8, 8), "mean": (0.5,)},
        {"size": (8, 8), "std": (0.1, 0.0, 0.1)},
        {"size": (8, 8), "interpolation": "cubic"},
    ],
)
def test_wrong_values_are_errors(values):
    with pytest.raises(ValueError):
        Preprocess(**values)


def test_tensor_layout_is_checked():
    with pytest.raises(ValueError, match="uint8"):
        Preprocess((8, 8)).resize(torch.rand(3, 8, 8))
    with pytest.raises(ValueError, match="uint8"):
        Preprocess((8, 8)).resize(torch.zeros(8, 8, 3, dtype=torch.uint8))
