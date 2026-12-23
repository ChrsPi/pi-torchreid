import io
import pickle
import random

import numpy as np
from PIL import Image
import pytest
from scipy.ndimage import gaussian_filter
import torch
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as tvf

from pi_torchreid.config import ComponentConfig
from pi_torchreid.registry import TRANSFORMS
from pi_torchreid.transforms import (
    GaussianNoise,
    RandomCrop,
    RandomErase,
    RandomPatch,
    TransformPipeline,
    build_transforms,
)

SIZE = (64, 32)
BILINEAR = Image.Resampling.BILINEAR


def build(name, **options):
    return build_transforms([ComponentConfig(name=name, **options)], SIZE)


@pytest.fixture
def image():
    """Smooth enough for its edges to survive, with noise so that every place is different."""
    y, x = np.mgrid[: SIZE[0], : SIZE[1]]
    pixels = np.stack([3 * y, 5 * x, 2 * (x + y)], -1) + np.random.default_rng(0).integers(0, 40, (*SIZE, 3))
    return torch.from_numpy(pixels.astype(np.uint8)).permute(2, 0, 1).contiguous()


# --- the pipeline ----------------------------------------------------------------------


def draw_from_all_generators(image):
    """Uses each of the three generators that a transform may use."""
    image = image.clone()
    image[0] = torch.randint(0, 256, image.shape[1:])
    image[1] = torch.from_numpy(np.random.randint(0, 256, image.shape[1:]))
    image[2] = random.randint(0, 255)
    return image


def global_states():
    return torch.get_rng_state().tolist(), str(np.random.get_state()), random.getstate()


def test_result_depends_only_on_the_seed(image):
    pipeline = TransformPipeline([draw_from_all_generators], SIZE)
    first = pipeline(image, (1, 0, 5))
    torch.rand(1), np.random.rand(), random.random()
    assert torch.equal(pipeline(image, (1, 0, 5)), first)
    # Neighbouring images, epochs and runs, and the same digits grouped in another way.
    for seed in [(1, 0, 6), (1, 1, 5), (2, 0, 5), (10, 5), (1, 0, 5, 0), (-1, 0, 5)]:
        other = pipeline(image, seed)
        assert all((a != b).any() for a, b in zip(other, first, strict=True)), seed


def test_global_random_states_are_left_alone(image):
    before = global_states()
    TransformPipeline([draw_from_all_generators], SIZE)(image, (1, 0, 0))
    assert global_states() == before

    def fail(image):
        draw_from_all_generators(image)
        raise KeyError("broken")

    with pytest.raises(KeyError):
        TransformPipeline([fail], SIZE)(image, (1, 0, 0))
    assert global_states() == before


def test_cuda_generators_are_left_alone(image):
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    before = torch.cuda.get_rng_state()
    TransformPipeline([draw_from_all_generators], SIZE)(image, (1, 0, 0))
    assert torch.equal(torch.cuda.get_rng_state(), before)


def test_transforms_run_in_the_order_of_the_config(image):
    configs = [ComponentConfig(name="RandomHorizontalFlip", p=1), ComponentConfig(name="rotation", angle=90)]
    square = image[:, :32]
    flipped_first = build_transforms(configs, (32, 32))(square, (0,))
    flipped_last = build_transforms(configs[::-1], (32, 32))(square, (0,))
    assert torch.equal(flipped_first, tvf.rotate(square.flip(-1), 90))
    assert torch.equal(flipped_last, tvf.rotate(square, 90).flip(-1))
    assert not torch.equal(flipped_first, flipped_last)


def test_no_transforms_return_the_image(image):
    assert torch.equal(build_transforms([], SIZE)(image, (0,)), image)


@pytest.mark.parametrize(
    ("name", "options", "gave"),
    [
        ("Grayscale", {}, r"uint8 \[1, 64, 32\]"),
        ("Resize", {"size": [8, 8]}, r"uint8 \[3, 8, 8\]"),
        ("ConvertImageDtype", {}, r"float32"),
        ("FiveCrop", {}, "tuple"),
    ],
)
def test_wrong_results_name_the_transforms(name, options, gave):
    with pytest.raises(ValueError, match=rf"RandomErase, {name} gave .*{gave}"):
        build_transforms([ComponentConfig(name="random_erase"), ComponentConfig(name=name, **options)], SIZE)


def test_transforms_are_tried_out_without_leaving_a_trace():
    seen = []

    def factory():
        images = []
        seen.append(images)
        return lambda image: images.append(image) or image

    state = torch.get_rng_state()
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(TRANSFORMS._factories, "keeps", factory)
        build_transforms([ComponentConfig(name="keeps")], SIZE)
    assert [len(images) for images in seen] == [1, 0]  # the second is the one returned
    assert torch.equal(torch.get_rng_state(), state)


# --- choosing transforms by name -------------------------------------------------------

LIBRARY = [
    ("random_crop", {}),
    ("random_erase", {"p": 1}),
    ("random_patch", {"p": 1, "min_pool_size": 1}),
    ("resolution", {}),
    ("jpeg", {}),
    ("grayscale", {}),
    ("rotation", {}),
    ("gaussian_blur", {}),
    ("gaussian_noise", {}),
    ("brightness", {}),
    ("contrast", {}),
]


@pytest.mark.parametrize(("name", "options"), LIBRARY)
def test_library_transforms_change_the_image_but_not_their_input(image, name, options):
    pipeline = pickle.loads(pickle.dumps(build(name, **options)))  # as workers get it where they do not fork
    before = image.clone()
    results = [pipeline(image, (0, i)) for i in range(5)]
    assert torch.equal(image, before)
    assert not all(torch.equal(result, image) for result in results)


def test_random_probabilities(image):
    for name in ("random_erase", "random_patch"):
        pipeline = build(name, p=0.25, **({"min_pool_size": 1} if name == "random_patch" else {}))
        changed = np.mean([not torch.equal(pipeline(image, (0, i)), image) for i in range(1000)])
        assert 0.2 < changed < 0.3
        assert torch.equal(build(name, p=0)(image, (0,)), image)


def test_torchvision_classes_work_by_name(image):
    assert torch.equal(build("RandomHorizontalFlip", p=1)(image, (0,)), image.flip(-1))
    for name in ("RandAugment", "ColorJitter", "RandomGrayscale"):
        options = {"ColorJitter": {"brightness": 0.5}, "RandomGrayscale": {"p": 1}}.get(name, {})
        assert not torch.equal(build(name, **options)(image, (0,)), image)


def test_torchvision_classes_get_the_input_size(image):
    assert build("RandomResizedCrop")(image, (0,)).shape == image.shape
    assert build("RandomCrop", padding=4)(image, (0,)).shape == image.shape
    with pytest.raises(ValueError, match="RandomCrop gave"):  # a size in the config wins
        build("RandomCrop", size=[8, 8])(image, (0,))


def test_interpolation_can_be_text(image):
    smooth = build("RandomRotation", degrees=[10, 10], interpolation="bilinear")(image, (0,))
    assert torch.equal(smooth, tvf.rotate(image, 10, tvf.InterpolationMode.BILINEAR, fill=0))
    with pytest.raises(ValueError, match="fancy"):
        build("RandomRotation", degrees=10, interpolation="fancy")


@pytest.mark.parametrize("name", ["random_flip", "InterpolationMode", "functional", "torch"])
def test_unknown_names_list_the_choices(name):
    with pytest.raises(ValueError, match=f"'{name}'.*random_crop, random_erase.*torchvision"):
        build(name)


@pytest.mark.parametrize("name", ["random_erase", "grayscale", "RandomHorizontalFlip"])
def test_unknown_options_are_errors(name):
    with pytest.raises(TypeError, match=f"transform '{name}'.*probability"):
        build(name, probability=1)


@pytest.mark.parametrize(
    ("name", "options"),
    [
        ("random_crop", {"scale": 1}),
        ("random_erase", {"p": 1.5}),
        ("random_erase", {"scale": [0.4, 0.02]}),
        ("random_erase", {"scale": [0.1, 1.2]}),
        ("random_erase", {"ratio": [0, 1]}),
        ("random_erase", {"colour": [124, 116, 104]}),
        ("random_erase", {"colour": [0.5]}),
        ("random_patch", {"p": -1}),
        ("random_patch", {"p_flip": 2}),
        ("random_patch", {"pool_size": 50}),  # less than it needs to start
        ("random_patch", {"area": [0.5, 0.1]}),
        ("random_patch", {"min_ratio": 3}),
        ("resolution", {"scale": 1}),
        ("jpeg", {"quality": 0}),
        ("gaussian_blur", {"sigma": 0}),
        ("gaussian_noise", {"std": -0.1}),
        ("brightness", {"factor": -1}),
        ("contrast", {"factor": -1}),
    ],
)
def test_wrong_options_are_errors(name, options):
    with pytest.raises(ValueError):
        build(name, **options)


# --- what each one does ----------------------------------------------------------------


def test_random_crop_takes_every_part_equally_often():
    image = torch.randint(0, 256, (3, 16, 8), dtype=torch.uint8)
    enlarged = tvf.resize(image, [24, 12])
    parts = {enlarged[:, y : y + 16, x : x + 8].numpy().tobytes(): (y, x) for y in range(9) for x in range(5)}
    pipeline = TransformPipeline([RandomCrop(1.5)], (16, 8))
    seen = [parts[pipeline(image, (0, i)).numpy().tobytes()] for i in range(4500)]
    counts = [seen.count(part) for part in parts.values()]
    assert min(counts) > 60 and max(counts) < 150  # 100 on average


def test_random_erase_covers_one_rectangle_within_its_limits():
    image = torch.full((3, *SIZE), 255, dtype=torch.uint8)
    pipeline = TransformPipeline([RandomErase(p=1, scale=(0.1, 0.3), ratio=(0.5, 2), colour=(0, 0.5, 1))], SIZE)
    for i in range(200):
        erased = pipeline(image, (0, i))
        rows, columns = torch.where(erased[0] != 255)
        height, width = rows.max() - rows.min() + 1, columns.max() - columns.min() + 1
        assert len(rows) == height * width
        assert erased[:, rows[0], columns[0]].tolist() == [0, 128, 255]
        assert 0.08 < height * width / (SIZE[0] * SIZE[1]) < 0.32
        assert 0.45 < height / width < 2.2


def test_random_patch_pastes_from_earlier_images():
    pipeline = TransformPipeline([RandomPatch(p=1, min_pool_size=10, p_rotate=0)], SIZE)
    results = [pipeline(torch.full((3, *SIZE), i, dtype=torch.uint8), (0, i)) for i in range(100)]
    assert all((result == i).all() for i, result in enumerate(results[:9]))
    assert all((result <= i).all() for i, result in enumerate(results))
    assert sum((result < i).any().item() for i, result in enumerate(results)) > 70


def test_noise_has_the_given_strength():
    grey = torch.full((3, 200, 200), 128, dtype=torch.uint8)
    noise = TransformPipeline([GaussianNoise(0.1)], (200, 200))(grey, (0,)).float() - 128
    assert abs(noise.mean()) < 0.5
    assert 25 < noise.std() < 26  # a tenth of 255
    white = TransformPipeline([GaussianNoise(0.1)], (200, 200))(grey.fill_(255), (0,))
    assert white.min() > 100  # values are limited, and do not start again from 0


def test_random_erase_by_default(image):
    """What the paper and torchreid use, in the average colour of ImageNet."""
    published = v2.RandomErasing(0.5, scale=(0.02, 0.4), ratio=(0.3, 3.3), value=[124, 116, 104])
    for seed in range(50):
        torch.manual_seed(seed)
        expected = published(image)
        torch.manual_seed(seed)
        assert torch.equal(RandomErase()(image), expected)


def test_random_patch_shapes_and_changes():
    """Every image is black after 100 that get brighter from left to right."""
    ramp = torch.arange(100, 100 + 4 * SIZE[1], 4, dtype=torch.uint8).expand(3, *SIZE)
    shapes, flipped, turned = [], [], []
    for seed in range(300):
        random.seed(seed)
        patch = RandomPatch(p=1)
        for _ in range(100):
            patch(ramp)
        pasted = patch(torch.zeros_like(ramp))[0]
        rows, columns = torch.where(pasted > 0)
        if not len(rows):  # the piece was from the black image itself
            continue
        box = pasted[rows.min() : rows.max() + 1, columns.min() : columns.max() + 1]
        turned.append(bool((box == 0).any() or (box != box[:1]).any()))
        if not turned[-1]:
            shapes.append(box.shape)
            flipped.append(bool(box[0, 0] > box[0, -1]))
    areas = [height * width / (SIZE[0] * SIZE[1]) for height, width in shapes]
    assert 0.005 < min(areas) < 0.05 and 0.4 < max(areas) < 0.52
    ratios = [height / width for height, width in shapes if min(height, width) > 4]
    assert min(ratios) < 0.5 and max(ratios) > 5
    assert 0.35 < np.mean(flipped) < 0.6
    assert 0.3 < np.mean(turned) < 0.6  # half of them, by up to 10 degrees, of which small ones do not show


def as_pil(change):
    return lambda image: tvf.pil_to_tensor(change(tvf.to_pil_image(image)))


def as_floats(change):
    return lambda image: torch.as_tensor(change(image.double())).clamp(0, 255)


def compressed(image):
    file = io.BytesIO()
    image.save(file, "JPEG", quality=50)
    return Image.open(file).convert("RGB")


def grey(image):
    return torch.einsum("chw,c->hw", image, torch.tensor([0.299, 0.587, 0.114]).double())


@pytest.mark.parametrize(
    ("name", "expected", "tolerance"),
    [
        ("jpeg", as_pil(compressed), 2),  # PIL and torchvision may contain different versions of libjpeg
        ("resolution", as_pil(lambda image: image.resize((16, 32), BILINEAR).resize((32, 64), BILINEAR)), 2),
        ("grayscale", as_floats(lambda image: grey(image).expand(3, -1, -1)), 1.1),
        ("rotation", as_pil(lambda image: image.rotate(10)), 0),
        ("gaussian_blur", as_floats(lambda image: gaussian_filter(image, (0, 2, 2), mode="mirror", truncate=3)), 1),
        ("brightness", as_floats(lambda image: 0.7 * image), 1),
        ("contrast", as_floats(lambda image: 0.5 * image + 0.5 * grey(image).mean()), 1),
    ],
)
def test_degradations_by_default(image, name, expected, tolerance):
    difference = np.abs(np.asarray(expected(image), dtype=float) - build(name)(image, (0,)).numpy())
    assert difference.max() <= tolerance
