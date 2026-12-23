from collections import Counter
import gc
import os
import random
import time

import numpy as np
from PIL import Image
import pytest
import torch

from pi_torchreid.config import SamplerConfig
from pi_torchreid.loading import TrainingLoader, evaluation_loader, to_device
from pi_torchreid.preprocess import Preprocess
from pi_torchreid.samplers import build_sampler
from pi_torchreid.transforms import TransformPipeline

PREPROCESS = Preprocess((32, 16), mean=(0.5, 0.4, 0.3), std=(0.1, 0.2, 0.3))
BATCH_SIZE = 6


@pytest.fixture(scope="module")
def items(tmp_path_factory):
    """50 images of different sizes, formats and colour modes: 5 individuals and 2 cameras."""
    folder = tmp_path_factory.mktemp("images")
    generator = np.random.default_rng(0)
    items = []
    for i in range(50):
        shape = (*generator.integers(10, 60, 2), 3)
        image = Image.fromarray(generator.integers(0, 256, shape, dtype=np.uint8))
        path = folder / f"{i}.{'png' if i % 3 else 'jpg'}"
        image.convert("L" if i % 10 == 9 else "RGB").save(path)
        items.append((str(path), i % 5, i % 2, 7))
    return items


def random_colours(image):
    """Uses each of the three generators that a transform may use."""
    image = image.clone()
    image[0, 0] = torch.randint(0, 256, image.shape[2:])
    image[1, 0] = torch.from_numpy(np.random.randint(0, 256, image.shape[2:]))
    image[2, 0] = random.randint(0, 255)
    return image


def process_number(image):
    """Writes down which process this is, in the first four values."""
    image = image.clone()
    image[0, 0, :4] = torch.tensor(list(os.getpid().to_bytes(4, "little")))
    return image


def training_loader(items, workers=0, transform=random_colours, seed=3, **options):
    return TrainingLoader(
        items,
        build_sampler(SamplerConfig(name="random"), items, BATCH_SIZE, seed),
        PREPROCESS,
        TransformPipeline([transform], PREPROCESS.size),
        workers=workers,
        seed=seed,
        **options,
    )


def contents(batches):
    return [(b.images.tolist(), b.pids.tolist(), b.camids.tolist(), b.dsetids.tolist(), b.paths) for b in batches]


def global_states():
    return torch.get_rng_state().tolist(), str(np.random.get_state()), random.getstate()


# --- training --------------------------------------------------------------------------


def test_batches_hold_the_images_and_labels_the_sampler_chose(items):
    sampler = build_sampler(SamplerConfig(name="random"), items, BATCH_SIZE, 3)
    loader = TrainingLoader(items, sampler, PREPROCESS, TransformPipeline([], (32, 16)), workers=0, seed=3)
    batches = loader.epoch(4)
    assert len(batches) == 8
    for batch, chosen in zip(batches, sampler.batches(4), strict=True):
        assert batch.images.dtype == torch.uint8
        assert batch.images.shape == (BATCH_SIZE, 3, 32, 16)
        assert batch.pids.dtype == batch.camids.dtype == batch.dsetids.dtype == torch.int64
        labels = zip(batch.paths, batch.pids.tolist(), batch.camids.tolist(), batch.dsetids.tolist(), strict=True)
        assert list(labels) == [items[index] for index in chosen]
        for image, index in zip(batch.images, chosen, strict=True):
            assert torch.equal(image, PREPROCESS.resize(Image.open(items[index][0])))


@pytest.fixture(scope="module")
def expected(items):
    """Three epochs, read without workers."""
    loader = training_loader(items)
    return [contents(loader.epoch(epoch)) for epoch in range(3)]


@pytest.mark.parametrize("workers", [2, 5])
def test_the_number_of_workers_changes_nothing(items, expected, workers):
    loader = training_loader(items, workers)
    assert [contents(loader.epoch(epoch)) for epoch in range(3)] == expected


@pytest.mark.parametrize("workers", [0, 2])
def test_an_epoch_does_not_depend_on_what_was_read_before(items, expected, workers):
    loader = training_loader(items, workers)
    assert contents(loader.epoch(2)) == expected[2]
    next(iter(loader.epoch(0)))  # an epoch that is not finished
    assert contents(loader.epoch(1)) == expected[1]


def test_every_use_of_an_image_is_transformed_differently(items, expected):
    assert contents(training_loader(items, seed=4).epoch(0)) != expected[0]
    copies = [items[0]] * 12  # the same image in every position
    first, second = (contents(training_loader(copies).epoch(epoch)) for epoch in (0, 1))
    images = [str(image) for batch in first + second for image in batch[0]]
    assert len(set(images)) == 24


@pytest.mark.parametrize("workers", [0, 2])
def test_global_random_states_are_left_alone(items, workers):
    before = global_states()
    loader = training_loader(items, workers)
    for epoch in range(2):
        list(loader.epoch(epoch))
    list(evaluation_loader(items, PREPROCESS, batch_size=20, workers=workers, seed=0))
    assert global_states() == before


def test_workers_live_as_long_as_the_loader(items):
    def processes(batches):
        return {bytes(image[0, 0, :4].tolist()) for batch in batches for image in batch.images}

    loader = training_loader(items, 2, process_number)
    first = processes(loader.epoch(0))
    assert len(first) == 2
    assert os.getpid().to_bytes(4, "little") not in first
    assert processes(loader.epoch(1)) == first


@pytest.mark.parametrize("fails", [False, True])
def test_workers_stop_at_once_when_the_loader_is_part_of_a_cycle(items, fails):
    """A trainer often is, and PyTorch would then wait 5 seconds for every worker."""

    def fail(image):
        raise ValueError("broken")

    def use_loader():
        trainer = {"loader": training_loader(items, 1, fail if fails else random_colours)}
        trainer["trainer"] = trainer
        try:
            list(trainer["loader"].epoch(0))
        except ValueError:
            assert fails

    gc.collect()
    use_loader()
    start = time.monotonic()
    gc.collect()
    assert time.monotonic() - start < 4


# --- evaluation ------------------------------------------------------------------------


@pytest.mark.parametrize("workers", [0, 2])
def test_evaluation_reads_every_image_once_in_order(items, workers):
    batches = list(evaluation_loader(items, PREPROCESS, batch_size=20, workers=workers, seed=0))
    assert [len(batch.images) for batch in batches] == [20, 20, 10]
    assert [path for batch in batches for path in batch.paths] == [item[0] for item in items]
    assert torch.cat([batch.pids for batch in batches]).tolist() == [item[1] for item in items]
    images = torch.cat([batch.images for batch in batches])
    assert torch.equal(images, torch.stack([PREPROCESS.resize(Image.open(item[0])) for item in items]))


def test_evaluation_transforms_do_not_depend_on_batches(items):
    pipeline = TransformPipeline([random_colours], PREPROCESS.size)
    images = [
        torch.cat([batch.images for batch in evaluation_loader(items, PREPROCESS, pipeline, seed=seed, **options)])
        for seed, options in [
            (5, {"batch_size": 7, "workers": 0}),
            (5, {"batch_size": 20, "workers": 2}),
            (6, {"batch_size": 20, "workers": 0}),
        ]
    ]
    assert torch.equal(images[0], images[1])
    assert not torch.equal(images[0], images[2])


def test_evaluation_of_nothing_is_empty():
    assert list(evaluation_loader([], PREPROCESS, batch_size=20, workers=2, seed=0)) == []


# --- errors ----------------------------------------------------------------------------


@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("damage", ["missing", "not an image", "empty", "cut short"])
def test_unreadable_images_are_named(items, tmp_path, workers, damage):
    path = tmp_path / "bad.jpg"
    if damage == "not an image":
        path.write_text("hello")
    elif damage == "empty":
        path.touch()
    elif damage == "cut short":
        with open(items[0][0], "rb") as file:
            data = file.read()
        path.write_bytes(data[: len(data) // 2])
    broken = [*items[:3], (str(path), 0, 0, 0)]
    message = ""
    try:
        list(evaluation_loader(broken, PREPROCESS, batch_size=2, workers=workers, seed=0))
    except OSError as error:
        message = str(error)
        error.__traceback__ = None  # ends a reference cycle, for which PyTorch would wait 10 seconds
    assert f"Cannot read the image {path}" in message


# --- the device ------------------------------------------------------------------------

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"))]


@pytest.mark.parametrize("device", DEVICES)
def test_to_device_normalises_there(items, device):
    batch = next(iter(evaluation_loader(items, PREPROCESS, batch_size=4, workers=0, seed=0)))
    moved = to_device(batch, torch.device(device), PREPROCESS)
    tensors = (moved.images, moved.pids, moved.camids, moved.dsetids)
    assert {tensor.device.type for tensor in tensors} == {device}
    expected = torch.stack([PREPROCESS(Image.open(item[0])) for item in items[:4]])
    assert moved.images.dtype == torch.float32
    assert torch.allclose(moved.images.cpu(), expected, atol=1e-6)
    assert moved.pids.tolist() == [0, 1, 2, 3]
    assert moved.paths == batch.paths
    assert batch.images.dtype == torch.uint8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("workers", [0, 2])
def test_pinned_memory(items, workers):
    for loader in (
        training_loader(items, workers, pin_memory=True).epoch(0),
        evaluation_loader(items, PREPROCESS, batch_size=20, workers=workers, seed=0, pin_memory=True),
    ):
        assert Counter(batch.images.is_pinned() for batch in loader) == {True: len(loader)}
