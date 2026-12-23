from collections import Counter
import random
import time

import numpy as np
import pytest
import torch

from pi_torchreid.config import SamplerConfig
from pi_torchreid.samplers import build_sampler


def make_items(images_per_pid, cameras=4, datasets=2):
    """Individuals with the given numbers of images. Cameras are 10, 11, ... and belong to datasets."""
    pids = [pid for pid, count in enumerate(images_per_pid) for _ in range(count)]
    return [(f"{i}.jpg", pid, 10 + i % cameras, i % cameras % datasets) for i, pid in enumerate(pids)]


def sampler(name, items, batch_size=8, seed=1, **options):
    return build_sampler(SamplerConfig(name=name, **options), items, batch_size, seed)


ITEMS = make_items([1, 2, 3, 4, 5, 8, 9, 13, 20, 40])
OPTIONS = {
    "random": {},
    "identity": {},
    "domain": {"cameras_per_batch": 2},
    "dataset": {"datasets_per_batch": 2},
}


@pytest.mark.parametrize("name", OPTIONS)
def test_batches_depend_only_on_seed_and_epoch(name):
    first = sampler(name, ITEMS, **OPTIONS[name])
    epochs = [first.batches(epoch) for epoch in range(3)]
    states = torch.get_rng_state().tolist(), str(np.random.get_state()), random.getstate()
    # Another sampler that starts at the last epoch, as after resuming.
    assert sampler(name, ITEMS, **OPTIONS[name]).batches(2) == epochs[2]
    assert states == (torch.get_rng_state().tolist(), str(np.random.get_state()), random.getstate())
    assert first.batches(0) == epochs[0]
    assert epochs[0] != epochs[1] != epochs[2]
    for seed in (2, -1):
        assert sampler(name, ITEMS, seed=seed, **OPTIONS[name]).batches(0) != epochs[0]


@pytest.mark.parametrize("name", OPTIONS)
def test_batches_are_full_lists_of_positions(name):
    for epoch in range(20):
        batches = sampler(name, ITEMS, **OPTIONS[name]).batches(epoch)
        assert batches
        assert all(len(batch) == 8 for batch in batches)
        assert all(type(index) is int and 0 <= index < len(ITEMS) for batch in batches for index in batch)


def test_random_uses_every_image_once_but_for_the_last_incomplete_batch():
    batches = sampler("random", ITEMS, batch_size=10).batches(0)
    used = sum(batches, [])
    assert len(used) == len(set(used)) == 100  # of 105


def test_identity_batches_have_different_individuals_with_equally_many_images():
    for epoch in range(50):
        batches = sampler("identity", ITEMS, batch_size=12, images_per_id=3).batches(epoch)
        for batch in batches:
            assert sorted(Counter(ITEMS[index][1] for index in batch).values()) == [3, 3, 3, 3]
        used = Counter(index for batch in batches for index in batch)
        repeated = {ITEMS[index][1] for index, count in used.items() if count > 1}
        assert repeated <= {0, 1}  # only those with fewer than 3 images


def test_identity_epoch_ends_when_too_few_individuals_are_left():
    # Groups of 2: ten individuals with one group, one with ten. A batch takes two individuals.
    items = make_items([2] * 10 + [20])
    for epoch in range(50):
        batches = sampler("identity", items, batch_size=4, images_per_id=2).batches(epoch)
        groups = Counter(items[index][1] for batch in batches for index in batch)
        left = {pid: 10 // (1 if pid == 10 else 10) - groups[pid] // 2 for pid in range(11)}
        assert sum(count > 0 for count in left.values()) < 2


def test_identity_accepts_more_places_than_images():
    batches = sampler("identity", make_items([1, 1, 1, 1]), batch_size=16).batches(0)
    assert [Counter(batch) for batch in batches] == [{0: 4, 1: 4, 2: 4, 3: 4}]


@pytest.mark.parametrize(("name", "label"), [("domain", 2), ("dataset", 3)])
def test_source_batches_have_equally_many_images_of_each(name, label):
    items = make_items([50] * 6, cameras=5, datasets=3)
    options = {"domain": {"cameras_per_batch": 2}, "dataset": {"datasets_per_batch": 2}}[name]
    chosen = Counter()
    for epoch in range(20):
        batches = sampler(name, items, **options).batches(epoch)
        for batch in batches:
            assert sorted(Counter(items[index][label] for index in batch).values()) == [4, 4]
        used = Counter(index for batch in batches for index in batch)
        assert max(used.values()) == 1
        chosen.update(items[index][label] for index in used)
        # Some source is used up, but none was asked for more than it has.
        sizes = Counter(item[label] for item in items)
        used_of = Counter(items[index][label] for index in used)
        assert min(sizes[source] - used_of[source] for source in sizes) < 4
    assert len(chosen) == len({item[label] for item in items})


@pytest.mark.parametrize(
    ("name", "items", "options", "message"),
    [
        ("random", make_items([3]), {}, "8.*3 training images"),
        ("identity", make_items([9, 9]), {"images_per_id": 3}, "images_per_id.*divides"),
        ("identity", make_items([9, 9]), {"images_per_id": 0}, "images_per_id.*divides"),
        ("identity", make_items([9, 9]), {"images_per_id": 2.0}, "whole number"),
        ("identity", make_items([9, 9]), {"images_per_id": 8}, "at least twice"),
        ("identity", make_items([20]), {}, "needs 2 individuals, but there are 1"),
        ("domain", make_items([40]), {"cameras_per_batch": 3}, "cameras_per_batch.*divides"),
        ("domain", make_items([40]), {"cameras_per_batch": 8}, "has only 4"),
        ("domain", make_items([10]), {"cameras_per_batch": 2}, "camera 12 has only 2"),
        ("dataset", make_items([40]), {"datasets_per_batch": 4}, "has only 2"),
    ],
)
def test_impossible_batches_are_errors_from_the_start(name, items, options, message):
    with pytest.raises(ValueError, match=message):
        sampler(name, items, **options)


def test_options_are_checked():
    with pytest.raises(TypeError, match="cameras_per_batch"):
        sampler("domain", ITEMS)
    with pytest.raises(TypeError, match="sampler 'identity'.*images_per_id"):
        sampler("identity", ITEMS, num_instances=4)


@pytest.mark.parametrize("name", OPTIONS)
def test_large_datasets_are_fast(name):
    items = [(f"{i}.jpg", i % 8000, i % 60, i % 3) for i in range(200_000)]
    built = sampler(name, items, batch_size=64, **OPTIONS[name])
    start = time.process_time()
    assert len(built.batches(0)) > 100
    # About 0.1 s.
    assert time.process_time() - start < 2


# --- the probabilities, compared with the plainest way to write the samplers -------------


def simple_identity_epoch(images_per_id=4, ids_per_batch=2):
    groups = {}
    for pid in {item[1] for item in ITEMS}:
        images = [index for index, item in enumerate(ITEMS) if item[1] == pid]
        if len(images) < images_per_id:
            images = random.choices(images, k=images_per_id)
        random.shuffle(images)
        full = len(images) // images_per_id * images_per_id
        groups[pid] = [images[start : start + images_per_id] for start in range(0, full, images_per_id)]
    epoch = []
    while len(groups) >= ids_per_batch:
        for pid in random.sample(sorted(groups), ids_per_batch):
            epoch += groups[pid].pop()
            if not groups[pid]:
                del groups[pid]
    return epoch


def simple_domain_epoch(cameras_per_batch=2, images_per_camera=4):
    left = {camera: [index for index, item in enumerate(ITEMS) if item[2] == camera] for camera in range(10, 14)}
    epoch = []
    while min(map(len, left.values())) >= images_per_camera:
        for camera in random.sample(sorted(left), cameras_per_batch):
            chosen = random.sample(left[camera], images_per_camera)
            left[camera] = [index for index in left[camera] if index not in chosen]
            epoch += chosen
    return epoch


@pytest.mark.parametrize(("name", "simple"), [("identity", simple_identity_epoch), ("domain", simple_domain_epoch)])
def test_images_are_chosen_with_the_right_probabilities(name, simple):
    """How often each image is used, and the length of an epoch, over many epochs."""
    random.seed(0)
    new, epochs = sampler(name, ITEMS, **OPTIONS[name]), 3000
    simple_epochs = [simple() for _ in range(epochs)]
    new_epochs = [sum(new.batches(epoch), []) for epoch in range(epochs)]
    lengths = [np.array([len(epoch) for epoch in lists]) / 8 for lists in (simple_epochs, new_epochs)]
    assert set(lengths[0]) == set(lengths[1])
    assert abs(lengths[0].mean() - lengths[1].mean()) < 5 * lengths[0].std() * (2 / epochs) ** 0.5
    uses = [np.bincount(sum(lists, []), minlength=len(ITEMS)) / epochs for lists in (simple_epochs, new_epochs)]
    assert np.abs(uses[0] - uses[1]).max() < 0.08
