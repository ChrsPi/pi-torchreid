"""Whole runs of the trainer on the toy dataset, on the CPU unless a test says otherwise."""

from contextlib import contextmanager
import logging
import math
import os
import random
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import torch
from torch import nn

from pi_torchreid import (
    BACKBONES,
    DATASETS,
    HEADS,
    LOSSES,
    TRAINERS,
    Config,
    Preprocess,
    ReIDOutput,
    Trainer,
    build_model,
    evaluate,
    load_config,
    resume,
    train,
)
from pi_torchreid.checkpoint import load_model, load_training_state
from pi_torchreid.config import save_config
from pi_torchreid.datasets import load_test_datasets
from pi_torchreid.schedule import learning_rate_factor
from pi_torchreid.training import _DataWait

from .conftest import ToyBackbone, toy_run_config

pytestmark = pytest.mark.usefixtures("toy_components")
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
DEVICES = ["cpu", pytest.param("cuda", marks=needs_gpu)]


class Stopped(Exception):  # noqa: N818
    """Stands for whatever ends a program early."""


@contextmanager
def stopped_after(epoch, when="save"):
    """Ends the run inside once it has called ``Trainer.save`` or ``log`` for ``epoch``."""
    original = getattr(Trainer, when)

    def stopping(self, *args):
        original(self, *args)
        if self.epoch == epoch:
            raise Stopped

    with pytest.MonkeyPatch.context() as patch, pytest.raises(Stopped):
        patch.setattr(Trainer, when, stopping)
        yield


def weights(run_dir):
    return load_model(run_dir / "model.safetensors")[0].state_dict()


def assert_same(left, right):
    assert left.keys() == right.keys()
    different = [name for name in left if not torch.equal(left[name], right[name])]
    assert not different


def logged(run_dir):
    """Returns tag -> [(epoch, value), ...], as TensorBoard shows it."""
    events = EventAccumulator(str(run_dir)).Reload()
    return {tag: [(event.step, event.value) for event in events.Scalars(tag)] for tag in events.Tags()["scalars"]}


@pytest.fixture
def add_loss(monkeypatch):
    return lambda name, factory: monkeypatch.setitem(LOSSES._factories, name, factory)


# --- learning ------------------------------------------------------------------------


class AttentionPoolHead(nn.Module):
    """The head of the example package in docs/design/core-api.md."""

    def __init__(self, info, num_classes, queries=4):
        super().__init__()
        self.score = nn.Conv2d(info.patch_dim, queries, 1)
        self.bn = nn.BatchNorm1d(info.patch_dim * queries)
        self.classifier = nn.Linear(info.patch_dim * queries, num_classes, bias=False)

    def forward(self, features):
        weights = self.score(features.patches).flatten(2).softmax(-1)
        parts = weights @ features.patches.flatten(2).transpose(1, 2)
        pooled = parts.flatten(1)
        embedding = self.bn(pooled)
        return ReIDOutput(embedding, {"global": self.classifier(embedding)}, {"global": pooled})


class CameraCentreLoss(nn.Module):
    """The loss of the same package."""

    def forward(self, output, batch):
        x = output.metric_features["global"]
        centres = [x[batch.camids == c].mean(0) for c in batch.camids.unique()]
        return sum((c - x.mean(0)).pow(2).mean() for c in centres) / len(centres)


@pytest.mark.parametrize("device", DEVICES)
def test_a_model_with_a_head_and_loss_from_a_plugin_learns_from_two_datasets(
    toy_data, tmp_path, monkeypatch, add_loss, device
):
    monkeypatch.setitem(HEADS._factories, "attention_pool", AttentionPoolHead)
    add_loss("camera_centre", CameraCentreLoss)
    config = toy_run_config(
        toy_data,
        model={"head": {"name": "attention_pool", "queries": 2}},
        losses=[{"name": "cross_entropy"}, {"name": "triplet"}, {"name": "camera_centre", "weight": 0.1}],
        train={"epochs": 5, "precision": "bf16"},
    )
    config.data.transforms = [{"name": "RandomHorizontalFlip"}]
    config.data.workers = 2

    untrained = evaluate(build_model(config.model, num_classes=12), config)["toy"]
    results = train(config, tmp_path, device=device)
    assert untrained["rank1"] < 0.2
    assert results["toy"]["rank1"] > 0.9
    assert results["toy"]["mAP"] > untrained["mAP"] + 0.3

    model, header = load_model(tmp_path / "model.safetensors")
    assert header.num_classes == 12  # 6 people in each source, although both number them from 1
    assert header.training_data == ["toy", "toy"]
    assert header.results == results
    again = evaluate(model.to(device), config)
    assert again["toy"] == pytest.approx(results["toy"], abs=1e-4)


@pytest.mark.parametrize("workers", [0, 2])
def test_transforms_and_seed_reach_training(toy_data, tmp_path, workers):
    def first_steps(name, seed=1, transforms=()):
        config = toy_run_config(toy_data, train={"seed": seed})
        config.data.transforms, config.data.workers = list(transforms), workers
        trainer = new_trainer(config, tmp_path / name)
        start = {name: value.clone() for name, value in trainer.model.state_dict().items()}
        batches = []
        trainer.training_model = lambda images: batches.append(images.clone()) or trainer.model(images)
        trainer.train_epoch()
        return start, torch.stack(batches), trainer.model.state_dict()

    start, images, end = first_steps("plain")
    for left, right in zip((start, end), first_steps("again")[::2], strict=True):
        assert_same(left, right)

    other_start, other_images, _ = first_steps("seed", seed=2)
    assert not torch.equal(other_start["backbone.conv.weight"], start["backbone.conv.weight"])
    assert not torch.equal(other_images[0], images[0])

    erase = {"name": "random_erase", "p": 1.0}
    same_start, erased, other_end = first_steps("erased", transforms=[erase])
    assert_same(same_start, start)
    changed = (erased != images).any(2).flatten(2).float().mean(2)  # share of each image's pixels
    assert (changed > 0).all() and changed.mean() < 0.6  # the same images, each with a part erased
    assert not torch.equal(other_end["backbone.conv.weight"], end["backbone.conv.weight"])
    other_erased = first_steps("erased_seed", seed=2, transforms=[erase])[1]
    same_places = (erased[0] != images[0]).any(1) == (other_erased[0] != other_images[0]).any(1)
    assert same_places.float().mean() < 0.9  # the seed also decides where


# --- resuming ------------------------------------------------------------------------


def demanding_config(root, **sections):
    """Uses everything that could differ after a break: dropout, augmentation, workers and freezing."""
    config = toy_run_config(
        root,
        **{"model": {"head": {"name": "pcb", "parts": 2}}, "train": {"epochs": 4, "freeze_backbone_epochs": 1}}
        | sections,
    )
    config.data.transforms = [{"name": name} for name in ("RandomHorizontalFlip", "random_crop", "random_erase")]
    config.data.workers = 2
    return config


@pytest.fixture(scope="module")
def whole_runs():
    """Runs that were not interrupted, by device, so that several tests can compare with one."""
    return {}


@pytest.mark.parametrize("stop", [1, 2, 3])
@pytest.mark.parametrize("device", DEVICES)
def test_a_resumed_run_ends_like_an_uninterrupted_one(toy_data, tmp_path_factory, whole_runs, device, stop):
    config = demanding_config(toy_data)
    config.train.precision = "fp16" if device == "cuda" else "fp32"  # fp16 also has a scaler to restore
    if device not in whole_runs:
        folder = tmp_path_factory.mktemp("whole")
        whole_runs[device] = folder, train(config, folder, device=device)
    whole, expected = whole_runs[device]

    folder = tmp_path_factory.mktemp("resumed")
    with stopped_after(stop):
        train(config, folder, device=device)
    assert not (folder / "model.safetensors").exists()
    torch.manual_seed(123)  # another process would not have the old random states either
    np.random.seed(123)
    random.seed(123)

    assert resume(folder / "last.pt", device=device) == expected
    assert_same(weights(folder), weights(whole))
    states = [load_training_state(path / "last.pt").states for path in (folder, whole)]
    assert str(states[0]) == str(states[1])  # optimiser, scaler and random states
    for tag, values in logged(whole).items():
        if not tag.startswith("speed/"):
            assert logged(folder)[tag] == values, tag


class RunningCentre(nn.Module):
    """Pulls features to their average over all steps so far, which it keeps in a buffer."""

    def __init__(self):
        super().__init__()
        self.register_buffer("centre", torch.zeros(()))

    def forward(self, output, batch):
        x = output.embedding
        self.centre.lerp_(x.detach().mean(), 0.05)
        return (x - self.centre).square().mean()


def test_a_loss_that_keeps_something_is_resumed_too(toy_data, tmp_path, add_loss):
    add_loss("running_centre", RunningCentre)
    config = toy_run_config(toy_data, losses=[{"name": "cross_entropy"}, {"name": "running_centre", "weight": 5}])
    train(config, tmp_path / "whole", device="cpu")
    with stopped_after(1):
        train(config, tmp_path / "resumed", device="cpu")
    resume(tmp_path / "resumed" / "last.pt", device="cpu")
    assert_same(weights(tmp_path / "resumed"), weights(tmp_path / "whole"))


@pytest.mark.parametrize("device", DEVICES)
def test_evaluating_while_training_does_not_change_the_result(toy_data, tmp_path, device):
    config = demanding_config(toy_data)
    config.data.eval_transforms = [{"name": "gaussian_noise"}]
    results = train(config, tmp_path / "at_the_end", device=device)
    config.eval.every = 1
    assert train(config, tmp_path / "every_epoch", device=device) == results
    assert_same(weights(tmp_path / "at_the_end"), weights(tmp_path / "every_epoch"))
    assert [step for step, _ in logged(tmp_path / "at_the_end")["eval/toy/mAP"]] == [4]
    assert [step for step, _ in logged(tmp_path / "every_epoch")["eval/toy/mAP"]] == [1, 2, 3, 4]


def test_a_resumed_run_replaces_what_was_logged_after_the_last_save(toy_data, tmp_path):
    config = toy_run_config(toy_data)
    with stopped_after(2, when="log"):  # just before last.pt is saved
        train(config, tmp_path, device="cpu")
    assert load_training_state(tmp_path / "last.pt").epoch == 1
    resume(tmp_path / "last.pt", device="cpu")
    assert [step for step, _ in logged(tmp_path)["loss/total"]] == [1, 2, 3]


def test_resuming_a_finished_run_only_evaluates_again(toy_data, tmp_path):
    results = train(toy_run_config(toy_data), tmp_path, device="cpu")
    trained = weights(tmp_path)
    (tmp_path / "model.safetensors").unlink()  # as if the last evaluation had failed
    assert resume(tmp_path / "last.pt", device="cpu") == results
    assert_same(weights(tmp_path), trained)
    assert [step for step, _ in logged(tmp_path)["loss/total"]] == [1, 2, 3]


def test_only_settings_that_training_does_not_depend_on_may_change_when_resuming(toy_data, tmp_path):
    config = toy_run_config(toy_data)
    whole = tmp_path / "whole"
    train(config, whole, device="cpu")
    run = tmp_path / "run"
    with stopped_after(1):
        train(config, run, device="cpu")

    def edit(*overrides):
        save_config(load_config(run / "config.yaml", overrides), run / "config.yaml")

    edit("optim.lr=0.5", "train.epochs=9", "eval.rerank=true")
    with pytest.raises(ValueError, match=r"no longer has the optim\.lr, train\.epochs that") as error:
        resume(run / "last.pt", device="cpu")
    assert "model.init" in str(error.value)  # says how to train longer

    edit("optim.lr=0.01", "train.epochs=3", "eval.rerank=false", "eval.metric=cosine", "data.workers=1")
    resume(run / "last.pt", device="cpu")
    assert_same(weights(run), weights(whole))
    assert load_model(run / "model.safetensors")[1].metric == "cosine"


def test_a_run_whose_images_changed_is_not_resumed(toy_data, tmp_path):
    config = toy_run_config(toy_data)
    with stopped_after(1):
        train(config, tmp_path, device="cpu")
    state = load_training_state(tmp_path / "last.pt")
    config.data.train = config.data.train[:1]
    with pytest.raises(ValueError, match="12 individuals, but its datasets now have 6"):
        Trainer(config, tmp_path, state=state, device="cpu")


def test_missing_training_images_are_noticed_when_resuming(toy_data, tmp_path):
    """As after moving ``data.root`` to an incomplete copy, in which everyone still has some images."""
    copy = tmp_path / "copy"
    shutil.copytree(toy_data, copy)
    with stopped_after(1):
        train(toy_run_config(toy_data), tmp_path / "run", device="cpu")
    save_config(load_config(tmp_path / "run" / "config.yaml", [f"data.root={copy}"]), tmp_path / "run" / "config.yaml")

    removed = sorted((copy / "toy" / "a" / "train").glob("*_1_*.png"))
    for path in removed:
        path.rename(path.with_suffix(".away"))
    with pytest.raises(ValueError, match=r"trained on 144 images \(.*now have 120 images \(.*same training images"):
        resume(tmp_path / "run" / "last.pt", device="cpu")
    for path in removed:
        path.with_suffix(".away").rename(path)
    resume(tmp_path / "run" / "last.pt", device="cpu")


def test_resuming_leaves_config_yaml_alone_and_explains_an_empty_one(toy_data, tmp_path):
    with stopped_after(1):
        train(toy_run_config(toy_data), tmp_path, device="cpu")
    file = tmp_path / "config.yaml"
    text = "# my notes\n" + file.read_text()
    file.write_text("")
    with pytest.raises(
        ValueError, match=r"config\.yaml is empty\. Delete it to continue with the settings in last\.pt"
    ):
        resume(tmp_path / "last.pt", device="cpu")

    file.unlink()
    with stopped_after(2):
        resume(tmp_path / "last.pt", device="cpu")
    assert load_config(file) == toy_run_config(toy_data)
    file.write_text(text)
    resume(tmp_path / "last.pt", device="cpu")
    assert file.read_text() == text


# --- the folder of a run -------------------------------------------------------------


def test_files_of_a_run(toy_data, tmp_path):
    config = toy_run_config(toy_data)
    train(config, tmp_path / "run", device="cpu")
    names = sorted(path.name.partition(".tfevents")[0] for path in (tmp_path / "run").iterdir())
    assert names == [".lock", "config.yaml", "events.out", "last.pt", "model.safetensors"]
    assert load_config(tmp_path / "run" / "config.yaml") == config
    assert toy_data.encode() not in (tmp_path / "run" / "model.safetensors").read_bytes()
    assert load_training_state(tmp_path / "run" / "last.pt").config.data.root == toy_data


@pytest.mark.parametrize(("name", "advice"), [("last.pt", "resume"), ("model.safetensors", "another folder")])
def test_an_existing_run_is_not_overwritten(toy_data, tmp_path, name, advice):
    (tmp_path / name).write_text("precious")
    with pytest.raises(FileExistsError, match=advice):
        train(toy_run_config(toy_data), tmp_path)
    assert [path.name for path in tmp_path.iterdir()] == [name]
    assert (tmp_path / name).read_text() == "precious"


LOCK = """
import fcntl, sys, time
file = open(sys.argv[1], "w")
fcntl.lockf(file, fcntl.LOCK_EX)
print("locked", flush=True)
time.sleep(60)
"""


@pytest.mark.skipif(os.name == "nt", reason="Windows has no such locks")
def test_two_processes_do_not_train_in_one_folder(toy_data, tmp_path):
    config = toy_run_config(toy_data, train={"epochs": 1})
    lock = tmp_path / ".lock"
    other = subprocess.Popen([sys.executable, "-c", LOCK, lock], stdout=subprocess.PIPE)
    try:
        assert other.stdout.readline() == b"locked\n"
        with pytest.raises(FileExistsError, match="Another process is training in"):
            train(config, tmp_path, device="cpu", before_run=lambda: pytest.fail("too late"))
        assert list(tmp_path.iterdir()) == [lock]
    finally:
        other.kill()
        other.communicate()
    file = lock.stat().st_ino
    assert train(config, tmp_path, device="cpu")  # its lock has gone with it
    assert lock.stat().st_ino == file  # a new file would let two processes lock one each


def test_a_folder_that_was_used_in_the_meantime_is_refused(toy_data, tmp_path, monkeypatch):
    class Slow(Trainer):
        def __init__(self, *args, **options):
            super().__init__(*args, **options)
            (tmp_path / "model.safetensors").write_text("precious")

    monkeypatch.setitem(TRAINERS._factories, "slow", Slow)
    with pytest.raises(FileExistsError, match="already holds a model"):
        train(toy_run_config(toy_data, train={"trainer": "slow"}), tmp_path, device="cpu")
    assert {path.name for path in tmp_path.iterdir()} == {".lock", "model.safetensors"}


def test_a_resumed_run_does_not_replace_newer_progress(toy_data, tmp_path, monkeypatch):
    config = toy_run_config(toy_data, train={"epochs": 3})
    with stopped_after(1):
        train(config, tmp_path, device="cpu")
    build_loader = Trainer.build_loader

    def slowly(self, items):  # while this process is starting, another one trains a further epoch
        monkeypatch.setattr(Trainer, "build_loader", build_loader)
        with stopped_after(2):
            resume(tmp_path / "last.pt", device="cpu")
        return build_loader(self, items)

    monkeypatch.setattr(Trainer, "build_loader", slowly)
    with pytest.raises(FileExistsError, match="Resume again to continue from the newer one"):
        resume(tmp_path / "last.pt", device="cpu", before_run=lambda: pytest.fail("too late"))
    assert load_training_state(tmp_path / "last.pt").epoch == 2
    assert resume(tmp_path / "last.pt", device="cpu")


@pytest.mark.parametrize(
    ("section", "values", "message"),
    [
        ("data", {"root": "missing"}, "missing"),
        ("train", {"batch_size": 1000}, "batch_size"),
        ("optim", {"name": "Adamm"}, "Adamm"),
        ("losses", [], "losses is empty"),
        ("losses", [{"name": "triplet", "margn": 1}], "margn"),
        ("train", {"trainer": "missing"}, "Unknown trainer"),
        ("data", {"eval_transforms": [{"name": "gausian_blur"}]}, "Unknown transform 'gausian_blur'"),
        ("data", {"train": [{"name": "toy", "sources": ["a", "b"], "all_images": True}]}, "24 of the 24 query images"),
    ],
)
def test_mistakes_are_reported_before_anything_is_written(toy_data, tmp_path, section, values, message):
    config = toy_run_config(toy_data).model_dump()
    config[section] = values if section == "losses" else config[section] | values
    with pytest.raises((ValueError, TypeError, FileNotFoundError), match=message):
        train(Config.model_validate(config), tmp_path / "run", device="cpu")
    assert not (tmp_path / "run").exists()


def test_reranking_that_needs_too_much_memory_is_reported_before_training(toy_data, tmp_path, monkeypatch):
    monkeypatch.setattr(os, "sysconf", lambda name: 100)  # a computer with 10 kB of memory
    config = toy_run_config(toy_data, eval={"rerank": True})
    with pytest.raises(MemoryError, match="Set eval.rerank to false"):
        Trainer(config, tmp_path, device="cpu")

    class InParts(type(load_test_datasets(config.data)["toy"])):
        def evaluate(self, query, gallery, distance):
            return {"images": len(gallery)}

    monkeypatch.setitem(DATASETS._factories, "toy", InParts)
    Trainer(config, tmp_path, device="cpu")  # only this dataset knows how much it compares at once


def test_a_run_without_test_datasets(toy_data, tmp_path):
    config = toy_run_config(toy_data, train={"epochs": 1})
    config.data.test = []
    assert train(config, tmp_path, device="cpu") == {}
    assert load_model(tmp_path / "model.safetensors")[1].results == {}


# --- losses and numbers --------------------------------------------------------------


def test_logged_values(toy_data, tmp_path):
    config = toy_run_config(
        toy_data,
        losses=[
            {"name": "cross_entropy", "weight": 0.5},
            {"name": "triplet", "margin": 0.1},
            {"name": "triplet", "margin": 5, "weight": 2},
        ],
        optim={"lr": 0.01, "backbone_lr": 0.001},
    )
    train(config, tmp_path, device="cpu")
    values = {tag: [value for _, value in points] for tag, points in logged(tmp_path).items()}
    assert {tag for tag in values if not tag.startswith("eval/")} == {
        *("loss/total", "loss/cross_entropy", "loss/triplet", "loss/triplet_2", "train/accuracy"),
        *("lr/backbone", "lr/head", "speed/images_per_second", "speed/data_wait"),
    }
    assert all(len(points) == 3 for tag, points in values.items() if not tag.startswith("eval/"))
    parts = [values[f"loss/{name}"] for name in ("cross_entropy", "triplet", "triplet_2")]
    assert values["loss/total"] == pytest.approx([0.5 * a + b + 2 * c for a, b, c in zip(*parts, strict=True)])
    assert values["loss/triplet_2"][0] > values["loss/triplet"][0] + 4  # the margins differ by 4.9
    assert values["lr/head"] == pytest.approx([10 * rate for rate in values["lr/backbone"]])
    assert 0 < values["train/accuracy"][0] < values["train/accuracy"][-1] <= 1
    assert all(0 < share < 1 for share in values["speed/data_wait"])


class Fails(nn.Module):
    """Is finite until it has been called ``after`` times."""

    def __init__(self, after, value=math.nan, in_gradient=False):
        super().__init__()
        self.after, self.value, self.in_gradient = after, value, in_gradient
        self.calls = 0

    def forward(self, output, batch):
        self.calls += 1
        x = output.embedding.sum()
        if self.calls <= self.after:
            return 0 * x
        return (0 * x).sqrt() if self.in_gradient else self.value * x


def new_trainer(config, folder, device="cpu"):
    trainer = Trainer(config, folder, device=device)
    trainer.log = lambda epoch, values: None
    return trainer


@pytest.mark.parametrize("value", [math.nan, math.inf])
@pytest.mark.parametrize("device", DEVICES)
def test_a_loss_that_is_not_finite_stops_the_run_before_weights_change(toy_data, tmp_path, add_loss, device, value):
    add_loss("fails", Fails)
    losses = [{"name": "cross_entropy"}, {"name": "fails", "after": 2}]
    config = toy_run_config(toy_data, losses=losses)
    trainer = new_trainer(config, tmp_path, device)
    trainer.losses["fails"][0].value = value
    seen = []
    trainer.optimizer.register_step_post_hook(lambda *_: seen.append(trainer.model.head.classifier.weight.clone()))
    with pytest.raises(FloatingPointError, match=r"epoch 1, step 3.*loss/fails"):
        trainer.run()
    assert len(seen) == 2
    assert torch.equal(trainer.model.head.classifier.weight, seen[-1])
    assert not (tmp_path / "last.pt").exists()


def test_broken_weights_do_not_replace_a_good_last_pt(toy_data, tmp_path, add_loss):
    """A gradient can overflow although the loss is finite. After the last step of an epoch no loss shows it."""
    loader = new_trainer(toy_run_config(toy_data), tmp_path).loader
    steps = len(loader.epoch(0)) + len(loader.epoch(1))
    add_loss("fails", Fails)
    losses = [{"name": "cross_entropy"}, {"name": "fails", "after": steps - 1, "in_gradient": True}]
    config = toy_run_config(toy_data, losses=losses)
    with pytest.raises(FloatingPointError, match="not finite after epoch 2"):
        train(config, tmp_path, device="cpu")
    state = load_training_state(tmp_path / "last.pt")
    assert state.epoch == 1
    assert all(value.isfinite().all() for value in state.model.state_dict().values())


def test_a_buffer_may_be_infinite_on_purpose_but_not_become_so(toy_data, tmp_path, monkeypatch):
    class MaskedHead(HEADS.get("bnneck")):
        def __init__(self, info, num_classes):
            super().__init__(info, num_classes)
            self.register_buffer("mask", torch.full((3, 3), -math.inf).triu(1))
            self.register_buffer("scale", torch.ones(()))

    monkeypatch.setitem(HEADS._factories, "masked", MaskedHead)
    config = toy_run_config(toy_data, model={"head": {"name": "masked"}}, train={"epochs": 2})
    with stopped_after(1):
        train(config, tmp_path, device="cpu")
    state = load_training_state(tmp_path / "last.pt")
    resume(tmp_path / "last.pt", device="cpu")
    assert weights(tmp_path)["head.mask"].isinf().sum() == 3

    trainer = Trainer(config, tmp_path, state=state, device="cpu")
    trainer.model.head.scale.fill_(math.inf)
    with pytest.raises(FloatingPointError, match=r"head\.scale is not finite after epoch 2"):
        trainer.train_epoch()


@needs_gpu
def test_evaluation_gets_the_memory_that_training_kept(toy_data, tmp_path, monkeypatch):
    trainer = new_trainer(toy_run_config(toy_data), tmp_path, "cuda")
    trainer.train_epoch()
    kept = torch.empty(2**28, device="cuda")
    del kept
    assert torch.cuda.memory_reserved() >= 2**28
    seen = []

    def evaluate(*_args):
        seen.append(torch.cuda.memory_reserved())
        kept = torch.empty(2**28, device="cuda")
        del kept
        return {}

    monkeypatch.setattr("pi_torchreid.training.evaluate", evaluate)
    trainer.evaluate()
    assert max(seen[0], torch.cuda.memory_reserved()) < 2**28


@needs_gpu
def test_fp16_skips_steps_that_overflow_without_holding_back_the_learning_rate(toy_data, tmp_path, caplog):
    caplog.set_level(logging.INFO, "pi_torchreid")
    trainer = new_trainer(toy_run_config(toy_data, train={"precision": "fp16"}), tmp_path, "cuda")
    trainer.scaler = torch.amp.GradScaler("cuda", init_scale=2.0**20)
    trainer.train_epoch()
    steps = len(trainer.loader.epoch(0))
    skipped = caplog.text.count("Gradients overflowed in epoch 1")
    assert 0 < skipped < steps
    state = trainer.optimizer.state[trainer.model.head.classifier.weight]
    assert state["step"] == steps - skipped
    expected = learning_rate_factor(trainer.config.train, (steps - 1) / steps)
    assert trainer.optimizer.param_groups[-1]["lr"] == pytest.approx(0.01 * expected)


@needs_gpu
def test_fp16_stops_when_the_scale_has_collapsed(toy_data, tmp_path, add_loss):
    add_loss("fails", Fails)
    losses = [{"name": "cross_entropy"}, {"name": "fails", "after": 0, "in_gradient": True}]
    config = toy_run_config(toy_data, losses=losses, train={"precision": "fp16", "epochs": 10})
    trainer = new_trainer(config, tmp_path, "cuda")
    before = trainer.model.head.classifier.weight.clone()
    with pytest.raises(FloatingPointError, match="loss scale was already down to 1"):
        trainer.run()
    assert torch.equal(trainer.model.head.classifier.weight, before)


def test_losses_that_cannot_work_are_refused(toy_data, tmp_path, add_loss):
    add_loss("learnable", lambda: nn.Linear(2, 2))
    with pytest.raises(ValueError, match="'learnable' has weights.*belong in the head"):
        Trainer(toy_run_config(toy_data, losses=[{"name": "learnable"}]), tmp_path, device="cpu")

    class PerImage(nn.Module):
        def forward(self, output, batch):
            return output.embedding.sum(1)

    add_loss("per_image", PerImage)
    with pytest.raises(ValueError, match=r"'per_image' must return a scalar tensor, got \[16\]"):
        train(toy_run_config(toy_data, losses=[{"name": "per_image"}]), tmp_path, device="cpu")


def test_precision_must_fit_the_device(toy_data, tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="fp16 needs a GPU"):
        Trainer(toy_run_config(toy_data, train={"precision": "fp16"}), tmp_path, device="cpu")
    if torch.cuda.is_available():
        monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: including_emulation)
        with pytest.raises(ValueError, match="does not support"):
            Trainer(toy_run_config(toy_data, train={"precision": "bf16"}), tmp_path, device="cuda")


# --- freezing and compiling ----------------------------------------------------------


def test_a_frozen_backbone_does_not_change_and_then_learns(toy_data, tmp_path, monkeypatch):
    class PartlyFixed(ToyBackbone):
        def __init__(self, *args, **options):
            super().__init__(*args, **options)
            self.conv.bias.requires_grad_(False)  # for good

    monkeypatch.setitem(BACKBONES._factories, "toy", PartlyFixed)
    config = toy_run_config(toy_data, train={"epochs": 3, "warmup_epochs": 1, "freeze_backbone_epochs": 2})
    trainer = Trainer(config, tmp_path, device="cpu")
    snapshots = [{name: value.clone() for name, value in trainer.model.state_dict().items()}]
    save = trainer.save

    def snapshot():
        save()
        snapshots.append({name: value.clone() for name, value in trainer.model.state_dict().items()})

    trainer.save = snapshot
    trainer.run()

    def changed(epoch):
        before, after = snapshots[epoch - 1 : epoch + 1]
        return {name for name in before if not torch.equal(before[name], after[name])}

    head = {"head.classifier.weight", "head.bn.weight"}
    head |= {f"head.bn.{name}" for name in ("running_mean", "running_var", "num_batches_tracked")}
    backbone = {name for name in snapshots[0] if name.startswith("backbone.")} - {"backbone.conv.bias"}
    assert changed(1) == changed(2) == head  # head.bn.bias is fixed by the head itself
    assert changed(3) == head | backbone

    rates = logged(tmp_path)
    assert [rate for _, rate in rates["lr/backbone"]][:2] == [0, 0]
    assert rates["lr/backbone"][2][1] > 0


@pytest.mark.parametrize("device", DEVICES)
def test_a_compiled_run_saves_the_usual_names_and_evaluates_uncompiled(toy_data, tmp_path, monkeypatch, caplog, device):
    caplog.set_level(logging.INFO, "pi_torchreid")
    real_compile, compiled = torch.compile, []

    def compile_without_generating_code(model):  # generating it takes too long for a test
        compiled.append(model)
        return real_compile(model, backend="eager")

    monkeypatch.setattr(torch, "compile", compile_without_generating_code)
    config = demanding_config(toy_data)
    config.train.compile = True
    with stopped_after(2):
        train(config, tmp_path / "compiled", device=device)
    results = resume(tmp_path / "compiled" / "last.pt", device=device)
    assert len(compiled) == 2
    assert "Training steps use torch.compile, evaluation does not" in caplog.text

    config.train.compile = False
    assert train(config, tmp_path / "plain", device=device) == results
    assert_same(weights(tmp_path / "compiled"), weights(tmp_path / "plain"))


@pytest.mark.slow
@pytest.mark.parametrize("device", DEVICES)
def test_a_run_with_generated_code_can_be_resumed(toy_data, tmp_path, device):
    config = demanding_config(toy_data)
    config.train.compile = True
    results = train(config, tmp_path / "whole", device=device)
    with stopped_after(2):
        train(config, tmp_path / "resumed", device=device)
    shutil.copytree(tmp_path / "resumed", tmp_path / "switched")
    torch.manual_seed(123)
    assert resume(tmp_path / "resumed" / "last.pt", device=device) == results
    assert_same(weights(tmp_path / "resumed"), weights(tmp_path / "whole"))

    # Generated code rounds and draws random numbers in its own way, so this ends differently.
    config.train.compile = False
    save_config(config, tmp_path / "switched" / "config.yaml")
    resume(tmp_path / "switched" / "last.pt", device=device)
    plain, compiled = weights(tmp_path / "switched"), weights(tmp_path / "whole")
    assert plain.keys() == compiled.keys()
    assert all(value.isfinite().all() for value in plain.values())


@needs_gpu
def test_a_backbone_can_ask_for_channels_last(toy_data, tmp_path, monkeypatch):
    monkeypatch.setattr(ToyBackbone, "channels_last", True)
    config = demanding_config(toy_data)  # in fp32, where a GPU does not repeat itself unless told to
    trainer = Trainer(config, tmp_path / "whole", device="cuda")
    results = trainer.run()
    assert trainer.model.backbone.conv.weight.is_contiguous(memory_format=torch.channels_last)
    with stopped_after(2):
        train(config, tmp_path / "resumed", device="cuda")
    assert resume(tmp_path / "resumed" / "last.pt", device="cuda") == results
    assert_same(weights(tmp_path / "resumed"), weights(tmp_path / "whole"))
    assert not torch.backends.cudnn.deterministic  # the caller's setting is back

    # A loaded model has the usual format, in which the GPU rounds differently.
    model = load_model(tmp_path / "whole" / "model.safetensors")[0].cuda()
    assert not model.backbone.conv.weight.is_contiguous(memory_format=torch.channels_last)
    assert evaluate(model, config) == results
    assert model.backbone.conv.weight.is_contiguous(memory_format=torch.channels_last)


# --- waiting for data ----------------------------------------------------------------


@pytest.mark.parametrize(("step", "warnings"), [(1.0, 1), (30.0, 0)])
def test_waiting_for_images_is_reported_once(toy_data, tmp_path, monkeypatch, caplog, step, warnings):
    """On a clock that only reading images, and calculating, move on, so that a busy machine changes nothing."""
    now = 0.0

    def taking(seconds, function):
        def slow(*args):
            nonlocal now
            now += seconds
            return function(*args)

        return slow

    monkeypatch.setattr("pi_torchreid.training.time", SimpleNamespace(perf_counter=lambda: now))
    monkeypatch.setattr(Preprocess, "resize", taking(1.5 / 16, Preprocess.resize))  # 1.5 s for a batch of 16
    monkeypatch.setattr(Trainer, "training_step", taking(step, Trainer.training_step))
    config = toy_run_config(toy_data, train={"epochs": 2})
    config.data.test = []
    train(config, tmp_path, device="cpu")
    assert [value for _, value in logged(tmp_path)["speed/data_wait"]] == pytest.approx([1.5 / (1.5 + step)] * 2)
    messages = [record.message for record in caplog.records if "waiting for images" in record.message]
    assert len(messages) == warnings
    assert all("data.workers (now 0" in message for message in messages)


@needs_gpu
def test_waiting_while_the_gpu_is_busy_does_not_count():
    x = torch.rand(4096, 4096, device="cuda")
    (x @ x).sum().item()
    slept = []

    def batches():
        slept.clear()
        for _ in range(3):
            start = time.perf_counter()
            time.sleep(0.05)
            slept.append(time.perf_counter() - start)  # longer than asked for, on a busy machine
            yield None

    def seconds(work):
        wait = _DataWait(torch.device("cuda"))
        for _ in wait.watch(batches()):
            for _ in range(work):
                x @ x
        torch.cuda.synchronize()
        return sum(wait.seconds()[1:])

    assert seconds(work=0) == pytest.approx(sum(slept[1:]), rel=0.3)
    assert seconds(work=100) < 0.02


# --- other trainers ------------------------------------------------------------------


def test_a_trainer_with_the_documented_constructor_can_be_used(toy_data, tmp_path, monkeypatch):
    class Mine:
        def __init__(self, config, run_dir, *, state, device):
            self.arguments = config, run_dir, state, device

        def run(self):
            return self.arguments

    monkeypatch.setitem(TRAINERS._factories, "mine", Mine)
    config = toy_run_config(toy_data, train={"trainer": "mine"})
    assert train(config, tmp_path, device="cpu") == (config, tmp_path, None, "cpu")


def test_a_trainer_with_two_stages_reuses_the_rest(toy_data, tmp_path, monkeypatch):
    """Like CLIP-ReID: first only the head learns, with one loss, then everything with all of them."""

    class TwoStages(Trainer):
        def start_epoch(self):
            super().start_epoch()
            self.model.backbone.requires_grad_(self.epoch >= 1)

        def compute_losses(self, output, batch):
            values = super().compute_losses(output, batch)
            return values if self.epoch >= 1 else {"loss/total": values["loss/cross_entropy"]}

        def log(self, epoch, values):
            sent.append((epoch, set(values)))

    sent = []
    monkeypatch.setitem(TRAINERS._factories, "two_stages", TwoStages)
    config = toy_run_config(toy_data, train={"trainer": "two_stages"})
    with stopped_after(2):
        train(config, tmp_path, device="cpu")
    results = resume(tmp_path / "last.pt", device="cpu")
    assert results["toy"]["rank1"] > 0.9
    assert [epoch for epoch, _ in sent] == [1, 2, 3, 3]
    assert "loss/triplet" not in sent[0][1]
    assert "loss/triplet" in sent[1][1]
