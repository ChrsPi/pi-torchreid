"""The command line, mostly in this process, on the toy dataset."""

import json
import logging
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
import pytest
import torch
from torch import nn
from torch.optim import lr_scheduler
from torch.utils.data import get_worker_info

from pi_torchreid import DATASETS, HEADS, LOSSES, TRANSFORMS, Trainer, build_model, train
from pi_torchreid.checkpoint import load_model
from pi_torchreid.cli import main
from pi_torchreid.config import ModelConfig, load_config, recipe_names, save_config
from pi_torchreid.schedule import learning_rate_factor
from tests.check_installed import SMALL, hear_ctrl_c, make_images

from .conftest import ToyHead, toy_run_config

pytestmark = pytest.mark.usefixtures("toy_components")
CPU = ("--device", "cpu")


@pytest.fixture
def folder(toy_data, tmp_path, monkeypatch):
    """The current folder, with a config of the toy dataset in ``toy.yaml``."""
    monkeypatch.chdir(tmp_path)
    save_config(toy_run_config(toy_data), "toy.yaml")
    return tmp_path


@pytest.fixture
def run(folder, capsys):
    """Runs a command; returns its exit code, what it printed for programs, and its messages."""

    def run(*arguments):
        capsys.readouterr()
        code = main([str(argument) for argument in arguments])
        return code, *capsys.readouterr()

    return run


def interrupt_after(monkeypatch, epoch):
    save = Trainer.save

    def stopping(self):
        save(self)
        if self.epoch == epoch:
            raise KeyboardInterrupt

    monkeypatch.setattr(Trainer, "save", stopping)


# --- a whole path --------------------------------------------------------------------


def test_from_training_to_using_a_model(run, folder, toy_data):
    with pytest.MonkeyPatch.context() as patch:
        interrupt_after(patch, epoch=1)
        code, out, messages = run("train", "--config", "toy.yaml", *CPU)
    assert code == 130
    assert out == ""
    assert "Traceback" not in messages
    command = re.search(r"Continue .* with: pi-torchreid (.*)", messages)[1]
    assert command == "train --resume runs/toy/last.pt --device cpu"

    code, out, messages = run(*shlex.split(command))
    assert code == 0
    assert "input 32x16, continuing after epoch 1" in messages
    results = json.loads(out)
    assert results == train(toy_run_config(toy_data), folder / "whole", device="cpu")

    log = (folder / "runs" / "toy" / "train.log").read_text(encoding="utf-8")
    assert re.findall(r"Epoch (\d) of 3:", log) == ["1", "2", "3"]
    assert log.endswith(messages)  # of the resumed run, each once
    assert log.count("Training on toy: ") == 4  # two datasets, twice; also what came before the folder was made
    for expected in ("toy (width=32) with head bnneck", "images_per_second", "mAP", "runs/toy/model.safetensors"):
        assert expected in log

    code, out, messages = run(
        *("eval", "--weights", "runs/toy/model.safetensors", *CPU, f"data.root={toy_data}"),
        *("eval.batch_size=7", "data.test=[{name: toy, sources: [b]}, {name: toy, sources: [a, b]}]"),
    )
    assert code == 0
    assert "embedded" in messages
    scores = json.loads(out)
    assert list(scores) == ["toy", "toy_2"]
    assert scores["toy_2"] == pytest.approx(results["toy"], abs=1e-4)

    images = folder / "crops"
    shutil.copytree(f"{toy_data}/toy/a", images)
    code, out, messages = run(
        *("extract", "--weights", "runs/toy/model.safetensors", "--images", images, "--out", "new/features.npz"),
        *("--workers", 1, "--precision", "bf16", *CPU),
    )
    assert (code, out) == (0, "")
    assert "euclidean distance" in messages
    with np.load(folder / "new" / "features.npz") as features:
        assert features["embeddings"].shape == (123, 64)

    code, out, messages = run("train", "--config", "toy.yaml", *CPU)
    assert code == 1
    assert "runs/toy already holds a run. It can be resumed from runs/toy/last.pt" in messages
    assert (folder / "runs" / "toy" / "train.log").read_text(encoding="utf-8") == log


def test_benchmark(run, monkeypatch):
    monkeypatch.setattr("pi_torchreid.benchmarking._SECONDS", 0.01)
    code, out, messages = run(
        "benchmark", "--config", "toy.yaml", *CPU, "train.batch_size=8", "model.backbone.width=16"
    )
    assert code == 0
    values = json.loads(out)
    assert (values["batch_size"], values["embedding_size"], values["training_memory_gb"]) == (8, 32, None)
    assert "images/s" in messages


def test_export(run, folder):
    pytest.importorskip("onnxscript")
    onnxruntime = pytest.importorskip("onnxruntime")
    if torch.__version__ < (2, 8):
        pytest.skip("needs a newer PyTorch")
    assert run("train", "--config", "toy.yaml", *CPU, "train.epochs=1")[0] == 0
    weights = "runs/toy/model.safetensors"
    code, out, messages = run("export", "--weights", weights, "--out", "new/model.onnx")
    assert (code, out) == (0, "")
    assert re.search("Wrote new/model.onnx for uint8 RGB images of 32x16, resized with bilinear", messages)
    assert messages.count("\n") == 1
    session = onnxruntime.InferenceSession(folder / "new" / "model.onnx", providers=["CPUExecutionProvider"])
    assert session.get_modelmeta().custom_metadata_map["metric"] == "euclidean"

    code, _, messages = run("export", "--weights", weights, "--out", weights)
    assert code == 1
    assert "must end in .onnx" in messages and "Traceback" not in messages


def test_convert(run, folder):
    config = ModelConfig(init="random", backbone={"name": "osnet_x0_25"}, head={"name": "linear"})
    state = build_model(config, num_classes=5).state_dict()
    torch.save({name.partition(".")[2]: value for name, value in state.items()}, folder / "old.pth")
    arguments = "convert old.pth --arch osnet_x0_25 --out new.safetensors --input-size 64 32 --metric cosine"
    code, out, messages = run(*arguments.split(), "--mean", 0.5, 0.5, 0.5)
    assert (code, out) == (0, "")
    assert "Assumed std=(0.229, 0.224, 0.225)" in messages
    header = load_model(folder / "new.safetensors")[1]
    assert (header.num_classes, header.metric) == (5, "cosine")
    assert (header.preprocess.size, header.preprocess.mean) == ((64, 32), (0.5, 0.5, 0.5))

    for wrong, message in (
        ("old.pth --arch osnet_x0_25 --out old.pth", "must end in .safetensors"),
        ("old.pth --arch osnet_x0_5 --out x.safetensors", "is not a 'osnet_x0_5' checkpoint.* size mismatch"),
        ("old.pth --arch osnet_ibn_x1_0 --out x.safetensors", "is not a 'osnet_ibn_x1_0' checkpoint.* Missing key"),
        ("old.pth --arch osnet_x0_25 --out x.safetensors --input-size 3 3", "images of only 3x3"),
        ("new.safetensors --arch osnet_x0_25 --out x.safetensors", "needs no conversion"),
    ):
        code, out, messages = run("convert", *wrong.split())
        assert (code, out) == (1, "")
        assert re.search(message, messages)
        assert "Traceback" not in messages and "safe=False" not in messages and len(messages) < 900
    assert not (folder / "x.safetensors").exists()


def test_list(run, monkeypatch):
    code, out, messages = run("list", "heads")
    assert (code, out.split(), messages) == (0, ["bnneck", "linear", "pcb", "toy"], "")
    assert run("list", "recipes")[1].split() == recipe_names()


def test_ctrl_c_and_running_as_a_module(tmp_path):
    """In a process of its own, with workers, which get the signal too."""
    make_images(tmp_path)
    settings = [*SMALL, f"data.root={tmp_path}", "data.workers=2", "model.init=random", "train.epochs=10000"]
    command = [sys.executable, "-m", "pi_torchreid", "train", "--config", "market1501_osnet_x1_0", *CPU, *settings]
    process = subprocess.Popen(
        command,
        cwd=tmp_path,
        start_new_session=True,
        preexec_fn=hear_ctrl_c,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        state = tmp_path / "runs" / "market1501_osnet_x1_0" / "last.pt"
        while not state.exists() and process.poll() is None:
            time.sleep(0.05)
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGINT)
        out, messages = process.communicate(timeout=60)
    finally:
        process.kill()
    assert process.returncode == 130, messages
    assert out == ""
    assert "Traceback" not in messages
    assert messages.count("Epoch 1 of 10000: ") == 1


# --- mistakes ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ("train --config toy.yml", "no config file toy.yml, and no recipe of that name: market1501_"),
        ("train --config damaged.yaml", 'in "damaged.yaml", line 2.*expected'),
        ("train --config binary.yaml", "binary.yaml is not a YAML file"),
        ("train --config toy.yaml train.epoch=3", "train.epoch: there is no such key. Did you mean train.epochs?"),
        ("train --config toy.yaml optim.lr=-1", "optim.lr: Input should be greater than 0, got -1"),
        ("train --config toy.yaml optim.lrr=1", "Cannot build optimiser 'AdamW': .*'lrr'"),
        ("train --config toy.yaml optim.betas=[2,1]", "Invalid beta parameter"),  # raised by PyTorch
        ("train --config toy.yaml data.train=[tyo]", "Unknown dataset 'tyo'"),
        ("train --config toy.yaml data.train=[tyo", "not valid YAML"),
        ("train --config toy.yaml data.test=[toy, toy]", r"not valid YAML.*without spaces or in quotes"),
        ("train --config toy.yaml data.test=toy", r"should be a valid list, got 'toy'. Write \[toy\]"),
        ("train --config toy.yaml data.root=nowhere", r"nowhere/toy/a/train.*data.root, which is nowhere"),
        ('train --config toy.yaml data.transforms=[{"name":"RandomCrop","size":700}]', "crop size"),
        ('train --config toy.yaml data.transforms=[{"name":"Resize","size":[9,9]}]', "must return uint8"),
        ('train --config toy.yaml data.transforms=[{"name":"RandomErasing","p":3}]', "interval"),
        ('train --config toy.yaml data.eval_transforms=[{"name":"RandomCrop","size":700}]', "crop size"),
        ("train --config toy.yaml train.precision=fp16", "fp16 needs a GPU"),
        ("train --config toy.yaml eval.rerank", "key.path=value"),
        ("train --config market1501_resnet50", "neither reid-data/market1501"),
        ("train --resume missing/last.pt", "missing/last.pt"),
        ("train --resume binary.yaml", "binary.yaml is not a readable training state.* not the last.pt of a run"),
        ("train --resume .", "is a folder. Give the file in it, as in last.pt"),
        ("eval --weights .", "is a folder. Give the file in it, as in model.safetensors"),
        ("extract --weights . --images . --out x.npz", "is a folder. Give the file in it"),
        ("train --resume run/last.pt optim.lr=1", "takes no overrides"),
        ("train --resume run/last.pt --run-dir other", "no --run-dir"),
        ("eval --weights missing.safetensors", "missing.safetensors"),
        ("eval --weights binary.yaml", "pi-torchreid convert"),
        ("eval --weights missing.safetensors model.head.name=pcb", "model.head.name has no effect in eval"),
        ("eval --weights missing.safetensors eval.every=2", "eval.every has no effect in eval"),
        ("eval --weights missing.safetensors data={}", "data has no effect in eval"),
        ("benchmark --config toy.yaml data.workers=2", "data.workers has no effect in benchmark"),
        ("benchmark --config toy.yaml model.init=pretrained", "model.init has no effect in benchmark"),
        ("benchmark --config toy.yaml optim.lr=1", "optim.lr has no effect in benchmark.* but not optim.lr and"),
        ("benchmark --config market1501_osnet_x1_0 model.input_size=[3,3]", "'osnet_x1_0' does not work.* only 3x3"),
    ],
)
def test_mistakes_give_a_short_message_and_write_nothing(run, folder, arguments, message):
    (folder / "damaged.yaml").write_text("train:\n  - {a: 1\n")
    (folder / "binary.yaml").write_bytes(b"\x80\xff\xfe")
    before = sorted(folder.rglob("*"))
    code, out, messages = run(*arguments.split(), *CPU)
    assert (code, out) == (1, "")
    assert re.search(message, messages, re.DOTALL)
    assert "Traceback" not in messages
    assert messages.count("ERROR") == 1 and len(messages) < 900
    assert sorted(folder.rglob("*")) == before


@pytest.mark.parametrize(
    "arguments",
    [
        "train",
        "train --config a.yaml --resume last.pt",
        "train --config toy.yaml --run_dir x",
        "list heads bnneck=1",
        "list hats",
        "benchmark --config toy.yaml --device gpu",
        "benchmark --config toy.yaml --device cuda:99",
        pytest.param(
            "benchmark --config toy.yaml --device mps",
            marks=pytest.mark.skipif(torch.backends.mps.is_available(), reason="has this device"),
        ),
    ],
)
def test_wrong_arguments(run, arguments, capsys):
    with pytest.raises(SystemExit, match="2"):
        run(*arguments.split())
    assert len(capsys.readouterr().err) < 900


def test_overrides_may_be_spread_over_the_line(run, folder):
    arguments = "train train.epochs=1 --config toy.yaml eval.metric=cosine --run-dir a --device cpu train.epochs=2"
    assert run(*arguments.split())[0] == 0
    config = load_config("a/config.yaml")
    assert (config.train.epochs, config.eval.metric) == (2, "cosine")  # the last one counts


@pytest.mark.parametrize("workers", [0, 2])
def test_a_damaged_image_is_named(run, folder, toy_data, workers):
    train(toy_run_config(toy_data, train={"epochs": 1}), folder / "run", device="cpu")
    images = folder / "crops"
    images.mkdir()
    (images / "bad.png").write_text("not an image")
    arguments = ("extract", "--weights", "run/model.safetensors", "--images", images, "--out", "x.npz", *CPU)
    code, _, messages = run(*arguments, "--workers", workers)
    assert code == 1
    assert re.search(r"ERROR +Cannot read the image \S+bad\.png: UnidentifiedImageError", messages)
    assert "Traceback" not in messages
    assert not (folder / "x.npz").exists()


def test_a_loss_that_is_not_finite_is_explained_in_the_log_file_too(run, folder, monkeypatch):
    class NotFinite(nn.Module):
        def forward(self, output, batch):
            return output.embedding.sum() * math.nan

    monkeypatch.setitem(LOSSES._factories, "nan", NotFinite)
    code, _, messages = run("train", "--config", "toy.yaml", *CPU, "losses=[{name: nan}]")
    assert code == 1
    assert "Traceback" not in messages
    assert re.search("ERROR +The loss is not finite in epoch 1", messages)
    assert (folder / "runs" / "toy" / "train.log").read_text(encoding="utf-8") == messages


def test_an_evaluation_needs_a_test_dataset(run, folder, toy_data):
    train(toy_run_config(toy_data, train={"epochs": 1}), folder / "run", device="cpu")
    code, _, messages = run("eval", "--weights", "run/model.safetensors", *CPU, "data.test=[]")
    assert code == 1
    assert "data.test is empty" in messages


# --- defects -------------------------------------------------------------------------


@pytest.mark.parametrize("defect", [lambda: None + 1, lambda: int("x"), lambda: {}["key"]])
def test_a_defect_keeps_its_traceback(run, monkeypatch, defect):
    """Although Python raises the types that also stand for wrong input."""

    class Broken(ToyHead):
        def __init__(self, info, num_classes):
            defect()

    monkeypatch.setitem(HEADS._factories, "broken", Broken)
    code, _, messages = run("train", "--config", "toy.yaml", *CPU, "model.head={name: broken}")
    assert code == 1
    assert "Traceback" in messages
    assert "defect()" in messages


def test_a_wrong_shape_in_a_model_keeps_its_traceback(run, folder, monkeypatch):
    """PyTorch reports it with a ``raise`` statement, but it is a defect of the head."""

    class Broken(ToyHead):
        def forward(self, features):
            return nn.BatchNorm1d(features.patches.shape[1])(features.patches)  # needs flatten(1)

    monkeypatch.setitem(HEADS._factories, "broken", Broken)
    code, _, messages = run("train", "--config", "toy.yaml", *CPU, "model.head={name: broken}")
    assert code == 1
    for text in (messages, (folder / "runs" / "toy" / "train.log").read_text(encoding="utf-8")):
        assert "Traceback" in text
        assert "# needs flatten(1)" in text


class BrokenInWorkers:
    def __call__(self, image):
        return image if get_worker_info() is None else int("x")


def test_a_defect_in_a_worker_keeps_its_traceback(run, folder, monkeypatch, toy_data):
    monkeypatch.setitem(TRANSFORMS._factories, "broken", BrokenInWorkers)
    code, _, messages = run("train", "--config", "toy.yaml", *CPU, "data.workers=1", "data.transforms=[{name: broken}]")
    assert code == 1
    assert 'else int("x")' in messages
    assert 'else int("x")' in (folder / "runs" / "toy" / "train.log").read_text(encoding="utf-8")


# --- messages ------------------------------------------------------------------------


def test_messages_come_once_and_logging_is_as_before(run, monkeypatch):
    """A program that calls ``main`` may have set up logging itself."""
    logger = logging.getLogger("pi_torchreid")
    mine = logging.StreamHandler(sys.stderr)
    monkeypatch.setattr(logger, "handlers", [mine])
    code, _, messages = run("train", "--config", "toy.yaml", *CPU, "data.root=nowhere")
    assert code == 1
    assert messages.count("There is no") == 1
    assert logger.handlers == [mine]
    assert logger.propagate
    assert logger.level == logging.NOTSET


def test_importing_the_library_sets_up_no_logging():
    code = (
        "import logging, pi_torchreid.cli; logger = logging.getLogger('pi_torchreid')\n"
        "assert not logger.handlers and not logging.root.handlers and logger.level == logging.NOTSET"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# --- recipes -------------------------------------------------------------------------


@pytest.mark.parametrize("name", recipe_names())
def test_recipes_can_train(name, toy_data, tmp_path):
    """Everything is built, on other images and with random weights."""
    recipe = load_config(name)
    assert recipe.model.input_size == (256, 128)
    assert [d.name for d in (*recipe.data.train, *recipe.data.test)] == ["market1501"] * 2
    assert recipe.data.train[0].name in DATASETS.names()

    toy = "[{name: toy, sources: [a, b]}]"
    overrides = [f"data.root={toy_data}", f"data.train={toy}", f"data.test={toy}", "train.batch_size=32"]
    trainer = Trainer(load_config(name, [*overrides, "model.init=random"]), tmp_path / "run", device="cpu")
    assert trainer.num_classes == 12
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize(
    ("name", "settings", "schedule"),
    [
        ("market1501_resnet50", (3e-4, 60, 32, 5), lambda optimizer: lr_scheduler.StepLR(optimizer, 20, gamma=0.1)),
        (
            "market1501_osnet_x1_0",
            (1.5e-3, 250, 64, 10),
            lambda optimizer: lr_scheduler.CosineAnnealingLR(optimizer, 250),
        ),
    ],
)
def test_recipes_follow_the_configs_of_torchreid_that_they_name(name, settings, schedule):
    recipe = load_config(name)
    train = recipe.train
    assert (recipe.optim.lr, train.epochs, train.batch_size, train.freeze_backbone_epochs) == settings
    optimizer = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=1.0)
    scheduler = schedule(optimizer)  # torchreid called it once per epoch
    for epoch in range(train.epochs):
        assert learning_rate_factor(train, epoch) == pytest.approx(optimizer.param_groups[0]["lr"], abs=1e-9), epoch
        optimizer.step()
        scheduler.step()


def test_there_are_recipes():
    assert recipe_names() == [
        "market1501_osnet_x1_0",
        "market1501_pcb_p6",
        "market1501_pe_core_s16",
        "market1501_resnet50",
    ]


def test_a_file_comes_before_a_recipe_of_its_name(folder):
    (folder / "market1501_resnet50").write_text("train: {epochs: 7}")
    assert load_config("market1501_resnet50").train.epochs == 7
