"""End-to-end training tests: real data loading, training, evaluation, saving and resuming through ``engine.run``."""

import importlib
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn

import pi_torchreid
from pi_torchreid.data import ImageDataManager
from pi_torchreid.engine import ImageSoftmaxEngine, ImageTripletEngine
from pi_torchreid.models import build_model
from pi_torchreid.optim import build_lr_scheduler, build_optimizer
from pi_torchreid.utils import load_checkpoint, load_pretrained_weights, resume_from_checkpoint, set_random_seed

HEIGHT, WIDTH = 64, 32
NUM_PIDS = 4
MAX_EPOCH = 3
LR = 0.002
PRECISION_DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
SCRIPTS = Path(__file__).parents[1] / "scripts"

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
requires_cuda_bf16 = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)),
    reason="CUDA with native bf16 not available",
)


@pytest.fixture(scope="module")
def data_root(tmp_path_factory):
    """A tiny dataset in the Market1501 layout: each identity has its own colour, seen by two cameras."""
    root = tmp_path_factory.mktemp("reid-data")
    base = root / "market1501" / "Market-1501-v15.09.15"
    rng = np.random.default_rng(0)

    def write(folder, pid, camid, count):
        (base / folder).mkdir(parents=True, exist_ok=True)
        for i in range(count):
            colour = np.array([(pid * 67) % 256, (pid * 131) % 256, (pid * 29) % 256])
            pixels = colour + rng.integers(-40, 40, (HEIGHT, WIDTH, 3))
            image = Image.fromarray(pixels.clip(0, 255).astype(np.uint8))
            image.save(base / folder / f"{pid:04d}_c{camid}s1_{i:06d}_00.jpg")

    for pid in range(1, NUM_PIDS + 1):
        write("bounding_box_train", pid, 1, 2)
        write("bounding_box_train", pid, 2, 2)
    for pid in range(11, 15):
        write("query", pid, 1, 1)
        write("bounding_box_test", pid, 2, 2)
    return root


@pytest.fixture
def make_engine(data_root):
    """Factory for an engine with a freshly initialised model, as a new process would build it."""

    def _make_engine(loss="softmax", precision="fp32", use_gpu=False, seed=0, scheduled=True):
        set_random_seed(seed)
        datamanager = ImageDataManager(
            root=str(data_root),
            sources="market1501",
            height=HEIGHT,
            width=WIDTH,
            transforms=[],
            batch_size_train=8,
            batch_size_test=8,
            workers=0,
            use_gpu=use_gpu,
            # Identity sampling guarantees negatives. The sequential sampler makes data order reproducible.
            train_sampler="RandomIdentitySampler" if loss == "triplet" else "SequentialSampler",
        )
        model = build_model("osnet_x0_25", num_classes=NUM_PIDS, loss=loss, pretrained=False)
        if use_gpu:
            model = nn.DataParallel(model).cuda()  # what scripts/main.py does
        optimizer = build_optimizer(model, optim="adam", lr=LR)
        scheduler = build_lr_scheduler(optimizer, "cosine", max_epoch=MAX_EPOCH) if scheduled else None
        engine_class = ImageTripletEngine if loss == "triplet" else ImageSoftmaxEngine
        return engine_class(datamanager, model, optimizer, scheduler=scheduler, use_gpu=use_gpu, precision=precision)

    return _make_engine


def checkpoint_path(save_dir, epoch):
    return save_dir / "model" / f"model.pth.tar-{epoch}"


def resume(engine, path):
    return resume_from_checkpoint(
        str(path), engine.model, optimizer=engine.optimizer, scheduler=engine.scheduler, scaler=engine.scaler
    )


def extract_query_features(engine):
    engine.set_model_mode("eval")
    batch = next(iter(engine.test_loader["market1501"]["query"]))
    with torch.no_grad():
        return engine.extract_features(batch["img"].to(engine.device)).cpu()


def record_classifier_dtypes(model):
    """The returned list collects the dtype of every classifier output, which shows the autocast dtype."""
    dtypes = []
    model.classifier.register_forward_hook(lambda _module, _inputs, output: dtypes.append(output.dtype))
    return dtypes


def assert_same_state(actual, expected):
    """Compare nested checkpoint contents exactly, including the types of plain values."""
    assert type(actual) is type(expected)
    if isinstance(expected, torch.Tensor):
        assert torch.equal(actual.cpu(), expected.cpu())
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_same_state(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected, strict=True):
            assert_same_state(a, b)
    else:
        assert actual == expected


@pytest.mark.parametrize(("loss", "precision"), [("softmax", "fp32"), ("triplet", "fp32"), ("triplet", "bf16")])
def test_train_evaluate_save_and_reload_weights(make_engine, tmp_path, loss, precision):
    engine = make_engine(loss, precision)
    initial = {name: value.clone() for name, value in engine.model.state_dict().items()}
    dtypes = record_classifier_dtypes(engine.model)

    engine.run(save_dir=str(tmp_path), max_epoch=MAX_EPOCH, eval_freq=1, print_freq=1)

    assert set(dtypes) == {PRECISION_DTYPES[precision]}

    # Every epoch was evaluated and saved, with nothing but plain Python and tensor types.
    checkpoints = [torch.load(checkpoint_path(tmp_path, e), weights_only=True) for e in range(1, MAX_EPOCH + 1)]
    assert [c["epoch"] for c in checkpoints] == [1, 2, 3]
    assert all(type(c["rank1"]) is float and 0 <= c["rank1"] <= 1 for c in checkpoints)
    assert "scaler" not in checkpoints[-1]

    trained = engine.model.state_dict()
    assert all(torch.isfinite(value).all() for value in trained.values())
    assert not torch.equal(trained["conv1.conv.weight"], initial["conv1.conv.weight"])
    assert all(p.dtype == torch.float32 for p in engine.model.parameters())

    # A differently initialised model gives the same features once the weights are loaded.
    features = extract_query_features(engine)
    assert features.dtype == torch.float32
    reloaded = make_engine(loss, seed=1)
    assert not torch.equal(extract_query_features(reloaded), features)
    load_pretrained_weights(reloaded.model, str(checkpoint_path(tmp_path, MAX_EPOCH)))
    assert torch.equal(extract_query_features(reloaded), features)
    reloaded.run(save_dir=str(tmp_path), test_only=True)


def test_training_reduces_the_loss(make_engine, tmp_path):
    engine = make_engine()
    losses = []
    step = engine.forward_backward
    engine.forward_backward = lambda data: losses.append(step(data)["loss"]) or {"loss": losses[-1]}

    engine.run(save_dir=str(tmp_path), max_epoch=8)

    assert len(losses) == 8 * len(engine.train_loader)
    assert np.mean(losses[-2:]) < np.mean(losses[:2])


def test_resume_matches_an_uninterrupted_run(make_engine, tmp_path):
    full = make_engine()
    full.run(save_dir=str(tmp_path / "full"), max_epoch=MAX_EPOCH, eval_freq=1)

    resumed = make_engine(seed=1)
    middle = load_checkpoint(str(checkpoint_path(tmp_path / "full", 2)))
    start_epoch = resume(resumed, checkpoint_path(tmp_path / "full", 2))
    assert start_epoch == 2
    assert resumed.scheduler.last_epoch == 2
    assert resumed.get_current_lr() == pytest.approx(LR * (1 + math.cos(math.pi * 2 / MAX_EPOCH)) / 2)
    assert_same_state(resumed.optimizer.state_dict(), middle["optimizer"])

    resumed.run(save_dir=str(tmp_path / "resumed"), max_epoch=MAX_EPOCH, start_epoch=start_epoch)

    assert not checkpoint_path(tmp_path / "resumed", 1).exists()
    assert_same_state(
        load_checkpoint(str(checkpoint_path(tmp_path / "resumed", MAX_EPOCH))),
        load_checkpoint(str(checkpoint_path(tmp_path / "full", MAX_EPOCH))),
    )


def test_resuming_a_finished_run_only_evaluates(make_engine, tmp_path):
    engine = make_engine()
    engine.run(save_dir=str(tmp_path), max_epoch=2)

    resumed = make_engine(seed=1)
    start_epoch = resume(resumed, checkpoint_path(tmp_path, 2))
    resumed.run(save_dir=str(tmp_path), max_epoch=2, start_epoch=start_epoch)

    assert [p.name for p in (tmp_path / "model").iterdir()] == ["model.pth.tar-2"]


def test_training_without_a_scheduler(make_engine, tmp_path):
    engine = make_engine(scheduled=False)
    engine.run(save_dir=str(tmp_path), max_epoch=1)

    assert "scheduler" not in load_checkpoint(str(checkpoint_path(tmp_path, 1)))
    assert resume(make_engine(scheduled=False), checkpoint_path(tmp_path, 1)) == 1


def test_non_finite_loss_stops_before_the_weights_change(make_engine):
    engine = make_engine()
    batch = next(iter(engine.train_loader))
    batch["img"][0] = float("nan")
    before = {name: p.detach().clone() for name, p in engine.model.named_parameters()}

    with pytest.raises(FloatingPointError, match="Non-finite loss"):
        engine.forward_backward(batch)

    assert all(torch.equal(p, before[name]) for name, p in engine.model.named_parameters())


def test_unsupported_precision_is_rejected(make_engine, monkeypatch):
    with pytest.raises(ValueError, match="fp32.*fp16.*bf16"):
        make_engine(precision="int8")
    with pytest.raises(ValueError, match="fp16.*CUDA"):
        make_engine(precision="fp16")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: False)
    datamanager = make_engine().datamanager
    with pytest.raises(ValueError, match="bf16.*GPU"):
        pi_torchreid.engine.Engine(datamanager, use_gpu=True, precision="bf16")


@pytest.mark.parametrize("loss", ["softmax", "triplet"])
def test_command_line_config_sets_the_engine_precision(make_engine, monkeypatch, loss):
    monkeypatch.syspath_prepend(SCRIPTS)
    main = importlib.import_module("scripts.main")
    cfg = main.get_default_config()
    cfg.use_gpu = False
    cfg.merge_from_list(["loss.name", loss, "train.precision", "bf16"])
    built = make_engine(loss)

    def build():
        return main.build_engine(cfg, built.datamanager, built.model, built.optimizer, built.scheduler)

    assert build().precision == "bf16"
    cfg.test.evaluate = True
    assert build().precision == "fp32"


@pytest.fixture
def run_main(data_root):
    """Runs scripts/main.py on the test dataset in a new process and returns its output."""

    def _run_main(save_dir, *opts, use_gpu=False):
        command = [sys.executable, str(SCRIPTS / "main.py"), "--root", str(data_root), "use_gpu", str(use_gpu)]
        command += ["model.name", "osnet_x0_25", "model.pretrained", "False", "data.workers", "0"]
        command += ["data.height", str(HEIGHT), "data.width", str(WIDTH), "train.batch_size", "8"]
        command += ["data.save_dir", str(save_dir), *opts]
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=300, env={**os.environ, "OMP_NUM_THREADS": "4"}
        )
        output = result.stdout + result.stderr
        assert result.returncode == 0, output[-3000:]
        return output

    return _run_main


def test_command_line_train_resume_and_evaluate(run_main, tmp_path):
    """The documented commands work with the checkpoints that training itself writes."""
    bf16 = ("train.precision", "bf16")
    run_main(tmp_path / "first", "train.max_epoch", "1", *bf16)
    first = checkpoint_path(tmp_path / "first", 1)

    output = run_main(tmp_path / "second", "train.max_epoch", "2", "model.resume", str(first), *bf16)
    assert "Last epoch = 1" in output
    second = checkpoint_path(tmp_path / "second", 2)
    assert load_checkpoint(str(second))["scheduler"]["last_epoch"] == 2

    # fp16 cannot train on the CPU, but a model trained that way can be evaluated there.
    output = run_main(
        tmp_path / "test", "model.load_weights", str(second), "test.evaluate", "True", "train.precision", "fp16"
    )
    assert "Successfully loaded pretrained weights" in output
    assert "mAP" in output


@requires_cuda
def test_cuda_command_line_resume_restores_the_gradient_scaler(run_main, tmp_path):
    fp16 = ("train.precision", "fp16")
    run_main(tmp_path / "first", "train.max_epoch", "1", *fp16, use_gpu=True)
    first = checkpoint_path(tmp_path / "first", 1)
    # A new scaler starts at 2**16 and can only shrink in this short run.
    checkpoint = load_checkpoint(str(first))
    checkpoint["scaler"]["scale"] = 2.0**5
    torch.save(checkpoint, first)

    resume_options = ("train.max_epoch", "2", "model.resume", str(first))
    output = run_main(tmp_path / "second", *resume_options, *fp16, use_gpu=True)
    assert "Loaded gradient scaler" in output
    assert load_checkpoint(str(checkpoint_path(tmp_path / "second", 2)))["scaler"]["scale"] <= 2.0**5

    # The same checkpoint resumes on the CPU, where the model is not wrapped in DataParallel.
    output = run_main(tmp_path / "cpu", *resume_options)
    assert "Last epoch = 1" in output


@requires_cuda
@pytest.mark.parametrize("loss", ["softmax", "triplet"])
@pytest.mark.parametrize("precision", ["fp32", "fp16", pytest.param("bf16", marks=requires_cuda_bf16)])
def test_cuda_train_reload_and_resume(make_engine, tmp_path, loss, precision):
    engine = make_engine(loss, precision, use_gpu=True)
    if (
        precision == "fp16"
    ):  # a new scaler skips the first steps while its scale settles, which takes the whole run here
        engine.scaler.load_state_dict({**engine.scaler.state_dict(), "scale": 64.0})
    dtypes = record_classifier_dtypes(engine.model.module)
    initial = {name: p.detach().clone() for name, p in engine.model.named_parameters()}

    engine.run(save_dir=str(tmp_path), max_epoch=2, eval_freq=1)

    assert set(dtypes) == {PRECISION_DTYPES[precision]}
    assert any(not torch.equal(p, initial[name]) for name, p in engine.model.named_parameters())
    assert all(p.dtype == torch.float32 and torch.isfinite(p).all() for p in engine.model.parameters())
    features = extract_query_features(engine)
    assert features.dtype == torch.float32

    checkpoint = load_checkpoint(str(checkpoint_path(tmp_path, 2)))
    assert ("scaler" in checkpoint) == (precision == "fp16")

    resumed = make_engine(loss, precision, use_gpu=True, seed=1)
    assert resume(resumed, checkpoint_path(tmp_path, 2)) == 2
    torch.testing.assert_close(extract_query_features(resumed), features)
    assert_same_state(resumed.optimizer.state_dict(), checkpoint["optimizer"])
    assert_same_state(resumed.scheduler.state_dict(), checkpoint["scheduler"])
    resumed.run(save_dir=str(tmp_path), max_epoch=MAX_EPOCH, start_epoch=2)
    assert load_checkpoint(str(checkpoint_path(tmp_path, MAX_EPOCH)))["epoch"] == MAX_EPOCH


@requires_cuda
@pytest.mark.parametrize("precision", ["fp32", "fp16", pytest.param("bf16", marks=requires_cuda_bf16)])
def test_cuda_data_parallel_replicas_use_the_engine_precision(make_engine, precision):
    """DataParallel runs several replicas in threads of their own. Two replicas can share one GPU."""
    engine = make_engine(precision=precision, use_gpu=True)
    model = engine.model.module
    engine.model = nn.DataParallel(model, device_ids=[0, 0])
    engine.register_model("model", engine.model, engine.optimizer, engine.scheduler)
    dtypes = record_classifier_dtypes(model)
    batch = next(iter(engine.train_loader))

    engine.forward_backward(batch)

    assert dtypes == [PRECISION_DTYPES[precision]] * 2
    assert not model._forward_pre_hooks

    dtypes.clear()  # outside the training step the model runs in full precision again
    engine.model(batch["img"].to(engine.device))
    assert dtypes == [torch.float32] * 2


@requires_cuda
def test_cuda_fp16_stops_when_gradients_never_become_finite(make_engine):
    engine = make_engine(precision="fp16", use_gpu=True)
    engine.model.module.classifier.weight.register_hook(lambda grad: grad * float("nan"))
    before = {name: p.detach().clone() for name, p in engine.model.named_parameters()}
    batch = next(iter(engine.train_loader))

    with pytest.raises(FloatingPointError, match="Non-finite gradients.*fp16"):
        for _ in range(30):
            engine.forward_backward(batch)

    assert all(torch.equal(p, before[name]) for name, p in engine.model.named_parameters())


@requires_cuda
def test_cuda_fp16_restores_the_gradient_scaler(make_engine, tmp_path):
    engine = make_engine(precision="fp16", use_gpu=True)
    # A scale this large overflows at once, so the saved state differs from a new scaler's.
    engine.scaler.load_state_dict({**engine.scaler.state_dict(), "scale": 2.0**40})
    before = {name: p.detach().clone() for name, p in engine.model.named_parameters()}
    batch = next(iter(engine.train_loader))
    engine.forward_backward(batch)
    assert engine.scaler.get_scale() == 2.0**39
    assert all(torch.equal(p, before[name]) for name, p in engine.model.named_parameters())

    engine.scaler.update(64.0)
    engine.forward_backward(batch)
    assert any(not torch.equal(p, before[name]) for name, p in engine.model.named_parameters())
    saved = engine.scaler.state_dict()
    assert saved["scale"] == 64.0 and saved["_growth_tracker"] == 1
    engine.save_model(0, 0.5, str(tmp_path))

    resumed = make_engine(precision="fp16", use_gpu=True, seed=1)
    resume(resumed, checkpoint_path(tmp_path, 1))
    assert resumed.scaler.state_dict() == saved
    resumed.forward_backward(batch)
    assert resumed.scaler.state_dict()["_growth_tracker"] == 2


@requires_cuda
def test_cuda_precision_can_change_on_resume(make_engine, tmp_path):
    engine = make_engine(use_gpu=True)
    engine.run(save_dir=str(tmp_path), max_epoch=1)

    fp16 = make_engine(precision="fp16", use_gpu=True)
    assert resume(fp16, checkpoint_path(tmp_path, 1)) == 1
    fp16.run(save_dir=str(tmp_path), max_epoch=2, start_epoch=1)

    fp32 = make_engine(use_gpu=True)
    assert resume(fp32, checkpoint_path(tmp_path, 2)) == 2
    fp32.run(save_dir=str(tmp_path), max_epoch=3, start_epoch=2)
