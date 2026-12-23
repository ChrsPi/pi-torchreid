"""Measuring speed without a dataset. The numbers themselves depend on the machine."""

import time

import pytest
import torch

from pi_torchreid import TRAINERS, Config, Trainer, benchmark
from pi_torchreid.benchmarking import _images_per_second

from .conftest import ToyBackbone

pytestmark = pytest.mark.usefixtures("toy_components")


@pytest.fixture(autouse=True)
def short(monkeypatch):
    monkeypatch.setattr("pi_torchreid.benchmarking._SECONDS", 0.01)


def config(**train):
    return Config.model_validate(
        {
            "model": {"init": "pretrained", "backbone": {"name": "toy"}},
            "data": {"root": "nowhere", "train": ["missing"], "test": ["missing"]},
            "train": {"batch_size": 8, "precision": "fp32"} | train,
        }
    )


def test_images_per_second(monkeypatch):
    monkeypatch.setattr("pi_torchreid.benchmarking._SECONDS", 0.1)
    assert 500 < _images_per_second(lambda: time.sleep(0.01), 10, torch.device("cpu")) < 1000


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"))],
)
def test_what_is_measured(device, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = benchmark(config(), device=device)
    assert result["training_images_per_second"] > 0
    assert result["inference_images_per_second"] > 0
    assert (result["training_memory_gb"] or 0) > 0 or device == "cpu"
    assert (result["batch_size"], result["input_size"], result["embedding_size"]) == (8, [32, 16], 16)
    backbone = sum(p.numel() for p in ToyBackbone(None, False).parameters())
    assert result["parameters"] == backbone + 2 * 16 + 16 * 751
    assert not any(tmp_path.iterdir())


def test_the_real_step_is_timed_and_nothing_is_downloaded(monkeypatch):
    seen = []

    class Mine(Trainer):
        def __init__(self, config, run_dir, *, state, device):  # as an external trainer may write it
            super().__init__(config, run_dir, state=state, device=device)

        def training_step(self, batch):
            seen.append(
                (
                    self.epoch,
                    self.model.backbone.conv.weight.requires_grad,
                    batch.images.dtype,
                    len(set(batch.pids.tolist())),
                )
            )
            assert self.model.training
            assert not self.model.backbone.pretrained
            return super().training_step(batch)

    monkeypatch.setitem(TRAINERS._factories, "mine", Mine)
    benchmark(config(trainer="mine", epochs=9, freeze_backbone_epochs=3), device="cpu")
    assert set(seen) == {(8, True, torch.float32, 2)}


def test_a_trainer_without_steps_is_refused(monkeypatch):
    monkeypatch.setitem(TRAINERS._factories, "other", lambda *args, **options: None)
    with pytest.raises(ValueError, match="'other' does not extend"):
        benchmark(config(trainer="other"), device="cpu")
