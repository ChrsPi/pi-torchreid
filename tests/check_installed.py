"""Runs the commands of an installed pi-torchreid on generated images, on the CPU.

It checks what tests in the checkout cannot: the console script, the files in the wheel and
that nothing needs the checkout. Run it with the Python of the environment to check:

    python tests/check_installed.py
"""

import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image

COMMAND = Path(sys.executable).with_name("pi-torchreid")
RECIPE = "market1501_osnet_x1_0"
SMALL = ("model.backbone.name=osnet_x0_25", "model.input_size=[64, 32]", "train.precision=fp32", "train.batch_size=8")
CPU = ("--device", "cpu")
EPOCHS = 20  # enough to be interrupted in time


def make_images(root):
    """Writes images of 8 people, named and placed like those of Market-1501."""
    random = np.random.default_rng(0)
    folder = root / "market1501" / "Market-1501-v15.09.15"
    for part, people in (
        ("bounding_box_train", range(1, 5)),
        ("query", range(5, 9)),
        ("bounding_box_test", range(5, 9)),
    ):
        (folder / part).mkdir(parents=True)
        for person in people:
            colour = np.random.default_rng(person).uniform(50, 200, 3)
            for number in range(1 if part == "query" else 8):
                pixels = (colour + random.normal(0, 20, (64, 32, 3))).clip(0, 255).astype(np.uint8)
                Image.fromarray(pixels).save(folder / part / f"{person:04d}_c{number % 2 + 1}s1_{number:06d}_00.jpg")
    return folder


def hear_ctrl_c():
    """For a new process: what a script starts in the background ignores Ctrl-C otherwise."""
    signal.signal(signal.SIGINT, signal.SIG_DFL)


def run(*arguments):
    """Runs a command, shows its messages and returns what it printed for programs."""
    print("$ pi-torchreid", *arguments, flush=True)
    return subprocess.run([COMMAND, *arguments], check=True, stdout=subprocess.PIPE, text=True, timeout=300).stdout


def train_and_interrupt(*arguments, state):
    """Starts a run and presses Ctrl-C, so to speak, after its first epoch."""
    print("$ pi-torchreid", *arguments, flush=True)
    process = subprocess.Popen([COMMAND, *arguments], preexec_fn=hear_ctrl_c)
    try:
        while not state.exists():
            assert process.poll() is None, "training ended before it could be interrupted"
            time.sleep(0.02)
        process.send_signal(signal.SIGINT)
        assert process.wait(timeout=60) == 130
    finally:
        process.kill()


def check(root):
    images = make_images(root)
    assert RECIPE in run("list", "recipes").split()
    assert {"bnneck", "linear", "pcb"} <= set(run("list", "heads").split())

    folder = root / "runs" / RECIPE
    settings = [*SMALL, f"data.root={root}", "data.workers=2", "model.init=random", f"train.epochs={EPOCHS}"]
    settings += ["train.freeze_backbone_epochs=0"]
    train_and_interrupt("train", "--config", RECIPE, *CPU, *settings, state=folder / "last.pt")
    assert not (folder / "model.safetensors").exists()
    results = json.loads(run("train", "--resume", folder / "last.pt", *CPU))
    assert 0 < results["market1501"]["mAP"] <= 1
    log = (folder / "train.log").read_text(encoding="utf-8")
    assert f"Epoch 1 of {EPOCHS}" in log and f"Epoch {EPOCHS} of {EPOCHS}" in log

    model = folder / "model.safetensors"
    again = json.loads(run("eval", "--weights", model, *CPU, f"data.root={root}", "data.workers=2"))
    assert abs(again["market1501"]["mAP"] - results["market1501"]["mAP"]) < 1e-4

    run("extract", "--weights", model, "--images", images, "--out", root / "features.npz", "--workers", "2", *CPU)
    with np.load(root / "features.npz") as features:
        assert features["embeddings"].shape == (68, 512)
        assert features["paths"][0].startswith("bounding_box_test/")
        assert features["metric"] == "euclidean"

    speed = json.loads(run("benchmark", "--config", RECIPE, *CPU, *SMALL))
    assert speed["training_images_per_second"] > 0
    assert speed["inference_images_per_second"] > 0


if __name__ == "__main__":
    checkout = Path(__file__).resolve().parent.parent
    package = Path(importlib.util.find_spec("pi_torchreid").origin).resolve()
    assert not package.is_relative_to(checkout), f"{package} is the checkout, not an installed package"
    print(f"Checking {package.parent}")
    with tempfile.TemporaryDirectory() as temporary:
        # Commands run in this folder, so that nothing can come from the checkout.
        os.chdir(temporary)
        check(Path(temporary))
    print("All commands work")
