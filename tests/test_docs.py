"""The examples in the README and in docs/, run or checked as readers would use them.

Python blocks of a page run one after another in one namespace, in a folder with the files that
the pages name: ``model.safetensors``, ``my.yaml``, ``crops``, ``reid-data`` and so on. A block that
starts with a file name in a comment is written to that file instead.
"""

from pathlib import Path
import re
import runpy
import shlex
import sys

import numpy as np
from PIL import Image
import pytest
import torch
import yaml

from pi_torchreid import Config, build_model, cli, registry
from pi_torchreid.checkpoint import load_model, save_model
from pi_torchreid.config import recipe_names

from .test_plugin import install, run

ROOT = Path(__file__).parent.parent
PAGES = {path.name: path.read_text(encoding="utf-8") for path in (ROOT / "README.md", *(ROOT / "docs").glob("*.md"))}
SMALL = """
model: {init: random, input_size: [32, 16], backbone: {name: osnet_x0_25}, head: {name: bnneck}}
data: {train: [market1501], test: [market1501], workers: 0}
train: {epochs: 1, batch_size: 16, precision: fp32}
"""


def blocks(page: str, language: str) -> list[str]:
    return re.findall(rf"^```{language}\n(.*?)^```$", PAGES[page], re.MULTILINE | re.DOTALL)


def with_blocks(language: str) -> list[str]:
    return [page for page in PAGES if blocks(page, language)]


def file_name(block: str) -> str | None:
    match = re.match(r"# (\S+\.(?:py|toml|yaml))\n", block)
    return match and match[1]


def write_image(path: Path, size: tuple[int, int] = (24, 48)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = np.random.default_rng(len(str(path))).integers(0, 256, (size[1], size[0], 3), np.uint8)
    Image.fromarray(pixels).save(path)


def write_products(folder: Path) -> None:
    """Images and a labels.csv for the dataset that the pages show how to add."""
    rows = ["path,pid,split"]
    for pid in range(6):
        for number in range(4):
            split = "train" if pid < 4 else "query" if number == 0 else "gallery"
            rows.append(f"images/{pid}_{number}.jpg,{pid},{split}")
            write_image(folder / "images" / f"{pid}_{number}.jpg")
    (folder / "labels.csv").write_text("\n".join(rows))


@pytest.fixture(scope="module")
def reader(tmp_path_factory):
    """A folder with what a reader of the pages has by then."""
    folder = tmp_path_factory.mktemp("reader")
    for root in ("toy-data", "reid-data"):
        sys.argv, before = ["toy_data.py", str(folder / root)], sys.argv
        runpy.run_path(str(ROOT / "docs" / "examples" / "toy_data.py"))
        sys.argv = before
    for camera in ("cam_a", "cam_b"):
        for person in range(16):
            write_image(folder / "reid-data" / "viper" / "VIPeR" / camera / f"{person:03d}.bmp")
    write_products(folder / "my-data")
    for name in ("a.jpg", "b.jpg"):
        write_image(folder / "crops" / name)

    (folder / "my.yaml").write_text(SMALL)
    config = Config.model_validate(yaml.safe_load(SMALL))
    (folder / "runs" / "toy").mkdir(parents=True)
    for name in ("model.safetensors", "runs/toy/model.safetensors"):
        save_model(folder / name, build_model(config.model, 32), config, 32)
    return folder


@pytest.mark.parametrize("page", with_blocks("python"))
def test_python_examples_run(page, reader, monkeypatch):
    monkeypatch.chdir(reader)
    monkeypatch.syspath_prepend(reader)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)  # so that every machine tests the same
    for kind in vars(registry).values():  # what an example registers is gone afterwards
        if isinstance(kind, registry.Registry):
            monkeypatch.setattr(kind, "_factories", dict(kind._factories))
    assert cli.main(["extract", "--weights", "model.safetensors", "--images", "crops", "--out", "features.npz"]) == 0

    namespace = {"__name__": "__main__"}
    for block in blocks(page, "python"):
        if name := file_name(block):
            (reader / name).parent.mkdir(exist_ok=True)
            (reader / name).write_text(block)
        elif "onnx" not in block:
            exec(compile(block, page, "exec"), namespace)
        elif torch.__version__ >= (2, 8) and has("onnxscript") and has("onnxruntime"):
            assert cli.main(["export", "--weights", "model.safetensors", "--out", "model.onnx"]) == 0
            exec(compile(block, page, "exec"), namespace)


@pytest.mark.parametrize("page", with_blocks("python"))
def test_examples_that_start_processes_are_guarded(page):
    for block in blocks(page, "python"):
        if re.search(r"(?<!def )\b(train|resume|evaluate|embed_images)\(", block):
            assert 'if __name__ == "__main__":' in block, block


def test_example_runs_as_a_script_that_other_processes_import(reader, tmp_path, monkeypatch):
    """As on macOS and Windows, and with Python 3.14."""
    (tmp_path / "reid-data").symlink_to(reader / "reid-data")
    (tmp_path / "my.yaml").write_text(SMALL.replace("workers: 0", "workers: 1"))
    (tmp_path / "script.py").write_text(blocks("training.md", "python")[-1])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    start = "import multiprocessing, runpy; multiprocessing.set_start_method('spawn'); "
    run(start + "runpy.run_path('script.py', run_name='__main__')", tmp_path, tmp_path)
    assert (tmp_path / "runs" / "my_run" / "model.safetensors").exists()


def has(module: str) -> bool:
    try:
        __import__(module)
    except ImportError:
        return False
    return True


@pytest.mark.parametrize("page", with_blocks("bash"))
def test_commands_are_valid(page, reader, monkeypatch, capsys):
    """Each command is read, and its config checked. Only the work itself is left out."""
    monkeypatch.chdir(reader)
    for name in ("extract", "export_onnx", "convert_torchreid"):
        monkeypatch.setattr(cli, name, lambda *args, **options: None)
    for name in ("train", "resume", "evaluate"):
        monkeypatch.setattr(cli, name, lambda *args, **options: {})
    monkeypatch.setattr(cli, "load_model", lambda path: load_model("model.safetensors"))
    monkeypatch.setitem(registry.HEADS._factories, "attention_pool", None)
    speed = dict.fromkeys(("device", "precision", "batch_size", "parameters", "embedding_size"), 1)
    speed |= {"input_size": [1, 1], "training_memory_gb": None}
    speed |= {f"{work}_images_per_second": 1 for work in ("training", "inference")}
    monkeypatch.setattr(cli, "benchmark", lambda *args, **options: speed)

    text = "\n".join(blocks(page, "bash")).replace("\\\n", " ")
    for line in text.splitlines():
        words = shlex.split(line.removeprefix("uv run "), comments=True)
        if words[:1] == ["pi-torchreid"]:
            assert cli.main(words[1:]) == 0, f"{line}\n{capsys.readouterr().err}"


@pytest.mark.parametrize("page", with_blocks("yaml"))
def test_configs_are_valid(page):
    for block in blocks(page, "yaml"):
        Config.model_validate(yaml.safe_load(block))


def test_every_recipe_is_described():
    for name in recipe_names():
        assert f"`{name}`" in PAGES["training.md"]


def test_links_of_the_readme_lead_somewhere():
    """Those between the pages are checked when the site is built."""
    for link in re.findall(r"\]\((?!https?://)([^)#]+)", PAGES["README.md"]):
        assert (ROOT / link).exists(), link


def test_plugin_of_the_page_trains_a_model(tmp_path):
    """Installs the package in extending.md, and uses it as that page says."""
    source, target = tmp_path / "my-reid", tmp_path / "installed"
    for language in ("toml", "python", "yaml"):
        for block in blocks("extending.md", language):
            if name := file_name(block):
                (source / name).parent.mkdir(parents=True, exist_ok=True)
                (source / name).write_text(block)
    write_products(tmp_path / "my-data")
    install(source, target)
    small = ["model.init=random", "model.input_size=[32,16]", "model.backbone={name: osnet_x0_25}"]
    small += ["train.epochs=1", "train.batch_size=8", "train.precision=fp32", "data.workers=0"]
    arguments = ["train", "--config", str(source / "my_products.yaml"), "--device", "cpu", *small]
    code = f"import sys\nfrom pi_torchreid.cli import main\nsys.exit(main({arguments}))"
    assert '"my_products": {"mAP": ' in run(code, tmp_path, target)
    assert (tmp_path / "runs" / "my_products" / "model.safetensors").exists()
