"""Embedding a folder of images into a file."""

import shutil

import numpy as np
from PIL import Image
import pytest
import torch

from pi_torchreid import build_model, extract
from pi_torchreid.config import ModelConfig
from pi_torchreid.evaluation import embed_images

pytestmark = pytest.mark.usefixtures("toy_components")


@pytest.fixture
def model():
    torch.manual_seed(0)
    config = {"init": "random", "backbone": {"name": "toy"}, "head": {"name": "toy"}}
    return build_model(ModelConfig.model_validate(config), num_classes=3).eval()


@pytest.fixture
def folder(tmp_path):
    folder = tmp_path / "images"
    colours = np.random.default_rng(0)
    for name in ("b.png", "a/2.JPG", "a/10.jpeg", "a/deep/er/1.webp", "Z.bmp", ".hidden.png", ".cache/x.png"):
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (16, 32), tuple(colours.integers(0, 255, 3).tolist())).save(folder / name)
    (folder / "labels.csv").write_text("not an image")
    (folder / "folder.png").mkdir()
    return folder


PATHS = ["Z.bmp", "a/10.jpeg", "a/2.JPG", "a/deep/er/1.webp", "b.png"]


def test_what_is_written(model, folder, tmp_path):
    out = tmp_path / "new" / "features.npz"
    assert extract(model, folder, out, metric="cosine", batch_size=2, workers=0) == 5
    assert [path.name for path in out.parent.iterdir()] == ["features.npz"]
    with np.load(out, allow_pickle=False) as features:
        assert set(features) == {"embeddings", "paths", "metric"}
        assert features["paths"].tolist() == PATHS
        assert str(features["metric"]) == "cosine"
        embeddings = features["embeddings"]
    assert embeddings.dtype == np.float32
    expected = embed_images(model, [(str(folder / path), 0, 0, 0) for path in PATHS], workers=0).embeddings
    assert np.allclose(embeddings, expected, atol=1e-6)
    assert len(np.unique(embeddings, axis=0)) == 5


def test_links_to_folders_are_followed(model, folder, tmp_path):
    elsewhere = tmp_path / "elsewhere"
    shutil.move(folder / "a", elsewhere)
    (folder / "a").symlink_to(elsewhere)
    assert extract(model, folder, tmp_path / "x.npz", metric="cosine", workers=0) == 5


def test_links_that_lead_back_are_not_followed(model, folder, tmp_path):
    (folder / "a" / "up").symlink_to(folder)
    (folder / "other").mkdir()
    (folder / "a" / "deep" / "over").symlink_to(folder / "other")
    (folder / "other" / "back").symlink_to(folder / "a" / "deep")
    out = tmp_path / "x.npz"
    extract(model, folder, out, metric="cosine", workers=0)
    with np.load(out) as features:
        assert features["paths"].tolist() == [*PATHS[:4], "b.png", "other/back/er/1.webp"]


def test_a_link_as_the_result_is_kept(model, folder, tmp_path):
    (tmp_path / "x.npz").symlink_to(tmp_path / "data.bin")
    extract(model, folder, tmp_path / "x.npz", metric="cosine", workers=0)
    assert (tmp_path / "x.npz").is_symlink()
    assert len(np.load(tmp_path / "x.npz")["paths"]) == 5


def test_an_error_leaves_the_old_file(model, folder, tmp_path):
    out = tmp_path / "features.npz"
    out.write_text("precious")
    (folder / "b.png").write_text("damaged")
    with pytest.raises(OSError, match=r"Cannot read the image .*b\.png"):
        extract(model, folder, out, metric="cosine", workers=0)
    assert out.read_text() == "precious"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["features.npz", "images"]


def test_an_interrupted_write_leaves_the_old_file(model, folder, tmp_path, monkeypatch):
    out = tmp_path / "features.npz"
    out.write_text("precious")

    def interrupted(stream, **arrays):
        stream.write(b"half")
        raise KeyboardInterrupt

    monkeypatch.setattr(np, "savez", interrupted)
    with pytest.raises(KeyboardInterrupt):
        extract(model, folder, out, metric="cosine", workers=0)
    assert out.read_text() == "precious"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["features.npz", "images"]


def test_mistakes_are_found_before_any_work(model, folder, tmp_path, monkeypatch):
    monkeypatch.setattr("pi_torchreid.extraction.embed_images", lambda *_args, **_options: pytest.fail("too late"))
    out = tmp_path / "x.npz"
    with pytest.raises(FileNotFoundError, match="missing"):
        extract(model, tmp_path / "missing", out, metric="cosine")
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match=r"no images in .*empty.*\.jpg"):
        extract(model, tmp_path / "empty", out, metric="cosine")
    with pytest.raises(IsADirectoryError, match=r"features\.npz"):
        extract(model, folder, tmp_path, metric="cosine")
    with pytest.raises(ValueError, match=r"must end in \.npz"):  # such as the model it was loaded from
        extract(model, folder, tmp_path / "model.safetensors", metric="cosine")
    with pytest.raises(ValueError, match="fp16 needs a GPU"):
        extract(model, folder, out, metric="cosine", precision="fp16")
    assert not out.exists()
