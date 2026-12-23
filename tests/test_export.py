"""ONNX files, compared with the models they were written from."""

import json
import sys

import numpy as np
import pytest
import torch

from pi_torchreid import FeatureExtractor, build_model, export_onnx
from pi_torchreid.config import ModelConfig

SIZE = (64, 32)
RESNET = {"name": "resnet50"}
MODELS = {
    "resnet50": (RESNET, "linear"),
    "pcb": (RESNET | {"last_stride": 1}, "pcb"),  # 6 parts of a map that is 4 high
    "osnet with instance norm": ({"name": "osnet_ain_x0_25"}, "linear"),
    "vit": (
        {"name": "timm", "model": "vit_pe_core_small_patch16_384.fb", "depth": 2, "embed_dim": 64, "num_heads": 2},
        "bnneck",
    ),
    "convnext": ({"name": "timm", "model": "convnext_atto.d2_in1k", "depths": [1, 1, 1, 1]}, "bnneck"),
}


@pytest.fixture
def onnxruntime():
    pytest.importorskip("onnxscript")
    if torch.__version__ < (2, 8):
        pytest.skip("needs a newer PyTorch")
    return pytest.importorskip("onnxruntime")


@pytest.mark.parametrize("name", MODELS)
def test_gives_the_embeddings_of_the_model(name, onnxruntime, tmp_path):
    backbone, head = MODELS[name]
    torch.manual_seed(0)
    config = ModelConfig(init="random", input_size=SIZE, backbone=backbone, head={"name": head})
    model = build_model(config, num_classes=3).train()
    export_onnx(model, tmp_path / "model.onnx", metric="cosine")
    assert model.training
    assert [path.name for path in tmp_path.iterdir()] == ["model.onnx"]  # with the weights inside

    session = onnxruntime.InferenceSession(tmp_path / "model.onnx", providers=["CPUExecutionProvider"])
    ((given,), (returned,)) = session.get_inputs(), session.get_outputs()
    assert (given.name, given.type, given.shape[1:]) == ("images", "tensor(uint8)", [3, *SIZE])
    assert (returned.name, returned.type) == ("embeddings", "tensor(float)")
    metadata = session.get_modelmeta().custom_metadata_map
    assert json.loads(metadata["size"]) == list(SIZE)
    assert (metadata["interpolation"], metadata["metric"]) == (model.preprocess.interpolation, "cosine")

    extractor = FeatureExtractor(model, device="cpu")
    for count in (1, 5):
        images = np.random.default_rng(count).integers(0, 256, (count, 3, *SIZE), np.uint8)
        expected = extractor(torch.from_numpy(images)).numpy()
        embeddings = session.run(None, {"images": images})[0]
        assert embeddings.shape == expected.shape
        assert np.abs(embeddings - expected).max() < 1e-4 * np.abs(expected).max()


def test_mistakes_are_found_before_any_work(toy_components, tmp_path, monkeypatch):
    model = build_model(ModelConfig(init="random", backbone={"name": "toy"}), num_classes=3)
    with pytest.raises(ValueError, match=r"must end in \.onnx, got .*model\.safetensors"):
        export_onnx(model, tmp_path / "model.safetensors", metric="cosine")
    with monkeypatch.context() as patch, pytest.raises(ImportError, match="PyTorch 2.8 or newer.* 2.7.1"):
        patch.setattr(torch, "__version__", type(torch.__version__)("2.7.1"))
        export_onnx(model, tmp_path / "model.onnx", metric="cosine")
    if torch.__version__ >= (2, 8):
        monkeypatch.setitem(sys.modules, "onnxscript", None)
        with pytest.raises(ImportError, match=r"pi-torchreid\[export\]"):
            export_onnx(model, tmp_path / "model.onnx", metric="cosine")
    assert not list(tmp_path.iterdir())
