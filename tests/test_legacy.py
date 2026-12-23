"""Checkpoints of torchreid in the models of this library, compared with what torchreid computed."""

from concurrent.futures import ThreadPoolExecutor
import logging
import sys
import zipfile

import numpy as np
import pytest
import torch
from torch import nn

from pi_torchreid import Preprocess, build_model
from pi_torchreid.checkpoint import load_model
from pi_torchreid.config import ModelConfig
from pi_torchreid.legacy import ARCHITECTURES, convert_torchreid, load_torchreid, read_torchreid

from .torchreid_reference import ARCHITECTURES as OLD_ARCHITECTURES
from .torchreid_reference import CLASSES, REFERENCE, SIZE, images, tensors, weights


def save(content, tmp_path):
    path = tmp_path / "old.pth.tar"
    torch.save(content, path)
    return path


def torchreid_names(state):
    """Removes "backbone." and "head.", the only change that loading makes to the names."""
    return {name.partition(".")[2]: value for name, value in state.items()}


def assert_holds(model, expected):
    state = torchreid_names(model.state_dict())
    assert state.keys() == expected.keys()
    for name, value in expected.items():
        assert torch.equal(state[name], value), name


def assert_close(value, expected, tolerance):
    """``tolerance`` is relative to the size of a typical number."""
    expected = torch.from_numpy(expected)
    assert value.shape == expected.shape
    assert (value - expected).abs().max() < tolerance * expected.square().mean().sqrt()


def test_every_old_model_is_covered():
    assert sorted(ARCHITECTURES) == OLD_ARCHITECTURES
    assert len(ARCHITECTURES) == 15


@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_outputs_equal_those_of_torchreid(tmp_path, arch):
    """The tolerances are about ten times what other processors and PyTorch versions differed by."""
    model = load_torchreid(save(weights(arch), tmp_path), arch, input_size=SIZE)
    assert_holds(model, weights(arch))
    assert not model.training
    with torch.no_grad():
        assert_close(model(images()[:2]).embedding, REFERENCE[f"{arch}/embeddings"], 1e-4)

        model.train()
        for module in model.modules():
            if isinstance(module, nn.Dropout):  # test_heads.py checks that PCB has it
                module.p = 0.0
        output = model(images())
    # Small differences grow, because each layer is normalised by the four images themselves.
    assert_close(torch.stack(list(output.logits.values())), REFERENCE[f"{arch}/logits"], 3e-3)
    assert torch.equal(output.metric_features["global"], output.embedding)
    statistics = [value.square().mean().sqrt() for name, value in model.state_dict().items() if "running_" in name]
    assert_close(torch.stack(statistics), REFERENCE[f"{arch}/statistics"], 1e-5)


@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_new_models_start_like_those_of_torchreid(arch):
    backbone, head = ARCHITECTURES[arch]
    config = ModelConfig.model_validate({"init": "random", "input_size": SIZE, "backbone": backbone, "head": head})
    torch.manual_seed(0)
    model = build_model(config, CLASSES)
    shapes = {name: tuple(value.shape) for name, value in torchreid_names(model.state_dict()).items()}
    assert shapes == tensors(arch)
    for name, module in model.named_modules():
        parameters = dict(module.named_parameters(recurse=False))
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            weight = parameters.pop("weight")
            outputs = weight.shape[0] * weight[0, 0].numel()  # of one input, also in a depthwise convolution
            std = (2 / outputs) ** 0.5 if isinstance(module, nn.Conv2d) else 0.01
            # About seven times the random error of a standard deviation.
            assert weight.std().item() == pytest.approx(std, rel=5 / weight.numel() ** 0.5), name
        elif "weight" in parameters:  # normalisation
            assert (parameters.pop("weight") == 1).all(), name
        assert all((bias == 0).all() for bias in parameters.values()), name


@pytest.mark.parametrize("arch", ["osnet_x0_25", "pcb_p4"])
@pytest.mark.parametrize("form", ["plain", "wrapped", "prefixed", "engine"])
def test_checkpoint_forms(tmp_path, arch, form):
    state = weights(arch, num_classes=11)
    prefixed = {f"module.{name}": value for name, value in state.items()}  # from nn.DataParallel
    content = {
        "plain": state,
        "wrapped": {"state_dict": state, "epoch": 3},
        "prefixed": prefixed,
        "engine": {
            "state_dict": prefixed,
            "epoch": 3,
            "rank1": np.float32(0.5),
            "optimizer": torch.optim.Adam([nn.Parameter(torch.ones(2))]).state_dict(),
        },
    }[form]
    model, _, num_classes = read_torchreid(save(content, tmp_path), arch, input_size=SIZE)
    assert num_classes == 11
    assert_holds(model, state)
    with torch.no_grad():
        assert all(logits.shape == (4, 11) for logits in model(images()).logits.values())


def test_paths_in_the_home_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # on Windows
    save(weights("osnet_x0_25"), tmp_path).rename(tmp_path / "old.pth")
    convert_torchreid("~/old.pth", "osnet_x0_25", tmp_path / "new.safetensors", input_size=SIZE)
    assert_holds(load_model("~/new.safetensors")[0], weights("osnet_x0_25"))


def test_checkpoint_from_a_gpu_that_is_not_here(tmp_path, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(torch.serialization, "location_tag", lambda storage: "cuda:99")
        path = save(weights("osnet_x0_25"), tmp_path)
    assert b"cuda:99" in path.read_bytes()
    model = load_torchreid(path, "osnet_x0_25", input_size=SIZE)
    assert {parameter.device.type for parameter in model.parameters()} == {"cpu"}


def test_weights_older_than_batch_counters(tmp_path):
    state = {name: value for name, value in weights("osnet_x0_25").items() if "num_batches_tracked" not in name}
    model = load_torchreid(save(state, tmp_path), "osnet_x0_25", input_size=SIZE)
    assert_holds(model, {name: state.get(name, torch.tensor(0)) for name in weights("osnet_x0_25")})


def rewrite_pickle(source, target, old, new):
    """Copies a checkpoint, replacing bytes in the pickle inside."""
    with zipfile.ZipFile(source) as before, zipfile.ZipFile(target, "w") as after:
        for name in before.namelist():
            data = before.read(name)
            if name.endswith("data.pkl"):
                assert old in data
                data = data.replace(old, new)
            after.writestr(name, data)


@pytest.mark.parametrize("module", ["numpy._core.multiarray", "numpy.core.multiarray"])
def test_scores_saved_with_any_numpy_version(tmp_path, module):
    """NumPy 1 and 2 have the type of ``rank1`` in different places."""
    written, path = (
        save({"state_dict": weights("osnet_x0_25"), "rank1": np.float32(0.75)}, tmp_path),
        tmp_path / "x.pth",
    )
    rewrite_pickle(written, path, b"numpy._core.multiarray\n", f"{module}\n".encode())
    before = set(torch.serialization.get_safe_globals())
    assert_holds(load_torchreid(path, "osnet_x0_25", input_size=SIZE), weights("osnet_x0_25"))
    assert set(torch.serialization.get_safe_globals()) == before


def test_what_the_caller_allowed_stays_allowed(tmp_path):
    path = save({"state_dict": weights("osnet_x0_25"), "rank1": np.float32(0.75)}, tmp_path)
    with torch.serialization.safe_globals([np.dtype]):
        load_torchreid(path, "osnet_x0_25", input_size=SIZE)
        assert np.dtype in torch.serialization.get_safe_globals()


def test_loading_in_parallel_threads(tmp_path):
    """One must not withdraw the permission for NumPy's numbers that another still needs."""
    path = save({"state_dict": {}, "ranks": [np.float32(i) for i in range(300)]}, tmp_path)

    def message(_):
        with pytest.raises(ValueError) as error:
            load_torchreid(path, "osnet_x0_25")
        return str(error.value)

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        with ThreadPoolExecutor(4) as pool:
            messages = set(pool.map(message, range(100)))
    finally:
        sys.setswitchinterval(interval)
    assert len(messages) == 1 and "it has no 'classifier.weight'" in messages.pop()  # so it was read


def test_checkpoints_written_by_python_2(tmp_path):
    """They can hold byte strings that are not valid UTF-8."""
    written, path = save({"state_dict": weights("osnet_x0_25"), "name": "XXXX"}, tmp_path), tmp_path / "x.pth"
    rewrite_pickle(written, path, b"X\x04\x00\x00\x00XXXX", b"U\x04caf\xe9")
    assert_holds(load_torchreid(path, "osnet_x0_25", input_size=SIZE), weights("osnet_x0_25"))


def test_defaults_are_torchreids_and_reported(tmp_path, caplog):
    path = save(weights("osnet_x0_25"), tmp_path)
    with caplog.at_level(logging.WARNING, logger="pi_torchreid"):
        model, config, _ = read_torchreid(path, "osnet_x0_25")
    assert model.preprocess == Preprocess((256, 128), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), "bilinear")
    assert config.eval.metric == "euclidean"
    (message,) = [record.getMessage() for record in caplog.records]
    for part in (str(path), "input_size=(256, 128)", "mean=(0.485", "std=(0.229", "metric=euclidean"):
        assert part in message


def test_given_settings_are_used_and_not_reported(tmp_path, caplog):
    path = save(weights("osnet_x0_25"), tmp_path)
    settings = {"input_size": (160, 64), "mean": (0.5, 0.5, 0.5), "std": (0.25, 0.25, 0.25)}
    with caplog.at_level(logging.WARNING, logger="pi_torchreid"):
        model, config, _ = read_torchreid(path, "osnet_x0_25", metric="cosine", **settings)
    assert model.preprocess == Preprocess((160, 64), (0.5, 0.5, 0.5), (0.25, 0.25, 0.25))
    assert config.eval.metric == "cosine"
    assert config.model.input_size == (160, 64)
    assert not caplog.records
    with pytest.raises(ValueError, match="manhattan"):
        load_torchreid(path, "osnet_x0_25", metric="manhattan")


def test_conversion_to_the_new_format(tmp_path):
    path = save(weights("pcb_p4"), tmp_path)
    settings = {"input_size": SIZE, "mean": (0.5, 0.5, 0.5), "std": (0.25, 0.25, 0.25)}
    convert_torchreid(path, "pcb_p4", tmp_path / "new.safetensors", **settings)
    converted, header = load_model(tmp_path / "new.safetensors")
    assert_holds(converted, weights("pcb_p4"))
    assert converted.preprocess == Preprocess(SIZE, settings["mean"], settings["std"])
    assert (header.metric, header.num_classes, header.training_data) == ("euclidean", CLASSES, [])


@pytest.mark.parametrize(
    ("saved", "arch", "message"),
    [
        ("osnet_x0_25", "osnet_x0_5", "size mismatch"),
        ("osnet_x0_25", "osnet_ain_x0_25", "Missing key"),
        ("osnet_ibn_x1_0", "osnet_x1_0", "Unexpected key"),
        ("resnet50", "resnet50_ibn_b", "Missing key"),
        ("resnet50", "resnet50_fc512", "Missing key"),
        ("pcb_p6", "pcb_p4", "Unexpected key"),
        ("pcb_p4", "pcb_p6", "Missing key"),
        ("resnet50", "pcb_p6", "classifier.0.weight"),
        ("pcb_p6", "resnet50", "classifier.weight"),
    ],
)
def test_wrong_architecture_is_an_error(tmp_path, saved, arch, message):
    path = save(weights(saved), tmp_path)
    with pytest.raises(ValueError, match=f"is not a '{arch}' checkpoint(.|\n)*{message}"):
        load_torchreid(path, arch)


def test_other_mistakes_are_explained(tmp_path):
    with pytest.raises(ValueError, match="Unknown torchreid architecture 'resnet18'.*pcb_p6"):
        load_torchreid("unused.pth", "resnet18")
    with pytest.raises(FileNotFoundError):
        load_torchreid(tmp_path / "missing.pth", "resnet50")
    for content in ([1, 2], {"epoch": 3}, {"state_dict": None}):
        with pytest.raises(ValueError, match="holds no model weights"):
            load_torchreid(save(content, tmp_path), "resnet50")


class Unsafe:
    def __reduce__(self):
        return print, ("this must not run",)


def test_files_that_could_run_code_are_refused(tmp_path, capsys):
    for extra in (Unsafe(), np.zeros(2), np.float64(0.5)):  # of NumPy, only float32 numbers are known to be needed
        with pytest.raises(ValueError, match="could run code"):
            load_torchreid(save({"state_dict": {}, "extra": extra}, tmp_path), "resnet50")
    assert "must not run" not in capsys.readouterr().out
