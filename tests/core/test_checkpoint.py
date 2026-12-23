import contextlib
import json
import logging
import os
import random
import stat
import subprocess
import sys
import time

import numpy as np
from pydantic import ValidationError
import pytest
from safetensors import safe_open
from safetensors.torch import save_file
import torch
from torch import nn

from pi_torchreid import BACKBONES, HEADS, Config, Preprocess, build_model
from pi_torchreid import checkpoint as ckpt
import pi_torchreid.registry as registry
from pi_torchreid.writing import replace_file

from .conftest import ToyBackbone, ToyHead

pytestmark = pytest.mark.usefixtures("toy_components")


def toy_config(model=None, **sections):
    model = {"init": "random", "backbone": {"name": "toy"}, "head": {"name": "toy"}} | (model or {})
    return Config.model_validate({"model": model, "data": {"train": ["market1501"]}} | sections)


def toy_model(config=None, num_classes=5):
    """A model whose weights and batch-norm statistics all differ from a new one's."""
    model = build_model((config or toy_config()).model, num_classes)
    with torch.no_grad():
        for value in model.state_dict().values():
            value.copy_(torch.rand(value.shape) if value.is_floating_point() else value + 7)
    return model


def assert_same_state(model, expected):
    expected = expected if isinstance(expected, dict) else expected.state_dict()
    state = model.state_dict()
    assert state.keys() == expected.keys()
    for name, value in expected.items():
        assert torch.equal(state[name].cpu(), value.cpu()), name  # DataParallel moves models to the GPU


def copy_state(model):
    return {name: value.clone() for name, value in model.state_dict().items()}


@pytest.fixture
def path(tmp_path):
    return tmp_path / "model.safetensors"


@pytest.fixture
def saved(path):
    config = toy_config()
    model = toy_model(config)
    ckpt.save_model(path, model, config, 5)
    return model


def edit_header(path, **changes):
    """Rewrites a file's header, as another version of the library would have written it."""
    with safe_open(path, "pt") as file:
        metadata = file.metadata()
        state = {name: file.get_tensor(name).clone() for name in file.keys()}  # noqa: SIM118
    header = json.loads(metadata["pi_torchreid"]) | changes
    save_file(state, path, metadata | {"pi_torchreid": json.dumps(header)})


# --- model.safetensors ---------------------------------------------------------------


def test_model_round_trip_is_exact(path):
    config = toy_config(
        {"init": "pretrained", "input_size": [48, 24], "backbone": {"name": "toy", "width": 4, "cls_token": True}},
        eval={"metric": "euclidean"},
    )
    model = toy_model(config)
    model.backbone.preprocess = Preprocess((48, 24), (0.1, 0.2, 0.3), (0.4, 0.5, 0.6), "bicubic")
    ckpt.save_model(path, model, config, 5, results={"market1501": {"mAP": np.float32(0.5), "minp": float("nan")}})

    loaded, header = ckpt.load_model(path)
    assert_same_state(loaded, model)
    assert not loaded.training
    assert loaded.backbone.pretrained is False  # must not download, whatever the config says
    assert loaded.preprocess == model.preprocess
    images = torch.rand(3, 3, 48, 24)
    assert torch.equal(loaded(images).embedding, model.eval()(images).embedding)

    assert header == ckpt.read_header(path)
    assert header.config == config
    assert header.metric == "euclidean"
    assert header.results == {"market1501": {"mAP": 0.5, "minp": None}}


def test_header_is_the_documented_json(path, saved):
    with safe_open(path, "pt") as file:
        header = json.loads(file.metadata()["pi_torchreid"])
    config = header.pop("config")
    assert config["model"]["backbone"] == {"name": "toy"}
    assert config["losses"][1] == {"name": "triplet", "weight": 1.0, "margin": 0.3}
    assert header == {
        "format": 1,
        "library": ckpt.pi_torchreid.__version__,
        "num_classes": 5,
        "metric": "cosine",
        "preprocess": {
            "size": [32, 16],
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
            "interpolation": "bilinear",
        },
        "licence": {"weights": None, "backbone": "mit", "backbone_source": "toy/weights"},
        "training_data": ["market1501"],
        "results": {},
        "plugins": {},
    }


def test_publishing_details_can_be_given(path):
    config = toy_config()
    ckpt.save_model(path, toy_model(config), config, 5, training_data=["a", "b"], weights_licence="cc-by-4.0")
    header = ckpt.read_header(path)
    assert header.training_data == ["a", "b"]
    assert header.licence.weights == "cc-by-4.0"


LOCAL_PATHS = {
    "posix": "/srv/secret/kept.txt",
    "home": "~/secret/kept.txt",
    "other_home": "~secret/kept.txt",
    "drive": "C:\\secret\\kept.txt",
    "drive_with_slashes": "d:/secret/kept.txt",
    "network": "\\\\secret\\share\\kept.txt",
    "url": "file:///srv/secret/kept.txt",
    "folder": "/srv/secret/kept.txt/",
    "relative": "../../home/secret/kept.txt",
    "here": "./secret/kept.txt",
    "current_drive": "\\Users\\secret\\kept.txt",
    "in_an_argument": "--file=/home/secret/kept.txt",
    "after_a_colon": "path:/home/secret/kept.txt",
    "in_a_sentence": "labels from /home/secret/kept.txt",
    "variable": "$HOME/secret/kept.txt",
    "variable_in_braces": "${HOME}/secret/kept.txt",
    "windows_variable": "%USERPROFILE%\\secret\\kept.txt",
}


@pytest.mark.parametrize(
    "home", ["/home/secret", "/Users/secret/", "C:\\Users\\secret", "~secret", "--root=/home/secret"]
)
def test_shared_file_names_no_home_folder(path, home):
    config = toy_config(losses=[{"name": "x", "folder": home}], data={"train": [{"name": "toy", "labels": home}]})
    model = toy_model(toy_config())
    model.backbone.source = home
    ckpt.save_model(path, model, config, 5)
    assert b"secret" not in path.read_bytes()
    assert ckpt.read_header(path).licence.backbone_source == "~"


@pytest.mark.parametrize("local", LOCAL_PATHS.values(), ids=LOCAL_PATHS)
def test_shared_file_names_no_local_path(path, tmp_path, monkeypatch, local):
    class HeadWithPath(ToyHead):
        def __init__(self, info, num_classes, note=None):
            super().__init__(info, num_classes)

    monkeypatch.setitem(HEADS._factories, "with_path", HeadWithPath)
    config = toy_config(
        {"init": "../secret/start.safetensors", "head": {"name": "with_path", "note": {"deep": [local]}}},
        losses=[{"name": "x", "classes": local, "streams": {local: 1.0}}],
        data={
            "root": local,
            "train": [{"name": "toy", "labels": local}],
            "eval_transforms": [{"name": "y", "from": local}],
        },
        optim={"state": local},
    )
    before = config.model_copy(deep=True)
    model = toy_model(toy_config())
    model.backbone.source = local
    ckpt.save_model(path, model, config, 5, training_data=[local], results={local: {"mAP": 0.5}})

    assert b"secret" not in path.read_bytes()
    assert config == before
    loaded, header = ckpt.load_model(path)
    assert_same_state(loaded, model)
    images = torch.rand(3, 3, 32, 16)
    assert torch.equal(loaded(images).embedding, model.eval()(images).embedding)
    assert header.config.data.root == Config().data.root
    assert header.config.model.init == "start.safetensors"
    assert header.config.model.head.options == {"note": {"deep": ["kept.txt"]}}
    assert header.config.losses[0].options == {"classes": "kept.txt", "streams": {"kept.txt": 1.0}}
    assert header.config.optim.options == {"state": "kept.txt"}
    assert header.licence.backbone_source == "kept.txt"
    assert header.training_data == ["kept.txt"] and header.results == {"kept.txt": {"mAP": 0.5}}

    optimizer = torch.optim.SGD(model.parameters())
    ckpt.save_training_state(tmp_path / "last.pt", model, config, 5, epoch=1, optimizer=optimizer)
    assert ckpt.load_training_state(tmp_path / "last.pt").config == config


@pytest.mark.parametrize("text", ["secret/kept.txt", "secret\\kept.txt", "'/srv/secret/kept.txt'"])
def test_only_the_model_section_and_names_may_hold_a_slash(path, text):
    """There, "timm/vit_small" is a name. Elsewhere, nothing needs a text that could be a path."""
    sections = {
        "losses": [{"name": "x", "option": text}],
        "data": {"train": [{"name": "toy", "labels": text}], "transforms": [{"name": "y", "from": [text]}]},
        "optim": {"state": text},
    }
    ckpt.save_model(path, toy_model(), toy_config(**sections), 5)
    assert b"secret" not in path.read_bytes()
    config = ckpt.read_header(path).config
    kept = {config.losses[0].options["option"], config.data.train[0].options["labels"], config.optim.options["state"]}
    assert kept == {text.rpartition("/")[2].rpartition("\\")[2]}


@pytest.mark.parametrize(
    "text", ["timm/vit_small.v1", "a/b", "3e-4", "part_*", "https://example.org/a", "a:b", "hf-hub:a/b", "1 / 2", "~5"]
)
def test_other_text_is_shared_as_it_is(path, text, monkeypatch):
    class HeadWithNote(ToyHead):
        def __init__(self, info, num_classes, note):
            super().__init__(info, num_classes)

    monkeypatch.setitem(HEADS._factories, "with_note", HeadWithNote)
    config = toy_config({"head": {"name": "with_note", "note": text}})
    model = toy_model()
    model.backbone.source = text
    ckpt.save_model(path, model, config, 5, training_data=[text], results={text: {f"rank1/{text}": 0.5}})
    header = ckpt.read_header(path)
    assert header.config == config
    assert (header.licence.backbone_source, header.training_data) == (text, [text])
    assert header.results == {text: {f"rank1/{text}": 0.5}}


def test_native_input_size_is_the_saved_one(path, saved, monkeypatch):
    class Bigger(ToyBackbone):
        def __init__(self, input_size, pretrained):
            super().__init__(input_size or (64, 64), pretrained)

    monkeypatch.setitem(BACKBONES._factories, "toy", Bigger)
    assert ckpt.load_model(path)[0].head.info.grid == (8, 4)


def test_loading_does_not_need_the_file_given_as_init(path):
    config = toy_config()
    model = toy_model(config)
    config.model.init = "gone.safetensors"
    ckpt.save_model(path, model, config, 5)
    assert_same_state(ckpt.load_model(path)[0], model)


@pytest.mark.parametrize("change", ["missing", "unexpected", "shape"])
def test_loading_is_strict(path, saved, change):
    with safe_open(path, "pt") as file:
        metadata = file.metadata()
        state = {name: file.get_tensor(name).clone() for name in file.keys()}  # noqa: SIM118
    if change == "missing":
        del state["backbone.bn.running_mean"]
    elif change == "unexpected":
        state["backbone.bn.running_mean_2"] = torch.zeros(8)
    else:
        state["backbone.bn.running_mean"] = torch.zeros(9)
    save_file(state, path, metadata)
    with pytest.raises(RuntimeError, match=r"(?s)Cannot rebuild the model in .*running_mean"):
        ckpt.load_model(path)


class TiedHead(ToyHead):
    def __init__(self, info, num_classes):
        super().__init__(info, num_classes)
        self.second = nn.Linear(info.pooled_dim, num_classes)
        self.second.weight = self.classifier.weight
        self.transposed = nn.Parameter(torch.randn(4, 3).t())


def test_shared_and_oddly_laid_out_tensors(path, monkeypatch):
    monkeypatch.setitem(HEADS._factories, "tied", TiedHead)
    config = toy_config({"head": {"name": "tied"}})
    model = build_model(config.model, 5).to(memory_format=torch.channels_last)
    ckpt.save_model(path, model, config, 5)
    loaded, _ = ckpt.load_model(path)
    assert_same_state(loaded, model)
    assert loaded.head.second.weight is loaded.head.classifier.weight


def test_state_that_is_not_a_tensor_is_an_error(path, monkeypatch):
    class Extra(ToyHead):
        def get_extra_state(self):
            return {"a": 1}

        def set_extra_state(self, state):
            pass

    monkeypatch.setitem(HEADS._factories, "extra", Extra)
    config = toy_config({"head": {"name": "extra"}})
    with pytest.raises(TypeError, match="head._extra_state"):
        ckpt.save_model(path, build_model(config.model, 5), config, 5)
    assert not path.exists()


def wrap_backbone(model):
    model.backbone = torch.compile(model.backbone)
    return model


WRAPPERS = {
    "data_parallel": nn.DataParallel,
    "compile": torch.compile,
    "both": lambda model: nn.DataParallel(torch.compile(model)),
    "nested": lambda model: torch.compile(wrap_backbone(model)),
}


@pytest.mark.parametrize("wrapper", WRAPPERS.values(), ids=WRAPPERS.keys())
def test_wrappers_leave_no_trace(tmp_path, wrapper):
    config = toy_config()
    model = toy_model(config)
    expected = copy_state(model)
    wrapped = wrapper(model)
    assert wrapped.state_dict().keys() != expected.keys()

    ckpt.save_model(tmp_path / "model.safetensors", wrapped, config, 5)
    assert_same_state(ckpt.load_model(tmp_path / "model.safetensors")[0], expected)

    ckpt.save_training_state(
        tmp_path / "last.pt", wrapped, config, 5, epoch=1, optimizer=torch.optim.SGD([model.head.classifier.weight])
    )
    assert_same_state(ckpt.load_training_state(tmp_path / "last.pt").model, expected)

    other = build_model(config.model, 5)
    assert ckpt.load_for_finetuning(wrapper(other), tmp_path / "model.safetensors") == []
    # Its names may have changed with the wrapper, but not their order.
    for value, wanted in zip(other.state_dict().values(), expected.values(), strict=True):
        assert torch.equal(value.cpu(), wanted)


def test_a_real_submodule_named_module_keeps_its_name(path, monkeypatch):
    class Nested(ToyHead):
        def __init__(self, info, num_classes):
            super().__init__(info, num_classes)
            self.module = nn.Linear(2, 2)

    monkeypatch.setitem(HEADS._factories, "nested", Nested)
    config = toy_config({"head": {"name": "nested"}})
    model = build_model(config.model, 5)
    ckpt.save_model(path, nn.DataParallel(model), config, 5)
    assert_same_state(ckpt.load_model(path)[0], model)


# --- files that cannot be loaded -----------------------------------------------------


@pytest.mark.parametrize("load", [ckpt.load_model, ckpt.read_header])
def test_future_format_asks_for_an_upgrade(path, saved, load):
    # The rest of a future header may look different, so it must not be read first.
    edit_header(path, format=2, library="9.0", config="moved")
    with pytest.raises(ValueError, match=r"has format 2, written by pi-torchreid 9\.0.*must be upgraded"):
        load(path)


def test_added_header_fields_are_ignored_but_unknown_config_keys_are_not(path, saved):
    edit_header(path, colour="red")
    ckpt.load_model(path)
    config = toy_config().model_dump(mode="json")
    config["train"]["new_key"] = 1
    edit_header(path, config=config, library="1.9")
    with pytest.raises(ValueError, match=r"(?s)written by pi-torchreid 1\.9.*new_key") as error:
        ckpt.load_model(path)
    assert isinstance(error.value.__cause__, ValidationError)


@pytest.mark.parametrize("text", ["{", "[]", "{}", '{"format": "x", "library": "1"}'])
def test_damaged_header(path, text):
    save_file({"a": torch.zeros(1)}, path, {"pi_torchreid": text})
    with pytest.raises(ValueError, match="damaged"):
        ckpt.read_header(path)


def test_other_files_are_refused(path, saved, tmp_path):
    path.write_bytes(path.read_bytes()[:-10])
    with pytest.raises(ValueError, match="not a readable"):
        ckpt.load_model(path)
    torch.save({"state_dict": {}}, tmp_path / "old.pth.tar")
    with pytest.raises(ValueError, match="must be converted"):
        ckpt.load_model(tmp_path / "old.pth.tar")
    with pytest.raises(ValueError, match="was not written by"):
        ckpt.load_training_state(tmp_path / "old.pth.tar")
    save_file({"a": torch.zeros(1)}, path)
    with pytest.raises(ValueError, match="no pi-torchreid header"):
        ckpt.load_model(path)
    with pytest.raises(ValueError, match="not a readable training state"):
        ckpt.load_training_state(path)
    for load in (ckpt.load_model, ckpt.load_training_state):
        with pytest.raises(FileNotFoundError):
            load(tmp_path / "missing")


class FakePlugin:
    """What importlib.metadata reports for an installed plugin."""

    class dist:  # noqa: N801
        name, version = "my-reid", "0.1"


@pytest.fixture
def plugin_file(path, monkeypatch):
    """A file whose head came from a plugin."""
    plugin = FakePlugin()
    monkeypatch.setattr(ckpt, "load_plugins", lambda: (plugin,))
    monkeypatch.setitem(HEADS._factories, "plugin_head", ToyHead)
    monkeypatch.setitem(HEADS._origins, "plugin_head", ("my_reid", plugin))
    config = toy_config({"head": {"name": "plugin_head"}})
    ckpt.save_model(path, build_model(config.model, 5), config, 5)
    assert ckpt.read_header(path).plugins == {"my-reid": "0.1"}
    return path


def test_missing_plugin_is_named(plugin_file, monkeypatch):
    monkeypatch.delitem(HEADS._factories, "plugin_head")
    monkeypatch.setattr(ckpt, "load_plugins", lambda: ())
    with pytest.raises(ValueError, match=r"needs the head 'plugin_head'.*my-reid 0\.1 \(not installed\)"):
        ckpt.load_model(plugin_file)
    edit_header(plugin_file, plugins={})
    with pytest.raises(ValueError, match="Import the module that registers it first"):
        ckpt.load_model(plugin_file)


def test_other_plugin_version_is_named(plugin_file, monkeypatch):
    monkeypatch.delitem(HEADS._factories, "plugin_head")
    edit_header(plugin_file, plugins={"my-reid": "0.3"})
    with pytest.raises(ValueError, match=r"my-reid 0\.3 \(0\.1 is installed\)"):
        ckpt.load_model(plugin_file)


def test_modules_named_in_a_file_are_never_imported(path, saved, tmp_path, monkeypatch):
    (tmp_path / "evil_module.py").write_text("raise SystemExit('imported')")
    monkeypatch.syspath_prepend(tmp_path)
    config = toy_config().model_dump(mode="json")
    config["model"]["head"]["name"] = "evil_module"
    config["train"]["trainer"] = "evil_module"
    config["losses"] = [{"name": "evil_module"}]
    edit_header(path, plugins={"evil_module": "1.0"}, config=config)
    with pytest.raises(ValueError, match="needs the head 'evil_module'"):
        ckpt.load_model(path)
    assert "evil_module" not in sys.modules


def test_training_state_cannot_run_code(tmp_path):
    class Evil:
        def __reduce__(self):
            return os.mkdir, (str(tmp_path / "executed"),)

    torch.save({"header": "{}", "model": Evil()}, tmp_path / "last.pt")
    with pytest.raises(ValueError, match="not a readable training state"):
        ckpt.load_training_state(tmp_path / "last.pt")
    assert not (tmp_path / "executed").exists()


# --- fine-tuning ---------------------------------------------------------------------


def test_finetuning_with_other_identities(path, saved, caplog):
    model = toy_model(num_classes=9)
    before = copy_state(model)
    with caplog.at_level(logging.INFO, "pi_torchreid"):
        skipped = ckpt.load_for_finetuning(model, path)
    assert skipped == ["head.classifier.bias", "head.classifier.weight"]
    assert "head.classifier.weight is [5, 16] in the file and [9, 16] in the new model" in caplog.text
    expected = {name: value if "classifier" in name else saved.state_dict()[name] for name, value in before.items()}
    assert_same_state(model, expected)


def test_finetuning_with_the_same_head_loads_everything(path, saved):
    model = toy_model()
    assert ckpt.load_for_finetuning(model, path) == []
    assert_same_state(model, saved)


def test_finetuning_with_another_head(path, saved, monkeypatch, caplog):
    class Deeper(ToyHead):
        def __init__(self, info, num_classes):
            super().__init__(info, num_classes)
            self.classifier = nn.Linear(info.pooled_dim, num_classes, bias=False)
            self.neck = nn.BatchNorm1d(info.pooled_dim)

    monkeypatch.setitem(HEADS._factories, "deeper", Deeper)
    model = build_model(toy_config({"head": {"name": "deeper"}}).model, 5)
    with caplog.at_level(logging.INFO, "pi_torchreid"):
        skipped = ckpt.load_for_finetuning(model, path)
    assert "head.classifier.bias" in skipped and "head.neck.weight" in skipped
    assert "head.classifier.bias is not in the new model" in caplog.text
    assert "head.neck.weight is not in the file" in caplog.text
    assert torch.equal(model.head.classifier.weight, saved.head.classifier.weight)


def test_finetuning_keeps_normalisation_but_not_size(path):
    config = toy_config()
    model = toy_model(config)
    model.backbone.preprocess = Preprocess((32, 16), (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), "bicubic")
    ckpt.save_model(path, model, config, 5)
    tuned = build_model(toy_config({"input_size": [48, 24]}).model, 5)
    ckpt.load_for_finetuning(tuned, path)
    assert tuned.preprocess == Preprocess((48, 24), (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), "bicubic")


@pytest.mark.parametrize("options", [{"width": 4}, {"cls_token": True}])
def test_finetuning_needs_the_whole_backbone(path, saved, options):
    model = toy_model(toy_config({"backbone": {"name": "toy"} | options}))
    before = copy_state(model)
    with pytest.raises(ValueError, match=r"(?s)does not match the new model:\n  backbone\..*input size \(32, 16\)"):
        ckpt.load_for_finetuning(model, path)
    assert_same_state(model, before)


# --- last.pt -------------------------------------------------------------------------


class RunningScale(nn.Module):
    """A loss that depends on the steps before."""

    def __init__(self):
        super().__init__()
        self.register_buffer("average", torch.ones(()))

    def forward(self, x):
        self.average.lerp_(x.detach().square().mean(), 0.5)
        return x.square().mean() / self.average


def training_objects(model):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    scaler = torch.amp.GradScaler("cpu", init_scale=8.0, growth_interval=3)
    return optimizer, scaler, {"scale": RunningScale().to(next(model.parameters()).device)}


def train(model, optimizer, scaler, losses, steps):
    """Dropout and data use the random states of PyTorch, NumPy and Python."""
    device = next(model.parameters()).device
    for _ in range(steps):
        images = torch.rand(4, 3, 32, 16) * np.random.rand() + random.random()
        loss = losses["scale"](model(images.to(device)).logits["global"])
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"))],
)
def test_resumed_run_equals_an_uninterrupted_one(tmp_path, device):
    config = toy_config({"init": "pretrained"})
    model = toy_model(config).to(device)
    objects = training_objects(model)
    train(model, *objects, steps=3)
    optimizer, scaler, losses = objects
    ckpt.save_training_state(
        tmp_path / "last.pt",
        model,
        config,
        5,
        epoch=3,
        optimizer=optimizer,
        scaler=scaler,
        losses=losses,
        images="7 images",
    )
    train(model, *objects, steps=3)

    state = ckpt.load_training_state(tmp_path / "last.pt")
    assert (state.epoch, state.config, state.images) == (3, config, "7 images")
    assert state.model.backbone.pretrained is False
    assert state.model.training
    resumed = state.model.to(device)
    new_objects = training_objects(resumed)
    random.random(), np.random.rand(), torch.rand(1)
    state.restore(*new_objects)
    train(resumed, *new_objects, steps=3)

    assert_same_state(resumed, model)
    assert new_objects[1].state_dict() == scaler.state_dict()
    assert_same_state(new_objects[2]["scale"], losses["scale"])


def test_restoring_other_training_objects_is_an_error(tmp_path):
    config = toy_config()
    model = toy_model(config)
    optimizer, scaler, losses = training_objects(model)
    path = tmp_path / "last.pt"
    ckpt.save_training_state(path, model, config, 5, epoch=1, optimizer=optimizer, scaler=scaler, losses=losses)
    state = ckpt.load_training_state(path)
    with pytest.raises(ValueError, match="saved with a scaler, but none was given"):
        state.restore(optimizer, None, losses)
    with pytest.raises(ValueError, match="other losses: scale, not none"):
        state.restore(optimizer, scaler)
    ckpt.save_training_state(path, model, config, 5, epoch=1, optimizer=optimizer)
    with pytest.raises(ValueError, match="saved with no scaler, but one was given"):
        ckpt.load_training_state(path).restore(optimizer, scaler)


@pytest.mark.parametrize("key", ["header", "epoch", "model", "optimizer", "scaler", "losses", "images", "random"])
def test_incomplete_training_state_is_named(tmp_path, key):
    config, path = toy_config(), tmp_path / "last.pt"
    model = toy_model(config)
    ckpt.save_training_state(path, model, config, 5, epoch=1, optimizer=torch.optim.SGD(model.parameters()))
    state = torch.load(path)
    del state[key]
    torch.save(state, path)
    with pytest.raises(ValueError, match=rf"last\.pt was not written by .*it has no {key}$"):
        ckpt.load_training_state(path)


def test_state_that_could_not_be_resumed_is_refused_when_saving(tmp_path):
    config = toy_config()
    model = toy_model(config)
    optimizer = torch.optim.SGD(model.parameters())
    path = tmp_path / "last.pt"
    ckpt.save_training_state(path, model, config, 5, epoch=1, optimizer=optimizer)

    optimizer.param_groups[0]["custom"] = np.arange(3)
    with pytest.raises(ValueError, match="could not be loaded again"):
        ckpt.save_training_state(path, model, config, 5, epoch=2, optimizer=optimizer)
    assert ckpt.load_training_state(path).epoch == 1


# --- writing -------------------------------------------------------------------------


@pytest.mark.parametrize("error", [OSError("disk full"), KeyboardInterrupt()])
def test_failed_save_keeps_the_previous_file(path, saved, monkeypatch, error):
    def fail(state, file, metadata):
        file.write_bytes(b"half")
        raise error

    before = path.read_bytes()
    monkeypatch.setattr(ckpt, "save_file", fail)
    config = toy_config()
    with pytest.raises(
        type(error), match=r"model\.safetensors could not .*before is unchanged" if str(error) else None
    ):
        ckpt.save_model(path, toy_model(config), config, 5)
    assert path.read_bytes() == before
    assert os.listdir(path.parent) == [path.name]


@pytest.mark.skipif(sys.platform == "win32", reason="needs resource limits")
@pytest.mark.parametrize("save", ["save_training_state", "save_model", "save_config"])
def test_a_full_disk_is_named_and_keeps_the_previous_file(tmp_path, save):
    """A limit on the size of files stands in for a full disk. PyTorch's own message names neither."""
    code = """
import resource, signal, sys
import torch
from torch import nn
from pi_torchreid import Backbone, Config, Preprocess, ReIDModel, checkpoint
from pi_torchreid.config import save_config

class Tiny(Backbone):
    preprocess = Preprocess((32, 16))

backbone = Tiny()
backbone.layer = nn.Linear(300, 300)
model, config, path = ReIDModel(backbone, nn.Identity()), Config(), sys.argv[1]
saves = {
    "save_model": lambda: checkpoint.save_model(path, model, config, 5),
    "save_config": lambda: save_config(config, path),
    "save_training_state": lambda: checkpoint.save_training_state(
        path, model, config, 5, epoch=1, optimizer=torch.optim.SGD(model.parameters())
    ),
}
saves[sys.argv[2]]()
before = open(path, "rb").read()
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
resource.setrlimit(resource.RLIMIT_FSIZE, (500, resource.RLIM_INFINITY))
try:
    saves[sys.argv[2]]()
except OSError as error:
    print(error)
assert open(path, "rb").read() == before
"""
    path = tmp_path / "file"
    result = subprocess.run([sys.executable, "-c", code, str(path), save], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert f"{path} could not be written completely; is the disk full?" in result.stdout
    assert "before is unchanged" in result.stdout
    assert os.listdir(tmp_path) == ["file"]


def test_killed_save_keeps_the_previous_file(path, saved):
    """Kills a real save halfway. safetensors first writes to a file with a name of its own."""
    code = """
import sys
from pathlib import Path
from safetensors.torch import save_file
import torch
from pi_torchreid.writing import replace_file

state = {"big": torch.ones(50_000_000)}
while True:
    replace_file(Path(sys.argv[1]), lambda file: save_file(state, file))
"""

    def being_written():
        sizes = []
        for file in path.parent.rglob("*"):
            with contextlib.suppress(FileNotFoundError):  # renamed or deleted since
                sizes.append(file.stat().st_size if file.is_file() and file != path else 0)
        return any(sizes)

    process = subprocess.Popen([sys.executable, "-c", code, str(path)])
    try:
        deadline = time.monotonic() + 60
        while not being_written():
            assert process.poll() is None and time.monotonic() < deadline
            time.sleep(0.001)
    finally:
        process.kill()
        process.wait()
    with safe_open(path, "pt") as file:  # complete, whether the old file or a new one
        assert all(file.get_tensor(name) is not None for name in file.keys())  # noqa: SIM118

    # Another run could still be writing what was left, so it is only removed once it is old.
    ckpt.save_model(path, saved, toy_config(), 5)
    for left in list(path.parent.glob("*.tmp-*")):
        for file in (*left.iterdir(), left):
            os.utime(file, (0, 0))
    ckpt.save_model(path, saved, toy_config(), 5)
    assert_same_state(ckpt.load_model(path)[0], saved)
    assert os.listdir(path.parent) == [path.name]


def test_overlapping_saves_to_one_path_do_not_mix(tmp_path):
    path = tmp_path / "file"

    def write(file):
        file.write_text("first, ")
        replace_file(path, lambda other: other.write_text("second"))
        assert path.read_text() == "second"
        with file.open("a") as unfinished:
            unfinished.write("now complete")

    replace_file(path, write)
    assert path.read_text() == "first, now complete"
    assert os.listdir(tmp_path) == [path.name]


def test_new_folders_symbolic_links_and_permissions(tmp_path):
    config = toy_config()
    target, link = tmp_path / "runs" / "one" / "model.safetensors", tmp_path / "latest.safetensors"
    ckpt.save_model(target, toy_model(config), config, 5)
    link.symlink_to(target)
    model = toy_model(config)
    ckpt.save_model(link, model, config, 5)
    assert link.is_symlink()
    assert_same_state(ckpt.load_model(target)[0], model)
    # Readable by the same people as any other new file.
    (tmp_path / "plain").touch()
    assert stat.S_IMODE(target.stat().st_mode) == stat.S_IMODE((tmp_path / "plain").stat().st_mode)


def test_real_plugins_are_looked_up():
    assert ckpt.load_plugins is registry.load_plugins
