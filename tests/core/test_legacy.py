"""Old checkpoints in new models, and both models side by side."""

import logging

import numpy as np
import pytest
import torch

from pi_torchreid import BACKBONES, HEADS, Preprocess, build_model, measure_features, models
from pi_torchreid._init import init_weights
from pi_torchreid.checkpoint import load_model
from pi_torchreid.config import ModelConfig
from pi_torchreid.legacy import ARCHITECTURES, convert_torchreid, load_torchreid, read_torchreid

SIZE = (96, 48)
NUM_CLASSES = 7


def old_model(arch, num_classes=NUM_CLASSES):
    """An old model in which no two tensors are alike, unlike in a new one."""
    torch.manual_seed(0)
    model = models.build_model(arch, num_classes, loss="triplet", pretrained=False)
    with torch.no_grad():
        for value in model.state_dict().values():
            if value.is_floating_point():
                value.add_(0.1 * value.abs().mean().clamp(min=0.1) * torch.rand_like(value))
    return model


def save(content, tmp_path):
    path = tmp_path / "old.pth.tar"
    torch.save(content, path)
    return path


def test_every_old_model_is_covered():
    assert set(ARCHITECTURES) == set(models.__dict__["__model_factory"])
    assert len(ARCHITECTURES) == 15


@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_outputs_equal_the_old_model(tmp_path, arch):
    old = old_model(arch)
    new = load_torchreid(save(old.state_dict(), tmp_path), arch, input_size=SIZE)
    images = torch.randn(4, 3, *SIZE)

    assert not new.training
    with torch.no_grad():
        output = new(images)
        assert torch.equal(output.embedding, old.eval()(images))

    torch.manual_seed(1)  # for PCB's dropout
    old_logits, old_features = old.train()(images)
    torch.manual_seed(1)
    output = new.train()(images)
    old_logits = old_logits if isinstance(old_logits, list) else [old_logits]
    logits = list(output.logits.values())
    assert len(logits) == len(old_logits)
    assert all(torch.equal(a, b) for a, b in zip(logits, old_logits, strict=True))
    assert torch.equal(output.metric_features["global"], old_features)
    assert torch.equal(output.embedding, old_features)

    # The next training step is equal too: gradients and batch-norm statistics.
    sum(x.square().mean() for x in [*old_logits, old_features]).backward()
    sum(x.square().mean() for x in [*logits, output.metric_features["global"]]).backward()
    gradients = {name.partition(".")[2]: parameter.grad for name, parameter in new.named_parameters()}
    assert gradients.keys() == dict(old.named_parameters()).keys()
    assert all(torch.equal(gradients[name], parameter.grad) for name, parameter in old.named_parameters())
    state = {name.partition(".")[2]: value for name, value in new.state_dict().items()}
    assert all(torch.equal(state[name], value) for name, value in old.state_dict().items())


@pytest.mark.parametrize("arch", [arch for arch in ARCHITECTURES if "ibn_" not in arch or "osnet" in arch])
def test_initialisation_equals_the_old_model(arch):
    """Drawing the same random numbers, both give the same weights."""
    old = models.build_model(arch, NUM_CLASSES, pretrained=False)
    backbone_options, head_options = ({**options} for options in ARCHITECTURES[arch])
    backbone = BACKBONES.build(backbone_options.pop("name"), SIZE, False, **backbone_options)
    head = HEADS.build(head_options.pop("name"), measure_features(backbone), NUM_CLASSES, **head_options)
    torch.manual_seed(0)
    old._init_params()
    torch.manual_seed(0)
    init_weights(backbone)
    init_weights(head)
    state = {**backbone.state_dict(), **head.state_dict()}
    assert state.keys() == old.state_dict().keys()
    assert all(torch.equal(state[name], value) for name, value in old.state_dict().items())


@pytest.mark.parametrize("arch", ["osnet_ibn_x1_0", "osnet_ain_x1_0", "resnet50_ibn_a", "resnet50_ibn_b", "pcb_p6"])
def test_new_models_start_like_the_old_ones(arch):
    """What the constructors leave behind, as opposed to what ``init_weights`` does."""
    old = models.build_model(arch, 1000, pretrained=False).state_dict()
    backbone, head = ARCHITECTURES[arch]
    config = ModelConfig.model_validate({"init": "random", "input_size": SIZE, "backbone": backbone, "head": head})
    new = {name.partition(".")[2]: value for name, value in build_model(config, 1000).state_dict().items()}
    assert new.keys() == old.keys()
    for name, value in old.items():
        if "ibn_" in arch and "osnet" not in arch and name.startswith("classifier"):
            continue  # those two left the classifier at PyTorch's default
        if value.is_floating_point() and value.numel() > 5000:
            assert new[name].std().item() == pytest.approx(value.std().item(), rel=0.1), name
        elif value.unique().numel() == 1:
            assert torch.equal(new[name], value), name


@pytest.mark.parametrize("arch", ["osnet_x0_25", "pcb_p4"])
@pytest.mark.parametrize("form", ["plain", "wrapped", "prefixed", "engine"])
def test_checkpoint_forms(tmp_path, arch, form):
    old = old_model(arch, num_classes=11).eval()
    state = old.state_dict()
    prefixed = {f"module.{name}": value for name, value in state.items()}  # from nn.DataParallel
    content = {
        "plain": state,
        "wrapped": {"state_dict": state, "epoch": 3},
        "prefixed": prefixed,
        "engine": {
            "state_dict": prefixed,
            "epoch": 3,
            "rank1": np.float32(0.5),
            "optimizer": torch.optim.Adam(old.parameters()).state_dict(),
        },
    }[form]
    model, _, num_classes = read_torchreid(save(content, tmp_path), arch, input_size=SIZE)
    assert num_classes == 11
    images = torch.randn(2, 3, *SIZE)
    with torch.no_grad():
        output = model(images)
        assert torch.equal(output.embedding, old(images))
    assert all(logits.shape == (2, 11) for logits in output.logits.values())


def test_checkpoint_from_a_gpu_that_is_not_here(tmp_path, monkeypatch):
    old = old_model("osnet_x0_25")
    with monkeypatch.context() as patch:
        patch.setattr(torch.serialization, "location_tag", lambda storage: "cuda:99")
        path = save(old.state_dict(), tmp_path)
    assert b"cuda:99" in path.read_bytes()
    model = load_torchreid(path, "osnet_x0_25", input_size=SIZE)
    assert {parameter.device.type for parameter in model.parameters()} == {"cpu"}


def test_weights_older_than_batch_counters(tmp_path):
    old = old_model("osnet_x0_25").eval()
    state = {name: value for name, value in old.state_dict().items() if "num_batches_tracked" not in name}
    model = load_torchreid(save(state, tmp_path), "osnet_x0_25", input_size=SIZE)
    images = torch.randn(2, 3, *SIZE)
    assert torch.equal(model(images).embedding, old(images))


def test_defaults_are_torchreids_and_reported(tmp_path, caplog):
    path = save(old_model("osnet_x0_25").state_dict(), tmp_path)
    with caplog.at_level(logging.WARNING, logger="pi_torchreid"):
        model, config, _ = read_torchreid(path, "osnet_x0_25")
    assert model.preprocess == Preprocess((256, 128), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), "bilinear")
    assert config.eval.metric == "euclidean"
    (message,) = [record.getMessage() for record in caplog.records]
    for part in (str(path), "input_size=(256, 128)", "mean=(0.485", "std=(0.229", "metric=euclidean"):
        assert part in message


def test_given_settings_are_used_and_not_reported(tmp_path, caplog):
    path = save(old_model("osnet_x0_25").state_dict(), tmp_path)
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
    old = old_model("pcb_p4").eval()
    path = save(old.state_dict(), tmp_path)
    settings = {"input_size": SIZE, "mean": (0.5, 0.5, 0.5), "std": (0.25, 0.25, 0.25)}
    convert_torchreid(path, "pcb_p4", tmp_path / "new.safetensors", **settings)
    converted, header = load_model(tmp_path / "new.safetensors")
    images = torch.randn(2, 3, *SIZE)
    assert torch.equal(converted(images).embedding, old(images))
    assert converted.preprocess == Preprocess(SIZE, settings["mean"], settings["std"])
    assert (header.metric, header.num_classes, header.training_data) == ("euclidean", NUM_CLASSES, [])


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
    path = save(old_model(saved).state_dict(), tmp_path)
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
    with pytest.raises(ValueError, match="could run code"):
        load_torchreid(save({"state_dict": {}, "extra": Unsafe()}, tmp_path), "resnet50")
    assert "must not run" not in capsys.readouterr().out
