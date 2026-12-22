"""OSNet and ResNet-50. test_legacy.py compares their outputs with the old models."""

import gdown
import pytest
import torch
import torchvision

from pi_torchreid import BackboneOutput, FeatureInfo, Preprocess, build_model, measure_features, models
from pi_torchreid.backbones.osnet import VARIANTS
from pi_torchreid.config import ModelConfig
from pi_torchreid.legacy import ARCHITECTURES
from pi_torchreid.registry import BACKBONES


def build(name, input_size=None, pretrained=False, **options):
    return BACKBONES.build(name, input_size, pretrained, **options)


def assert_same_weights(backbone, old_model):
    old = old_model.state_dict()
    for name, value in backbone.state_dict().items():
        assert torch.equal(value, old[name]), name


@pytest.mark.parametrize(
    ("name", "options", "expected"),
    [
        ("osnet_x1_0", {}, FeatureInfo(512, 512, (16, 8), False)),
        ("osnet_x0_25", {}, FeatureInfo(512, 128, (16, 8), False)),
        ("osnet_ain_x0_5", {}, FeatureInfo(512, 256, (16, 8), False)),
        ("resnet50", {}, FeatureInfo(2048, 2048, (8, 4), False)),
        ("resnet50", {"last_stride": 1}, FeatureInfo(2048, 2048, (16, 8), False)),
        ("resnet50", {"last_stride": 1, "fc_dim": 512}, FeatureInfo(512, 2048, (16, 8), False)),
    ],
)
def test_native_size_and_features(name, options, expected):
    backbone = build(name, **options)
    assert backbone.preprocess == Preprocess((256, 128))
    assert measure_features(backbone) == expected
    assert backbone.source.startswith("https://")
    assert backbone.licence == ("mit" if "osnet" in name else "bsd-3-clause")


@pytest.mark.parametrize("name", ["osnet_x0_25", "osnet_ain_x0_25", "resnet50"])
def test_other_input_sizes(name):
    backbone = build(name, (192, 192))
    assert backbone.preprocess.size == (192, 192)
    output = backbone(torch.randn(2, 3, 192, 192))
    assert isinstance(output, BackboneOutput)
    assert output.patches.shape[2] == output.patches.shape[3]


def test_options_come_from_the_config():
    config = {"init": "random", "backbone": {"name": "resnet50", "last_stride": 1, "ibn": "a"}, "head": {"name": "pcb"}}
    model = build_model(ModelConfig.model_validate(config), num_classes=5)
    assert model(torch.randn(2, 3, 256, 128)).embedding.shape == (2, 6 * 2048)


@pytest.mark.parametrize("options", [{"ibn": "c"}, {"ibn": ""}, {"last_stride": 3}])
def test_wrong_resnet_options_are_errors(options):
    with pytest.raises(ValueError, match=f"{next(iter(options))} must be"):
        build("resnet50", **options)


@pytest.mark.parametrize("name", ["osnet_x0_25", "osnet_ibn_x1_0", "osnet_ain_x0_25", "resnet50"])
def test_every_parameter_is_used_and_grouped(name):
    backbone = build(name, (64, 32))
    output = backbone(torch.randn(2, 3, 64, 32))
    output.pooled.square().sum().backward()
    assert all(parameter.grad is not None for parameter in backbone.parameters())
    groups = backbone.param_groups(lr=0.1, weight_decay=0.05)
    assert sum(len(group["params"]) for group in groups) == len(list(backbone.parameters()))


# --- ImageNet weights, from made-up files where the downloads would be ---------------


@pytest.fixture
def torch_home(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_HOME", str(tmp_path))
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "hub" / "checkpoints").mkdir(parents=True)

    def no_network(*args, **kwargs):
        raise AssertionError("tests must not download anything")

    monkeypatch.setattr(torch.hub, "download_url_to_file", no_network)
    monkeypatch.setattr(gdown, "download", no_network)
    return tmp_path


@pytest.mark.parametrize("name", VARIANTS)
def test_osnet_imagenet_weights(torch_home, name):
    weights = models.build_model(name, 1000, pretrained=False).state_dict()
    if name == "osnet_ain_x1_0":  # as in the published file
        weights = {f"module.{key}": value for key, value in weights.items()}
    torch.save(weights, torch_home / "checkpoints" / f"{name}_imagenet.pth")
    assert_same_weights(build(name, pretrained=True), models.build_model(name, 10, pretrained=True))


def test_osnet_download(torch_home, monkeypatch):
    weights = build("osnet_x0_25").state_dict()
    calls = []

    def download(url, output, quiet):
        calls.append((url, output))
        torch.save(weights, output)

    monkeypatch.setattr(gdown, "download", download)
    (torch_home / "checkpoints").rmdir()
    for _ in range(2):
        backbone = build("osnet_x0_25", pretrained=True)
    assert calls == [(backbone.source, str(torch_home / "checkpoints" / "osnet_x0_25_imagenet.pth"))]
    assert all(torch.equal(value, weights[key]) for key, value in backbone.state_dict().items())


def test_osnet_rejects_other_weights(torch_home):
    weights = build("osnet_x0_5").state_dict()
    torch.save(weights, torch_home / "checkpoints" / "osnet_x0_25_imagenet.pth")
    with pytest.raises(RuntimeError, match="size mismatch"):
        build("osnet_x0_25", pretrained=True)


@pytest.fixture
def resnet_file(torch_home):
    """Saves random ImageNet weights, without batch counters as in the real file."""

    def save(change=lambda weights: None):
        weights = torchvision.models.resnet50(weights=None).state_dict()
        weights = {
            key: value + torch.rand_like(value) for key, value in weights.items() if "num_batches_tracked" not in key
        }
        change(weights)
        # The old models read another file, with the same contents.
        for name in ("resnet50-0676ba61.pth", "resnet50-19c8e357.pth"):
            torch.save(weights, torch_home / "hub" / "checkpoints" / name)
        return weights

    return save


@pytest.mark.parametrize("name", [name for name in ARCHITECTURES if name not in VARIANTS and name != "pcb_p4"])
def test_resnet_imagenet_weights(resnet_file, name):
    weights = resnet_file()
    options, _ = ARCHITECTURES[name]
    backbone = build(input_size=None, pretrained=True, **options)
    old = models.build_model(name, 10, pretrained=True).state_dict()

    loaded = [key for key, value in old.items() if key in weights and weights[key].shape == value.shape]
    assert len(loaded) > 200
    for key in loaded:
        assert torch.equal(backbone.state_dict()[key], weights[key]), key
        assert torch.equal(old[key], weights[key]), key


@pytest.mark.parametrize(
    "change",
    [
        lambda weights: weights.pop("layer3.0.conv1.weight"),
        lambda weights: weights.update({"layer9.weight": torch.ones(1)}),
        lambda weights: weights.update({"conv1.weight": torch.ones(64, 3, 3, 3)}),
    ],
)
def test_resnet_rejects_other_weights(resnet_file, change):
    resnet_file(change)
    with pytest.raises(RuntimeError, match=r"layer3\.0\.conv1|layer9|conv1\.weight"):
        build("resnet50", pretrained=True)
