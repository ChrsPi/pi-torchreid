from dataclasses import replace

import pytest
import torch
from torch import nn

from pi_torchreid import (
    BackboneOutput,
    Config,
    FeatureInfo,
    Preprocess,
    ReIDModel,
    ReIDOutput,
    build_model,
    measure_features,
)
from pi_torchreid.backbones import Backbone, weight_decay_groups
from pi_torchreid.checkpoint import save_model
from pi_torchreid.config import ModelConfig
from pi_torchreid.heads.bnneck import BNNeckHead
from pi_torchreid.registry import BACKBONES

from .conftest import ToyBackbone, ToyHead


def toy_config(**values):
    return ModelConfig.model_validate({"init": "random", "backbone": {"name": "toy"}, "head": {"name": "toy"}} | values)


def test_build_and_forward(toy_components):
    config = toy_config(
        input_size=(48, 24), backbone={"name": "toy", "width": 4}, head={"name": "toy", "scale": 2.0}, init="pretrained"
    )
    model = build_model(config, num_classes=5)
    assert isinstance(model, ReIDModel)
    assert model.backbone.pretrained is True
    assert model.preprocess.size == (48, 24)
    assert model.head.info == FeatureInfo(pooled_dim=8, patch_dim=4, grid=(12, 6), has_cls=False)
    assert model.head.scale == 2.0
    for training in (True, False):
        output = model.train(training)(torch.rand(3, 3, 48, 24))
        assert isinstance(output, ReIDOutput)
        assert output.embedding.shape == (3, 8)
        assert output.logits["global"].shape == (3, 5)


def test_embed_without_support_from_the_head(toy_components):
    model = build_model(toy_config(), num_classes=5).eval()
    images = torch.rand(3, 3, 32, 16)
    assert torch.equal(model.embed(images), model(images).embedding)


def test_embed_ignores_what_does_not_belong_to_forward():
    class Doubled(BNNeckHead):
        """Changes the embedding, but only in forward."""

        def forward(self, features):
            output = super().forward(features)
            return replace(output, embedding=2 * output.embedding)

    class DoubledTwice(Doubled):
        def embed(self, features):
            return 2 * super().embed(features)

    class LayerNamedEmbed(ToyHead):
        def __init__(self, info, num_classes):
            super().__init__(info, num_classes)
            self.embed = nn.Linear(1, 1)

    info, images = FeatureInfo(16, 8, (8, 4), False), torch.rand(3, 3, 32, 16)
    for head in (Doubled, DoubledTwice, LayerNamedEmbed):
        model = ReIDModel(ToyBackbone(None, False), head(info, 5)).eval()
        assert torch.equal(model.embed(images), model(images).embedding), head.__name__


def test_native_size_and_random_init(toy_components):
    model = build_model(toy_config(), num_classes=5)
    assert model.preprocess.size == (32, 16)
    assert model.backbone.pretrained is False


@pytest.mark.parametrize("part", ["backbone", "head"])
def test_unknown_component_options_are_errors(toy_components, part):
    with pytest.raises(TypeError, match=f"Cannot build {part} 'toy': .*'widht'"):
        build_model(toy_config(**{part: {"name": "toy", "widht": 4}}), num_classes=5)


def test_starting_from_a_file(toy_components, tmp_path):
    path = tmp_path / "model.safetensors"
    config = Config(model=toy_config(init="pretrained"))
    saved = build_model(config.model, num_classes=5)
    saved.backbone.bn.running_mean.fill_(3)
    saved.backbone.preprocess = Preprocess((32, 16), mean=(0.5, 0.5, 0.5), interpolation="bicubic")
    save_model(path, saved, config, 5)

    model = build_model(toy_config(init=str(path), input_size=(48, 24)), num_classes=9)
    assert model.backbone.pretrained is False  # nothing else is downloaded
    for name, value in saved.backbone.state_dict().items():
        assert torch.equal(model.backbone.state_dict()[name], value), name
    assert model.preprocess == Preprocess((48, 24), mean=(0.5, 0.5, 0.5), interpolation="bicubic")
    assert model(torch.rand(2, 3, 48, 24)).logits["global"].shape == (2, 9)
    with pytest.raises(FileNotFoundError):
        build_model(toy_config(init="missing.safetensors"), num_classes=5)


def test_backbone_that_ignores_the_input_size_is_an_error(toy_components, monkeypatch):
    monkeypatch.setitem(BACKBONES._factories, "toy", lambda input_size, pretrained: ToyBackbone(None, pretrained))
    with pytest.raises(ValueError, match=r"asked for input size \(48, 24\)"):
        build_model(toy_config(input_size=(48, 24)), num_classes=5)


def test_weights_that_cannot_be_downloaded_name_the_backbone(toy_components, monkeypatch):
    def offline(input_size, pretrained, **options):
        if pretrained:
            raise ConnectionError("no route to host")
        raise PermissionError("no such luck")

    monkeypatch.setitem(BACKBONES._factories, "toy", offline)
    with pytest.raises(OSError, match=r"pretrained weights of backbone .*'toy'.*no route to host\n.*model.init"):
        build_model(toy_config(init="pretrained"), num_classes=5)
    with pytest.raises(PermissionError, match="^no such luck"):
        build_model(toy_config(init="random"), num_classes=5)


@pytest.mark.parametrize("name", ["osnet_x0_25", "osnet_ain_x0_25"])
def test_images_that_are_too_small(name):
    config = ModelConfig(init="random", input_size=(3, 3), backbone={"name": name})
    with pytest.raises(ValueError, match=f"'{name}' does not work with images of only 3x3"):
        build_model(config, num_classes=5)


def test_backbone_must_extend_the_base_class(toy_components, monkeypatch):
    monkeypatch.setitem(BACKBONES._factories, "toy", lambda input_size, pretrained: nn.Identity())
    with pytest.raises(TypeError, match="must extend"):
        build_model(toy_config(), num_classes=5)


def test_measuring_changes_nothing():
    backbone = ToyBackbone(None, False)
    backbone.train()
    backbone.bn.eval()  # a partly frozen backbone must stay so
    modes = [module.training for module in backbone.modules()]
    state = {name: value.clone() for name, value in backbone.state_dict().items()}
    random_state = torch.get_rng_state()

    assert measure_features(backbone) == FeatureInfo(16, 8, (8, 4), False)

    assert [module.training for module in backbone.modules()] == modes
    assert all(torch.equal(value, state[name]) for name, value in backbone.state_dict().items())
    assert torch.equal(torch.get_rng_state(), random_state)
    assert all(parameter.grad is None for parameter in backbone.parameters())


def test_measuring_ignores_random_layers_and_restores_after_an_error():
    class Noisy(ToyBackbone):
        fail = False

        def train(self, mode=True):
            raise AssertionError("measuring must not call train() or eval(), which may be overridden")

        def forward(self, images):
            assert not self.training
            torch.rand(1)
            if self.fail:
                raise RuntimeError("broken forward")
            return super().forward(images)

    backbone = Noisy(None, False)
    random_state = torch.get_rng_state()
    measure_features(backbone)
    backbone.fail = True
    with pytest.raises(RuntimeError, match="broken forward"):
        measure_features(backbone)
    assert torch.equal(torch.get_rng_state(), random_state)
    assert all(module.training for module in backbone.modules())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_measuring_on_the_gpu():
    backbone = ToyBackbone(None, False).cuda().half()
    random_state = torch.cuda.get_rng_state()
    assert measure_features(backbone).grid == (8, 4)
    assert torch.equal(torch.cuda.get_rng_state(), random_state)


def test_measuring_finds_a_class_token():
    assert measure_features(ToyBackbone(None, False, cls_token=True)).has_cls


@pytest.mark.parametrize(
    ("output", "message"),
    [
        (torch.zeros(1, 8), "must return a BackboneOutput"),
        (BackboneOutput(torch.zeros(1, 8, 1, 1), torch.zeros(1, 8, 2, 2)), "pooled as"),
        (BackboneOutput(torch.zeros(1, 8), torch.zeros(1, 4, 8)), "patches as"),
        (BackboneOutput(torch.zeros(1, 8), torch.zeros(1, 8, 2, 2), torch.zeros(1, 1, 8)), "cls as"),
        (BackboneOutput(torch.zeros(1, 8), torch.zeros(1, 8, 2, 2), torch.zeros(1, 4)), "equal widths"),
    ],
)
def test_wrong_backbone_output_is_explained(output, message):
    backbone = ToyBackbone(None, False)
    backbone.forward = lambda images: output
    with pytest.raises((TypeError, ValueError), match=message):
        measure_features(backbone)


def names_by_decay(module, groups):
    names = {id(parameter): name for name, parameter in module.named_parameters()}
    return {group["weight_decay"]: {names[id(p)] for p in group["params"]} for group in groups}


def test_default_param_groups():
    backbone = ToyBackbone(None, False, cls_token=True)
    backbone.conv.requires_grad_(False)  # may be unfrozen later
    groups = backbone.param_groups(lr=0.1, weight_decay=0.05)
    assert names_by_decay(backbone, groups) == {
        0.05: {"conv.weight", "fc.weight"},
        0.0: {"conv.bias", "bn.weight", "bn.bias", "fc.bias", "cls_token"},
    }
    assert all(group["lr"] == 0.1 for group in groups)
    torch.optim.AdamW(groups)


def test_weight_decay_spares_tokens_and_wide_norms_and_counts_shared_weights_once():
    class Tokens(nn.Module):
        def __init__(self):
            super().__init__()
            self.pos_embed = nn.Parameter(torch.zeros(1, 4, 8))
            self.reg_token = nn.Parameter(torch.zeros(1, 4, 8))
            self.position_embedding = nn.Embedding(4, 8)
            self.queries = nn.Parameter(torch.zeros(1, 4, 8))
            self.norm = nn.LayerNorm((4, 8))
            self.first = nn.Linear(8, 8, bias=False)
            self.second = nn.Linear(8, 8, bias=False)
            self.second.weight = self.first.weight

    module = Tokens()
    assert names_by_decay(module, weight_decay_groups(module, 0.1, 0.05)) == {
        0.05: {"queries", "first.weight"},
        0.0: {"pos_embed", "reg_token", "position_embedding.weight", "norm.weight", "norm.bias"},
    }


def test_layer_decay_needs_support_from_the_backbone():
    with pytest.raises(ValueError, match="ToyBackbone does not support layer_decay"):
        ToyBackbone(None, False).param_groups(lr=0.1, weight_decay=0.05, layer_decay=0.75)


def test_base_class_forward_is_abstract():
    with pytest.raises(NotImplementedError):
        Backbone()(torch.zeros(1))


def test_model_state_dict_separates_backbone_and_head():
    model = ReIDModel(ToyBackbone(None, False), ToyHead(FeatureInfo(16, 8, (8, 4), False), 5))
    assert {name.split(".")[0] for name in model.state_dict()} == {"backbone", "head"}
