"""Which weight gets which rate and weight decay, and what a step then does to it."""

import copy
import math

import pytest
import torch

from pi_torchreid import ReIDModel, build_model
from pi_torchreid.config import ModelConfig, OptimConfig
from pi_torchreid.optim import build_optimizer as build_old_optimizer
from pi_torchreid.optimizer import build_optimizer

from .conftest import ToyBackbone

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"))]
TOY = {"name": "toy"}
VIT = {"name": "timm", "model": "vit_small_patch16_224.augreg_in21k", "depth": 2, "embed_dim": 64, "num_heads": 2}
CLASSIC = {
    "Adam": {"betas": [0.9, 0.99]},
    "AdamW": {},
    "SGD": {"momentum": 0.9, "nesterov": True},
    "RMSprop": {"momentum": 0.9},
    "RAdam": {},
}


@pytest.fixture
def make_model(toy_components):
    def make(backbone=TOY, head="bnneck", device="cpu"):
        torch.manual_seed(0)
        size = (64, 32) if backbone is VIT else None
        config = ModelConfig(init="random", input_size=size, backbone=backbone, head={"name": head})
        return build_model(config, num_classes=5).to(device)

    return make


def set_gradients(model, value=None):
    generator = torch.Generator().manual_seed(0)
    for parameter in model.parameters():
        if parameter.requires_grad:
            gradient = torch.randn(parameter.shape, generator=generator) if value is None else torch.tensor(value)
            parameter.grad = gradient.expand(parameter.shape).clone().to(parameter)


def weights(model):
    return {name: parameter.detach().clone() for name, parameter in model.named_parameters()}


def settings(model, optimizer):
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    listed = [names[id(p)] for group in optimizer.param_groups for p in group["params"]]
    assert sorted(listed) == sorted(names.values())  # each exactly once
    return {names[id(p)]: group for group in optimizer.param_groups for p in group["params"]}


# --- rates and weight decay ----------------------------------------------------------


@pytest.mark.parametrize("backbone_lr", [None, 0.02])
def test_each_weight_gets_its_rate_and_weight_decay(backbone_lr, make_model):
    model = make_model()
    config = OptimConfig(lr=0.1, backbone_lr=backbone_lr, weight_decay=0.3)
    for name, group in settings(model, build_optimizer(model, config)).items():
        part = name.split(".")[0]
        assert group["part"] == part
        assert group["lr"] == group["initial_lr"] == (backbone_lr if part == "backbone" and backbone_lr else 0.1), name
        spared = name.endswith("bias") or ".bn." in name
        assert group["weight_decay"] == (0 if spared else 0.3), name


def test_a_vit_gets_a_tenth_of_the_rate_unless_told_otherwise(make_model):
    model = make_model(VIT)

    def rates(**options):
        groups = build_optimizer(model, OptimConfig(lr=0.1, **options)).param_groups
        return {group["part"]: group["lr"] for group in groups}

    assert rates() == {"backbone": pytest.approx(0.01), "head": 0.1}
    assert rates(backbone_lr=0.1) == {"backbone": 0.1, "head": 0.1}


def test_layer_decay_reaches_the_weights_of_a_vit(make_model):
    """timm by itself only adds an ``lr_scale``, which PyTorch ignores."""
    model = make_model(VIT)
    before = weights(model)
    optimizer = build_optimizer(
        model, OptimConfig(name="SGD", lr=1.0, backbone_lr=0.1, layer_decay=0.5, weight_decay=0)
    )
    set_gradients(model, 1.0)
    optimizer.step()
    steps = {name: (before[name] - value).mean().item() for name, value in weights(model).items()}

    expected = {
        "head.classifier.weight": 1.0,
        "head.bn.weight": 1.0,
        "backbone.net.norm.weight": 0.1,
        "backbone.net.blocks.1.attn.qkv.weight": 0.1,
        "backbone.net.blocks.0.attn.qkv.weight": 0.05,
        "backbone.net.patch_embed.proj.weight": 0.025,
        "backbone.net.pos_embed": 0.025,
    }
    assert {name: steps[name] for name in expected} == pytest.approx(expected, rel=1e-3)


def test_layer_decay_needs_a_backbone_with_layers(make_model):
    with pytest.raises(ValueError, match="ToyBackbone does not support layer_decay"):
        build_optimizer(make_model(), OptimConfig(layer_decay=0.75))


@pytest.mark.parametrize("name", CLASSIC)
def test_a_backbone_rate_of_zero_keeps_its_weights(name, make_model):
    model = make_model()
    before = weights(model)
    optimizer = build_optimizer(model, OptimConfig(name=name, lr=0.1, backbone_lr=0, weight_decay=0.5, **CLASSIC[name]))
    for _ in range(8):  # RAdam adapts only after five steps
        set_gradients(model)
        optimizer.step()
    for key, value in weights(model).items():
        fixed = key.startswith("backbone.") or key == "head.bn.bias"
        assert torch.equal(value, before[key]) == fixed, key


@pytest.mark.parametrize("name", CLASSIC)
def test_a_frozen_weight_never_changes_and_can_be_unfrozen(name, make_model):
    model = make_model()
    model.backbone.requires_grad_(False)
    before = weights(model)
    optimizer = build_optimizer(model, OptimConfig(name=name, lr=0.1, weight_decay=0.5, **CLASSIC[name]))
    frozen = {key for key, parameter in model.named_parameters() if not parameter.requires_grad}
    assert "head.bn.bias" in frozen

    def step():
        optimizer.zero_grad()
        set_gradients(model)
        optimizer.step()
        return {key for key, value in weights(model).items() if not torch.equal(value, before[key])}

    assert step() == set(before) - frozen
    model.backbone.requires_grad_(True)
    assert step() == set(before) - {"head.bn.bias"}


class IncompleteBackbone(ToyBackbone):
    def param_groups(self, lr, weight_decay, layer_decay=None):
        return [{"params": self.conv.parameters(), "lr": lr}]


class ScaledBackbone(ToyBackbone):
    def param_groups(self, lr, weight_decay, layer_decay=None):
        return [{"params": self.parameters(), "lr_scale": 0.5}]


def test_a_backbone_that_forgets_a_weight_or_its_rate_is_an_error():
    head = torch.nn.Linear(2, 2)
    with pytest.raises(ValueError, match=r"backbone\.bn\.weight.*IncompleteBackbone\.param_groups"):
        build_optimizer(ReIDModel(IncompleteBackbone(None, False), head), OptimConfig())
    with pytest.raises(ValueError, match="ScaledBackbone.*no 'lr'.*lr_scale"):
        build_optimizer(ReIDModel(ScaledBackbone(None, False), head), OptimConfig())


# --- choosing an optimiser -----------------------------------------------------------


@pytest.mark.parametrize("name", ["Adadelta", "Adafactor", "Adagrad", "Adamax", "ASGD", "NAdam", *CLASSIC])
def test_any_torch_optimiser_is_chosen_by_name(name, make_model):
    model = make_model()
    before = weights(model)
    optimizer = build_optimizer(model, OptimConfig(name=name, lr=0.01))
    assert type(optimizer) is getattr(torch.optim, name)
    set_gradients(model)
    optimizer.step()
    assert not torch.equal(before["head.classifier.weight"], model.head.classifier.weight)


@pytest.mark.parametrize("name", ["adamw", "Lion", "Optimizer", "lr_scheduler", "LBFGS"])
def test_unusable_names_list_the_optimisers_there_are(name, make_model):
    with pytest.raises(ValueError, match=rf"torch\.optim\.{name} .*Available: .*Adam, AdamW.*SGD") as error:
        build_optimizer(make_model(), OptimConfig(name=name))
    assert "LBFGS" not in str(error.value).partition("Available")[2]
    assert ("closure" in str(error.value)) == (name == "LBFGS")


def test_options_reach_the_constructor(make_model):
    model = make_model()
    optimizer = build_optimizer(model, OptimConfig(name="Adam", amsgrad=True, betas=[0.8, 0.9], eps=1e-6))
    group = optimizer.param_groups[-1]
    assert (group["amsgrad"], list(group["betas"]), group["eps"]) == (True, [0.8, 0.9], 1e-6)
    with pytest.raises(TypeError, match="Cannot build optimiser 'SGD'.*'amsgrad'.*momentum"):
        build_optimizer(model, OptimConfig(name="SGD", amsgrad=True))


def test_weight_decay_is_an_error_for_an_optimiser_without_it(make_model):
    with pytest.raises(TypeError, match="Rprop.*weight_decay"):
        build_optimizer(make_model(), OptimConfig(name="Rprop", weight_decay=0.1))
    build_optimizer(make_model(), OptimConfig(name="Rprop", weight_decay=0))


def test_no_weight_decay_means_none(make_model):
    """AdamW has a default of its own."""
    optimizer = build_optimizer(make_model(), OptimConfig(name="AdamW", weight_decay=0))
    assert {group["weight_decay"] for group in optimizer.param_groups} == {0}


def test_radam_decouples_weight_decay_unless_told_otherwise(make_model):
    for options, expected in [({}, True), ({"decoupled_weight_decay": False}, False)]:
        optimizer = build_optimizer(make_model(), OptimConfig(name="RAdam", **options))
        assert {group["decoupled_weight_decay"] for group in optimizer.param_groups} == {expected}


# --- the fused implementation, and gradient scaling ----------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", ["Adam", "AdamW"])
def test_fused_steps_equal_plain_ones(name, device, make_model):
    results = []
    for options in ({}, {"foreach": False}):
        model = make_model(VIT, device=device)
        optimizer = build_optimizer(
            model, OptimConfig(name=name, lr=0.01, layer_decay=0.5, weight_decay=0.1, amsgrad=name == "Adam", **options)
        )
        assert bool(optimizer.param_groups[0]["fused"]) == (not options)
        for _ in range(5):
            set_gradients(model)
            optimizer.step()
        results.append(weights(model))
    torch.testing.assert_close(*results, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", CLASSIC)
def test_gradient_scaling(name, device, make_model):
    """A scaled step equals a plain one, and an overflow changes nothing but the scale."""
    models = [make_model(device=device) for _ in range(2)]
    plain, scaled = (
        build_optimizer(model, OptimConfig(name=name, lr=0.01, weight_decay=0.1, **CLASSIC[name])) for model in models
    )
    scaler = torch.amp.GradScaler(device, init_scale=1024.0)
    scaler.scale(torch.ones((), device=device))  # the trainer scales the loss; here gradients are made up
    for _ in range(3):
        for model in models:
            set_gradients(model)
        for parameter in models[1].parameters():
            if parameter.grad is not None:
                parameter.grad *= 1024
        plain.step()
        scaler.step(scaled)
        scaler.update()
    torch.testing.assert_close(weights(models[0]), weights(models[1]), rtol=1e-4, atol=1e-6)

    before, state = weights(models[1]), copy.deepcopy(scaled.state_dict())
    set_gradients(models[1])
    models[1].head.classifier.weight.grad[0, 0] = math.inf
    scaler.step(scaled)
    scaler.update()
    assert scaler.get_scale() == 512
    torch.testing.assert_close(weights(models[1]), before, rtol=0, atol=0)
    torch.testing.assert_close(scaled.state_dict()["state"], state["state"], rtol=0, atol=0)


@pytest.mark.parametrize("name", CLASSIC)
def test_a_restored_optimiser_continues_exactly(name, make_model, tmp_path):
    config = OptimConfig(name=name, lr=0.01, backbone_lr=0.001, weight_decay=0.1, **CLASSIC[name])

    def steps(model, optimizer, count):
        for _ in range(count):
            set_gradients(model)
            optimizer.step()

    model = make_model()
    optimizer = build_optimizer(model, config)
    steps(model, optimizer, 3)
    torch.save([model.state_dict(), optimizer.state_dict()], tmp_path / "state.pt")
    steps(model, optimizer, 4)

    model_state, optimizer_state = torch.load(tmp_path / "state.pt", weights_only=True)
    again = make_model()
    again.load_state_dict(model_state)
    restored = build_optimizer(again, config)
    restored.load_state_dict(optimizer_state)
    steps(again, restored, 4)
    torch.testing.assert_close(weights(again), weights(model), rtol=0, atol=0)


# --- compared with the old optimisers: delete in step 7, together with them ----------

OLD = {
    "adam": ("Adam", {}),
    "amsgrad": ("Adam", {"amsgrad": True}),
    "sgd": ("SGD", {"momentum": 0.9}),
    "rmsprop": ("RMSprop", {"momentum": 0.9}),
    "radam": ("RAdam", {}),
}


@pytest.mark.filterwarnings("ignore:This overload of")
@pytest.mark.parametrize("weight_decay", [0.0, 0.1])
@pytest.mark.parametrize("old_name", OLD)
def test_steps_equal_the_old_ones(old_name, weight_decay, make_model):
    """The one difference: biases and normalisation weights had weight decay too."""
    name, options = OLD[old_name]
    if name != "SGD" and name != "RMSprop":
        options = options | {"betas": [0.9, 0.99]}
    old_model, new_model = make_model(), make_model()
    old = build_old_optimizer(old_model, old_name, lr=0.01, weight_decay=weight_decay)
    new = build_optimizer(new_model, OptimConfig(name=name, lr=0.01, weight_decay=weight_decay, **options))
    for _ in range(12):
        for model, optimizer in ((old_model, old), (new_model, new)):
            set_gradients(model)
            optimizer.step()
    old_weights = weights(old_model)
    for key, value in weights(new_model).items():
        if weight_decay and (key.endswith("bias") or ".bn." in key) and key != "head.bn.bias":
            assert not torch.allclose(value, old_weights[key], rtol=1e-4, atol=1e-6), key
        else:
            torch.testing.assert_close(value, old_weights[key], rtol=1e-4, atol=1e-5, msg=key)
