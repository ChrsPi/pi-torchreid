"""The timm adapter, on real architectures cut down to a few small layers and random weights."""

import copy
import logging
import math

import pytest
import timm
import torch
from torch.nn import functional

from pi_torchreid import FeatureInfo, build_model, measure_features
from pi_torchreid.backbones.timm import TimmBackbone
from pi_torchreid.config import ModelConfig

SMALL_VIT = {"depth": 2, "embed_dim": 64, "num_heads": 2}
SMALL_CONVNEXT = {"depths": (1, 1, 2, 1), "dims": (8, 16, 24, 32)}
SMALL_RESNET = {"layers": (1, 1, 1, 1), "channels": (8, 16, 24, 32)}

DINOV3 = "vit_small_patch16_dinov3.lvd1689m"
DINOV3_CONVNEXT = "convnext_tiny.dinov3_lvd1689m"
SIGLIP2 = "vit_base_patch16_siglip_224.v2_webli"
PE_CORE = "vit_pe_core_small_patch16_384.fb"
PLAIN_VIT = "vit_small_patch16_224.augreg_in21k"
CNN = "resnet18.a1_in1k"

OPTIONS = {
    DINOV3: SMALL_VIT,
    DINOV3_CONVNEXT: SMALL_CONVNEXT,
    SIGLIP2: SMALL_VIT,
    PE_CORE: SMALL_VIT,
    PLAIN_VIT: SMALL_VIT,
    CNN: SMALL_RESNET,
}
VITS = [DINOV3, SIGLIP2, PE_CORE, PLAIN_VIT]
all_models = pytest.mark.parametrize("name", OPTIONS)
all_vits = pytest.mark.parametrize("name", VITS)


def small(name, input_size=(64, 32), **options):
    torch.manual_seed(0)
    return TimmBackbone(input_size, False, model=name, **(OPTIONS.get(name, {}) | options))


@all_models
@pytest.mark.parametrize("size", [(256, 128), (224, 224)])
def test_matches_timm(name, size, toy_components):
    config = ModelConfig(
        init="random",
        input_size=size,
        backbone={"name": "timm", "model": name, **OPTIONS[name]},
        head={"name": "toy"},
    )
    model = build_model(config, num_classes=5).eval()
    vit = name in VITS
    has_cls = name in (DINOV3, PE_CORE, PLAIN_VIT)  # SigLIP2 has none, and pools with attention
    stride, width = (16, 64) if vit else (32, 32)
    grid = (size[0] // stride, size[1] // stride)
    assert model.head.info == FeatureInfo(pooled_dim=width, patch_dim=width, grid=grid, has_cls=has_cls)

    images = torch.randn(2, 3, *size)
    img_size = {"img_size": size} if vit else {}
    reference = timm.create_model(name, num_classes=0, **img_size, **OPTIONS[name]).eval()
    reference.load_state_dict(model.backbone.net.state_dict())
    with torch.no_grad():
        output = model.backbone(images)
        assert torch.equal(output.pooled, reference(images))
        if vit:
            # timm's own way of getting a map, which takes a second forward pass.
            options = {"indices": 1, "norm": True, "intermediates_only": True, "return_prefix_tokens": has_cls}
            [patches] = reference.forward_intermediates(images, **options)
            patches, prefix = patches if has_cls else (patches, None)
        else:
            patches = reference.forward_features(images)
        assert torch.equal(output.patches, patches)
        if has_cls:
            assert torch.equal(output.cls, prefix[:, 0])
        else:
            assert output.cls is None
        assert model(images).embedding.shape == (2, width)


@all_vits
def test_patches_are_in_image_order(name):
    """Without attention, each token depends on its own patch only."""
    backbone = small(name, (96, 64)).eval()
    backbone.net.blocks = torch.nn.Sequential()
    images = torch.randn(1, 3, 96, 64)
    row, column = 4, 1  # of 6 rows and 4 columns
    changed = images.clone()
    changed[:, :, row * 16 : (row + 1) * 16, column * 16 : (column + 1) * 16] += 1
    with torch.no_grad():
        difference = (backbone(changed).patches - backbone(images).patches).abs().sum(1)[0]
    assert difference.shape == (6, 4)
    assert difference.nonzero().tolist() == [[row, column]]


def test_registers_are_not_a_class_token():
    backbone = small(PLAIN_VIT, class_token=False, reg_tokens=3, global_pool="avg")
    assert backbone.net.num_prefix_tokens == 3
    assert measure_features(backbone) == FeatureInfo(64, 64, (4, 2), has_cls=False)


@all_models
def test_one_pass_gives_everything(name):
    backbone = small(name)
    calls = []
    for layer in backbone.net.modules():
        layer.register_forward_hook(lambda layer, *_: calls.append(layer))
    backbone(torch.randn(2, 3, 64, 32))
    assert calls.count(backbone.net) == 0  # its parts are called directly
    assert len(calls) == len(set(calls))


@all_vits
def test_uses_fast_attention(name, monkeypatch):
    backbone = small(name)
    fast, calls = functional.scaled_dot_product_attention, []

    def record(query, key, value, attn_mask=None, **options):
        calls.append(attn_mask)
        return fast(query, key, value, attn_mask=attn_mask, **options)

    monkeypatch.setattr(functional, "scaled_dot_product_attention", record)
    backbone(torch.randn(2, 3, 64, 32))
    # One per block, plus attention pooling. A mask would rule out the fastest kernels.
    assert calls == [None] * (2 + (name in (SIGLIP2, PE_CORE)))


def test_dinov3_builds_its_position_table_once(monkeypatch):
    """timm's default is to rebuild it on the CPU for every batch."""
    backbone = small(DINOV3)
    monkeypatch.setattr(backbone.net.rope, "_create_embed", lambda *_, **__: pytest.fail("built again"))
    backbone(torch.randn(2, 3, 64, 32))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@all_vits
def test_flash_attention_accepts_every_layer_under_mixed_precision(name):
    backbone = small(name).cuda()
    images = torch.randn(2, 3, 64, 32, device="cuda")
    only_flash = torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION)
    with only_flash, torch.autocast("cuda", torch.bfloat16):  # an unusable kernel raises
        backbone(images).pooled.sum().backward()


@pytest.mark.parametrize(
    ("name", "size", "value", "licence"),
    [
        (DINOV3, (256, 256), 0.485, "dinov3-license"),
        (DINOV3_CONVNEXT, (224, 224), 0.485, "dinov3-license"),
        (SIGLIP2, (224, 224), 0.5, "apache-2.0"),
        (PE_CORE, (384, 384), 0.5, "apache-2.0"),
        (PLAIN_VIT, (224, 224), 0.5, "apache-2.0"),
        (CNN, (224, 224), 0.485, "apache-2.0"),
    ],
)
def test_native_size_preprocessing_and_origin(name, size, value, licence):
    backbone = small(name, None)
    assert backbone.preprocess.size == size
    assert backbone.preprocess.mean[0] == value
    assert backbone.preprocess.std[0] == (0.229 if value == 0.485 else 0.5)
    assert backbone.preprocess.interpolation == "bicubic"
    assert backbone.source == f"timm/{name}"
    assert backbone.licence == licence


def test_interpolation_comes_from_timm():
    assert small("test_resnet.r160_in1k").preprocess.interpolation == "bilinear"


def test_dinov3_prints_a_licence_notice(caplog):
    with caplog.at_level(logging.WARNING, logger="pi_torchreid"):
        small(PE_CORE)
        assert not caplog.records
        small(DINOV3)
        small(DINOV3_CONVNEXT)
    assert len(caplog.records) == 2
    assert all("DINOv3 License" in message and "include a copy" in message for message in caplog.messages)


@pytest.mark.parametrize(
    ("name", "options"),
    [
        ("swin_tiny_patch4_window7_224", {"embed_dim": 24, "depths": (1, 1, 1, 1)}),
        ("hiera_tiny_224", {"embed_dim": 24, "stages": (1, 1, 1, 1)}),
        ("naflexvit_base_patch16_gap", SMALL_VIT),
        ("mambaout_femto", {"dims": (16, 16, 24, 32), "depths": (1, 1, 1, 1)}),
    ],
)
@pytest.mark.parametrize("size", [None, (256, 128)])
def test_unsupported_layouts_are_rejected(name, options, size):
    with pytest.raises(ValueError, match=f"'{name}' is not supported"):
        TimmBackbone(size, False, model=name, **options)


@pytest.mark.parametrize(
    ("name", "size", "message"),
    [
        (DINOV3, (250, 128), "multiple of 16"),
        (DINOV3, (256, 130), "multiple of 16"),
        (SIGLIP2, (250, 128), "multiple of 16"),
        (PE_CORE, (250, 128), "multiple of 16"),
        ("vit_small_patch14_dinov2.lvd142m", (256, 128), "multiple of 14"),
        # Each stage of ConvNeXt halves the map without padding, so 4 is not enough.
        (DINOV3_CONVNEXT, (252, 128), "multiple of 32"),
    ],
)
def test_sizes_that_would_be_cropped_are_rejected(name, size, message):
    options = {} if name in OPTIONS else SMALL_VIT
    with pytest.raises(ValueError, match=message):
        small(name, size, **options)


def test_cnns_that_pad_take_any_size():
    assert measure_features(small(CNN, (250, 120))).grid == (8, 4)


@pytest.mark.parametrize("option", ["img_size", "num_classes", "in_chans", "features_only", "patch_drop_rate"])
def test_options_the_adapter_controls_are_rejected(option):
    with pytest.raises(ValueError, match=f"does not accept '{option}'"):
        small(PLAIN_VIT, **{option: 1})


def test_wrong_names_and_options_are_errors():
    with pytest.raises(ValueError, match="Unknown model.*Did you mean .*vit_small_patch16_224"):
        TimmBackbone(None, False, model="vit_smal_patch16_224")
    with pytest.raises(ValueError, match="no weights 'webli'. Available: .*dino"):
        TimmBackbone(None, False, model="vit_small_patch16_224.webli")
    with pytest.raises(TypeError, match="drop_path_rat"):
        small(PLAIN_VIT, drop_path_rat=0.1)
    with pytest.raises(ValueError, match="included in timm"):
        TimmBackbone(None, False, model="hf-hub:timm/resnet18.a1_in1k")


def test_missing_pretrained_weights_are_an_error():
    with pytest.raises(RuntimeError, match="No pretrained weights exist"):
        TimmBackbone(None, True, model="nf_resnet26")


def test_options_reach_timm():
    backbone = small(PLAIN_VIT, drop_path_rate=0.1, global_pool="avg")
    assert backbone.net.blocks[-1].drop_path1.drop_prob == pytest.approx(0.1)
    assert backbone.net.global_pool == "avg"


def test_building_leaves_batch_norm_and_training_mode_alone():
    backbone = small(CNN)
    assert all(module.training for module in backbone.modules())
    assert int(backbone.net.bn1.num_batches_tracked) == 0


def rates_by_name(backbone, groups):
    names = {id(parameter): name for name, parameter in backbone.net.named_parameters()}
    listed = [names[id(p)] for group in groups for p in group["params"]]
    assert sorted(listed) == sorted(names.values())  # each exactly once
    assert all(set(group) == {"params", "lr", "weight_decay"} for group in groups)
    return {names[id(p)]: (group["lr"], group["weight_decay"]) for group in groups for p in group["params"]}


@all_models
@pytest.mark.parametrize("layer_decay", [None, 0.5])
def test_param_groups(name, layer_decay):
    backbone = small(name)
    next(backbone.parameters()).requires_grad_(False)  # may be unfrozen later
    groups = backbone.param_groups(lr=0.1, weight_decay=0.05, layer_decay=layer_decay)
    parameters = dict(backbone.net.named_parameters())
    for key, (lr, weight_decay) in rates_by_name(backbone, groups).items():
        spared = parameters[key].ndim == 1 or key.split(".")[-1] in ("bias", "pos_embed", "cls_token", "reg_token")
        assert weight_decay == (0.0 if spared else 0.05), key
        assert lr == 0.1 or layer_decay is not None and 0 < lr < 0.1, key


def test_layer_decay_of_a_vit():
    backbone = small(SIGLIP2)
    rates = rates_by_name(backbone, backbone.param_groups(lr=0.1, weight_decay=0.05, layer_decay=0.5))
    expected = {
        "attn_pool.latent": 0.1,
        "blocks.1.mlp.fc1.weight": 0.05,
        "norm.weight": 0.05,  # belongs to the last block
        "blocks.0.mlp.fc1.weight": 0.025,
        "pos_embed": 0.0125,
        "patch_embed.proj.weight": 0.0125,
    }
    assert {key: rates[key][0] for key in expected} == pytest.approx(expected)


def test_layer_decay_of_a_convnext():
    backbone = small(DINOV3_CONVNEXT)
    rates = rates_by_name(backbone, backbone.param_groups(lr=0.1, weight_decay=0.05, layer_decay=0.5))
    order = ["stem.0", "stages.0.blocks.0.conv_dw", "stages.1.blocks.0.conv_dw", "stages.2.blocks.0.conv_dw"]
    order += ["stages.2.blocks.1.conv_dw", "stages.3.blocks.0.conv_dw", "head.norm"]
    values = [rates[f"{key}.weight"][0] for key in order]
    assert values == pytest.approx([0.1 * 0.5**i for i in range(6, -1, -1)])


def test_layer_decay_changes_what_the_optimiser_does():
    backbone = small(PLAIN_VIT)
    before = copy.deepcopy(backbone.state_dict())
    optimiser = torch.optim.SGD(backbone.param_groups(lr=1.0, weight_decay=0.0, layer_decay=0.5))
    for parameter in backbone.parameters():
        parameter.grad = torch.ones_like(parameter)
    optimiser.step()
    steps = {key: (before[key] - value).mean().item() for key, value in backbone.state_dict().items()}
    assert math.isclose(steps["net.blocks.1.attn.qkv.weight"], 1.0, rel_tol=1e-4)
    assert math.isclose(steps["net.blocks.0.attn.qkv.weight"], 0.5, rel_tol=1e-4)
    assert math.isclose(steps["net.patch_embed.proj.weight"], 0.25, rel_tol=1e-4)


def test_position_parameters_only_timm_knows_get_no_weight_decay():
    backbone = small("beit_base_patch16_224", **SMALL_VIT)
    rates = rates_by_name(backbone, backbone.param_groups(lr=0.1, weight_decay=0.05))
    assert rates["blocks.0.attn.relative_position_bias_table"] == (0.1, 0.0)


def test_layer_decay_needs_timm_to_know_the_layers():
    backbone = small("caformer_s18")
    with pytest.raises(ValueError, match="does not define the layers of MetaFormer"):
        backbone.param_groups(lr=0.1, weight_decay=0.05, layer_decay=0.75)
