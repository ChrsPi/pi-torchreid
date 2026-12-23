import pytest
import torch
from torch.nn import functional

from pi_torchreid import HEADS, BackboneOutput, FeatureInfo, ReIDModel, ReIDOutput, measure_features
from pi_torchreid.backbones import weight_decay_groups
from pi_torchreid.backbones.osnet import VARIANTS
from pi_torchreid.registry import BACKBONES

from .conftest import ToyBackbone

INFO = FeatureInfo(pooled_dim=32, patch_dim=12, grid=(8, 4), has_cls=False)
HEAD_OPTIONS = [
    ("linear", {}),
    ("bnneck", {}),
    ("pcb", {"parts": 4}),
    ("pcb", {"parts": 6}),
    ("pcb", {"parts": 3, "reduced_dim": 16}),
]
RESNETS = [{}, {"last_stride": 1}, {"last_stride": 1, "fc_dim": 512}, {"ibn": "a"}, {"ibn": "b"}]


def features(batch=6):
    return BackboneOutput(torch.randn(batch, 32), torch.randn(batch, 12, 8, 4))


@pytest.mark.parametrize(
    ("backbone", "options"), [(name, {}) for name in VARIANTS] + [("resnet50", options) for options in RESNETS]
)
def test_every_head_runs_on_every_backbone(backbone, options):
    backbone = BACKBONES.build(backbone, (96, 48), False, **options)
    info = measure_features(backbone)
    for name, head_options in HEAD_OPTIONS:
        model = ReIDModel(backbone, HEADS.build(name, info, 7, **head_options))
        parts = head_options.get("parts")
        width = info.pooled_dim if parts is None else parts * info.patch_dim
        streams = ["global"] if parts is None else [f"part_{i}" for i in range(parts)]
        for training in (True, False):
            output = model.train(training)(torch.randn(2, 3, 96, 48))
            assert isinstance(output, ReIDOutput)
            assert output.embedding.shape == (2, width)
            assert list(output.logits) == streams
            assert all(logits.shape == (2, 7) for logits in output.logits.values())
            assert {k: v.shape for k, v in output.metric_features.items()} == {"global": (2, width)}


@pytest.mark.parametrize(("name", "options"), HEAD_OPTIONS)
@pytest.mark.parametrize("training", [True, False])
def test_embed_is_the_embedding_of_forward(name, options, training):
    model = ReIDModel(ToyBackbone(None, False), HEADS.build(name, FeatureInfo(16, 8, (8, 4), False), 7, **options))
    model.train(training)
    images = torch.rand(4, 3, 32, 16)
    torch.manual_seed(1)
    expected = model(images)
    torch.manual_seed(1)  # dropout applies to both in training
    with_classifier = model.embed(images)
    assert torch.equal(with_classifier, expected.embedding)

    model.head.classifier = None
    if name == "pcb":
        model.head.conv5 = None
    torch.manual_seed(1)
    assert torch.equal(model.embed(images), expected.embedding), "embed must not need the classifiers"


def test_linear():
    head = HEADS.build("linear", INFO, 5)
    x = features()
    output = head(x)
    assert output.embedding is x.pooled
    assert output.metric_features["global"] is x.pooled
    assert torch.equal(output.logits["global"], head.classifier(x.pooled))


def test_bnneck():
    head = HEADS.build("bnneck", INFO, 5)
    x = features()
    output = head.train()(x)
    assert output.metric_features["global"] is x.pooled
    expected = (x.pooled - x.pooled.mean(0)) / (x.pooled.var(0, correction=0) + 1e-5).sqrt()
    torch.testing.assert_close(output.embedding, expected)
    torch.testing.assert_close(output.logits["global"], output.embedding @ head.classifier.weight.T)
    assert torch.equal(head.eval()(x).embedding, head.bn(x.pooled))


def test_bnneck_offset_stays_zero():
    head = HEADS.build("bnneck", INFO, 5)
    before = head.bn.weight.clone()
    optimizer = torch.optim.AdamW(weight_decay_groups(head, lr=0.1, weight_decay=0.1))
    for _ in range(2):
        functional.cross_entropy(head(features()).logits["global"], torch.arange(6) % 5).backward()
        optimizer.step()
    assert not torch.equal(head.bn.weight, before)
    assert torch.equal(head.bn.bias, torch.zeros(32))


def test_pcb_reads_strips_from_top_to_bottom():
    head = HEADS.build("pcb", INFO, 5, parts=4).eval()
    x = features()
    output = head(x)
    strips = x.patches.reshape(6, 12, 4, 2, 4).mean((3, 4))  # [B, C, parts]
    torch.testing.assert_close(output.embedding, functional.normalize(strips, dim=1).flatten(1))
    for part in range(4):
        reduced = head.conv5(strips[:, :, part, None, None]).flatten(1)
        torch.testing.assert_close(output.logits[f"part_{part}"], head.classifier[part](reduced))


def test_pcb_drops_half_of_the_features_in_training():
    """Also those for the triplet loss, as in torchreid."""
    output = HEADS.build("pcb", FeatureInfo(8, 2000, (8, 4), False), 5).train()(
        BackboneOutput(torch.zeros(4, 8), torch.rand(4, 2000, 8, 4) + 1)
    )
    dropped = (output.metric_features["global"] == 0).float().mean()
    assert 0.48 < dropped < 0.52


def test_pcb_needs_a_part():
    with pytest.raises(ValueError, match="at least one part"):
        HEADS.build("pcb", INFO, 5, parts=0)


def test_heads_reject_unknown_options():
    with pytest.raises(TypeError, match="'part'"):
        HEADS.build("pcb", INFO, 5, part=6)
