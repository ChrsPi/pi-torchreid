"""The built-in losses, and how a loss is spread over several streams."""

import math

import pytest
import torch

from pi_torchreid import LOSSES, Batch, ReIDOutput
from pi_torchreid.losses import CrossEntropyLoss, TripletLoss, over_streams

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"))]
PARTS = {name: torch.tensor(value) for name, value in {"global": 8.0, "part_0": 1.0, "part_1": 3.0}.items()}


def output_of(logits=None, features=None):
    as_streams = lambda value: value if isinstance(value, dict) else {"global": value}  # noqa: E731
    return ReIDOutput(torch.empty(0), as_streams(logits), as_streams(features))


def batch_of(pids, device="cpu"):
    pids = torch.as_tensor(pids, device=device)
    return Batch(torch.empty(0), pids, pids, pids, [])


def triplet(features, pids, **options):
    features = torch.as_tensor(features)
    return LOSSES.build("triplet", **options)(output_of(features=features), batch_of(pids, features.device))


# --- streams -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("weights", "expected"),
    [
        (None, 4.0),
        ({"*": 1.0}, 4.0),
        ({"global": 1.0, "part_*": 0.5}, 8 + 0.5 * 2),
        ({"part_?": 1.0, "part_1": 2.0}, 2 + 2 * 3),  # part_1 counts in both
        ({"part_[1-9]": 1.0}, 3.0),
        ({"global": 0.0, "part_0": 1.0}, 1.0),
    ],
)
def test_streams_are_averaged_by_pattern_and_then_weighted(weights, expected):
    assert over_streams(lambda x: x, PARTS, weights).item() == pytest.approx(expected)


def test_each_stream_is_calculated_once():
    calls = []
    over_streams(lambda x: calls.append(x.item()) or x, PARTS, {"*": 1.0, "part_*": 1.0, "global": 2.0})
    assert sorted(calls) == [1.0, 3.0, 8.0]


@pytest.mark.parametrize("pattern", ["parts_*", "part", "PART_0"])
def test_a_pattern_without_streams_names_those_there_are(pattern):
    with pytest.raises(ValueError, match=rf"{pattern}.*global, part_0, part_1".replace("*.", "[*].", 1)):
        over_streams(lambda x: x, PARTS, {"global": 1.0, pattern: 1.0})


@pytest.mark.parametrize("weights", [{}, ["global"], "global"])
def test_weights_must_be_a_mapping(weights):
    with pytest.raises(ValueError, match="weight.*global, part_0, part_1"):
        over_streams(lambda x: x, PARTS, weights)


def test_a_head_without_streams_is_an_error():
    with pytest.raises(ValueError, match="no streams"):
        over_streams(lambda x: x, {})


@pytest.mark.parametrize("name", ["cross_entropy", "triplet"])
def test_built_in_losses_take_stream_weights(name, random_seed):
    pids = [0, 0, 1, 1]
    streams = {key: torch.randn(4, 8) for key in PARTS}
    output = output_of(streams, streams)
    alone = {
        key: LOSSES.build(name)(output_of({key: x}, {key: x}), batch_of(pids)).item() for key, x in streams.items()
    }

    mean = LOSSES.build(name)(output, batch_of(pids)).item()
    weighted = LOSSES.build(name, streams={"global": 1.0, "part_*": 0.5})(output, batch_of(pids)).item()

    assert mean == pytest.approx(sum(alone.values()) / 3)
    assert weighted == pytest.approx(alone["global"] + 0.5 * (alone["part_0"] + alone["part_1"]) / 2)


# --- cross-entropy -------------------------------------------------------------------


def test_cross_entropy_by_hand():
    logits = torch.tensor([[2.0, 0.0, 0.0]])
    log_total = math.log(math.exp(2) + 2)
    plain = LOSSES.build("cross_entropy")(output_of(logits), batch_of([0]))
    smoothed = LOSSES.build("cross_entropy", label_smoothing=0.3)(output_of(logits), batch_of([0]))
    assert plain.item() == pytest.approx(log_total - 2)
    assert smoothed.item() == pytest.approx(0.8 * (log_total - 2) + 0.2 * log_total)


# --- triplet -------------------------------------------------------------------------

# The furthest positive and nearest negative of each point are (5, 2), (5, sqrt(10)), (1, 2) and (1, 3).
POINTS, POINT_PIDS = [[0.0, 0.0], [3.0, 4.0], [0.0, 2.0], [0.0, 3.0]], [0, 0, 1, 1]
DIFFERENCES = [5 - 2, 5 - 10**0.5, 1 - 2, 1 - 3]


@pytest.mark.parametrize("margin", [0.0, 0.3, 1.5])
def test_triplet_by_hand(margin):
    expected = sum(max(0, difference + margin) for difference in DIFFERENCES) / 4
    assert triplet(POINTS, POINT_PIDS, margin=margin).item() == pytest.approx(expected, rel=1e-5)


def test_soft_margin_by_hand():
    expected = sum(math.log1p(math.exp(difference)) for difference in DIFFERENCES) / 4
    assert triplet(POINTS, POINT_PIDS, margin=None).item() == pytest.approx(expected, rel=1e-5)


def test_an_image_alone_with_its_pid_only_pushes_others_away():
    features = torch.tensor([[0.0, 0.0], [3.0, 4.0]], requires_grad=True)
    loss = triplet(features, [0, 1], margin=6.0)
    loss.backward()
    assert loss.item() == pytest.approx(6 - 5)
    assert features.grad[0].tolist() == pytest.approx([0.6, 0.8])  # a step against this is a step apart


@pytest.mark.parametrize("pids", [[7], [7, 7, 7, 7]])
def test_a_batch_of_one_individual_is_an_error(pids):
    with pytest.raises(ValueError, match="at least two individuals.*identity sampler"):
        triplet(torch.randn(len(pids), 8), pids)


@pytest.mark.parametrize("margin", [0.3, None])
def test_a_later_batch_of_one_individual_is_never_a_usable_value(margin, random_seed):
    loss = LOSSES.build("triplet", margin=margin)
    output = output_of(features=torch.randn(4, 8))
    assert loss(output, batch_of([0, 0, 1, 1])).isfinite()
    assert loss(output, batch_of([1, 1, 1, 1])).isnan()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("pids", [torch.arange(32) // 4, torch.arange(32) // 3, torch.arange(32)])
def test_triplet_equals_exact_arithmetic(pids, device, random_seed):
    """Also for long features that are close together, where rounding errors are largest."""
    values = 30 * (0.3 * torch.randn(32, 384) + torch.randn(384))
    margin = 500.0

    exact = values.double().requires_grad_()
    distances = (exact[:, None] - exact).pow(2).sum(2).clamp(min=1e-30).sqrt()
    same = pids[:, None] == pids
    hardest = [(row[own].max(), row[~own].min()) for row, own in zip(distances, same, strict=True)]
    expected = sum((positive - negative + margin).clamp(min=0) for positive, negative in hardest) / 32
    expected.backward()

    features = values.to(device).requires_grad_()
    loss = triplet(features, pids, margin=margin)
    loss.backward()
    assert loss.item() == pytest.approx(expected.item(), rel=1e-5)
    torch.testing.assert_close(features.grad.cpu(), exact.grad.float(), rtol=0, atol=1e-5 * exact.grad.abs().max())


@pytest.mark.parametrize("margin", [0.3, None])
@pytest.mark.parametrize("scale", [0.0, 1.0, 1000.0])
def test_equal_features_give_finite_gradients(margin, scale, random_seed):
    features = (scale * torch.randn(1, 64)).repeat(8, 1).requires_grad_()
    loss = triplet(features, [0, 0, 1, 1, 2, 2, 3, 3], margin=margin)
    loss.backward()
    assert loss.isfinite()
    assert features.grad.isfinite().all()


def test_a_feature_that_is_not_finite_is_not_hidden():
    features = torch.randn(4, 8)
    features[2, 3] = torch.nan
    assert triplet(features, [0, 0, 1, 1]).isnan()


# --- both ----------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("autocast", [True, False])
@pytest.mark.parametrize("name", ["cross_entropy", "triplet"])
def test_half_precision_input_is_calculated_in_float32(name, autocast, dtype, device, random_seed):
    # Squared lengths are about 2.9e6, and float16 ends at 65504.
    values = (300 * torch.randn(8, 32, device=device)).to(dtype).requires_grad_()
    batch = batch_of([0, 0, 1, 1, 2, 2, 3, 3], device)
    loss = LOSSES.build(name)

    with torch.autocast(device, dtype=dtype, enabled=autocast):
        value = loss(output_of(values, values), batch)
    value.backward()

    exact = values.detach().float()
    assert value.dtype == torch.float32
    assert torch.equal(value, loss(output_of(exact, exact), batch))
    assert values.grad.isfinite().all()
    assert values.grad.any()


@pytest.mark.parametrize(
    ("name", "options"),
    [
        ("cross_entropy", {"label_smoothing": 1.1}),
        ("cross_entropy", {"label_smoothing": -0.1}),
        ("triplet", {"margin": -1}),
    ],
)
def test_impossible_options_are_errors_when_building(name, options):
    with pytest.raises(ValueError, match=f"{next(iter(options))} must be"):
        LOSSES.build(name, **options)


# --- compared with the old losses: delete in step 7, together with them --------------


def assert_same_loss_and_gradient(new, old, values, pids, atol=1e-7):
    results = []
    for loss in (lambda x: new(output_of(x, x), batch_of(pids, x.device)), lambda x: old(x, pids)):
        x = values.clone().requires_grad_()
        value = loss(x)
        value.backward()
        results.append((value, x.grad))
    assert results[0][0] > 0
    torch.testing.assert_close(*(value for value, _ in results), rtol=1e-5, atol=atol)
    torch.testing.assert_close(*(gradient for _, gradient in results), rtol=1e-5, atol=atol)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("smoothing", [0.0, 0.1, 0.5])
def test_cross_entropy_equals_the_old_one(smoothing, device, random_seed):
    old = CrossEntropyLoss(751, eps=smoothing, label_smooth=smoothing > 0)
    new = LOSSES.build("cross_entropy", label_smoothing=smoothing)
    pids = torch.randint(0, 751, (64,), device=device)
    assert_same_loss_and_gradient(new, old, 5 * torch.randn(64, 751, device=device), pids)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("margin", [0.0, 0.3, 5.0])
@pytest.mark.parametrize("repeated", [False, True])  # as when a sampler repeats an image, so that distances tie
def test_triplet_equals_the_old_one(repeated, margin, device, random_seed):
    features = 0.1 * torch.randn(32, 128, device=device)
    if repeated:
        features[1::4] = features[::4]
    pids = torch.arange(32, device=device) // 4
    assert_same_loss_and_gradient(LOSSES.build("triplet", margin=margin), TripletLoss(margin), features, pids)


@pytest.mark.parametrize("device", DEVICES)
def test_triplet_with_single_images_is_close_to_the_old_one(device, random_seed):
    """The old one put an image at a small distance from itself, because of rounding."""
    features = 0.1 * torch.randn(32, 128, device=device)
    pids = torch.arange(32, device=device) // 3
    assert_same_loss_and_gradient(LOSSES.build("triplet"), TripletLoss(), features, pids, atol=1e-3)
