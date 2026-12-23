"""Embedding, comparing and scoring images."""

import itertools
import logging
import os
import random

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn

from pi_torchreid import (
    DATASETS,
    Backbone,
    BackboneOutput,
    Dataset,
    EmbeddingSet,
    Preprocess,
    ReIDModel,
    evaluate,
)
from pi_torchreid.config import ModelConfig
from pi_torchreid.evaluation import (
    cmc_and_map,
    distance,
    distance_function,
    embed_images,
    rerank,
    reranking,
    save_activation_maps,
    save_ranked_images,
    scoring,
    single_shot_cmc_and_map,
)
from pi_torchreid.model import build_model

from .conftest import toy_run_config

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"))]


def images(pids, camids=None, embeddings=None):
    pids = torch.as_tensor(pids)
    camids = torch.zeros_like(pids) if camids is None else torch.as_tensor(camids)
    return EmbeddingSet(torch.zeros(len(pids), 1) if embeddings is None else embeddings, pids, camids, pids * 0)


def random_images(n, seed, pids=15, cameras=3, width=16):
    """Embeddings that are neither useless nor perfect."""
    generator = torch.Generator().manual_seed(seed)
    centres = torch.randn(pids, width, generator=torch.Generator().manual_seed(99))
    labels = torch.randint(pids, (n,), generator=generator)
    noise = 1.5 * torch.randn(n, width, generator=generator)
    return images(labels, torch.randint(cameras, (n,), generator=generator), centres[labels] + noise)


@pytest.fixture
def small_blocks(monkeypatch):
    """Splits small tests into many parts, as large galleries are."""
    monkeypatch.setattr(distance, "_BLOCK_IMAGES", 7)
    monkeypatch.setattr(scoring, "_BLOCK", 500)
    monkeypatch.setattr(reranking, "_BLOCK", 9)


# --- scores --------------------------------------------------------------------------


def test_scores_worked_out_by_hand():
    query = images([1, 2, 9], [0, 0, 0])
    gallery = images([1, 1, 2, 3, 1], [0, 1, 1, 1, 2])
    distances = torch.tensor(
        [
            # The first is skipped. The right ones, last but one and last, are 2nd and 3rd of 4.
            [0.0, 0.5, 0.9, 0.1, 0.6],
            # The right one is 1st.
            [0.5, 0.6, 0.1, 0.9, 0.7],
            # Nobody is right, so this query does not count.
            [0.1, 0.2, 0.3, 0.4, 0.5],
        ]
    )
    scores = cmc_and_map(distances, query, gallery)
    assert scores == pytest.approx({"mAP": ((1 / 2 + 2 / 3) / 2 + 1) / 2, "rank1": 0.5, "rank5": 1, "mINP": 5 / 6})
    assert list(scores) == ["mAP", "rank1", "rank5", "mINP"]
    assert all(type(value) is float for value in scores.values())

    # With the query's camera, the first query has right matches at places 1, 3 and 4.
    scores = cmc_and_map(distances, query, gallery, ignore_same_camera=False)
    assert scores["rank1"] == 1
    assert scores["mAP"] == pytest.approx(((1 + 2 / 3 + 3 / 4) / 3 + 1) / 2)


def test_equal_distances_count_against_the_model():
    pids = [1, 2, 3, 4]
    # In the order of the gallery, the first query would be right at once.
    scores = cmc_and_map(torch.zeros(4, 4), images(pids), images(pids, [1] * 4))
    assert scores == {"mAP": 0.25, "rank1": 0.0, "mINP": 0.25}
    scores = single_shot_cmc_and_map(torch.zeros(4, 4), images(pids), images(pids, [1] * 4))
    assert scores == {"mAP": 0.25, "rank1": 0.0, "mINP": 0.25}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("metric", ["cosine", "euclidean"])
def test_model_that_gives_every_image_the_same_embedding_scores_badly(metric, device):
    query, gallery = random_images(40, 1), random_images(301, 2)
    for part in (query, gallery):
        part.embeddings[:] = torch.randn(16, generator=torch.Generator().manual_seed(0))
    scores = cmc_and_map(distance_function(metric, device=device)(query, gallery), query, gallery)
    assert scores["rank20"] == 0
    assert scores["mAP"] < 0.05


def test_scores_do_not_depend_on_the_order_of_the_gallery():
    query, gallery = random_images(30, 1), random_images(200, 2)
    distances = distance_function("euclidean")(query, gallery).round()  # many are equal
    order = torch.randperm(200, generator=torch.Generator().manual_seed(0))
    assert cmc_and_map(distances, query, gallery) == cmc_and_map(distances[:, order], query, gallery[order])


def test_scores_need_something_to_score():
    with pytest.raises(ValueError, match="set its ignore_same_camera to False"):
        cmc_and_map(torch.zeros(1, 1), images([1]), images([1]))
    with pytest.raises(ValueError, match="No query has a right match") as error:
        cmc_and_map(torch.zeros(1, 1), images([1]), images([2]), ignore_same_camera=False)
    assert "camera" not in str(error.value)
    with pytest.raises(ValueError, match="not a number"):
        cmc_and_map(torch.tensor([[0.0, torch.nan]]), images([1]), images([1, 2], [1, 1]))
    with pytest.raises(ValueError, match="do not fit 2 query and 1 gallery"):
        cmc_and_map(torch.zeros(1, 2), images([1, 2]), images([1]))
    with pytest.raises(ValueError, match="Nothing to score"):
        cmc_and_map(torch.zeros(0, 1), images([]), images([1]))


def test_single_shot_averages_over_all_choices():
    query = images([1])
    # The first image is skipped; the others give 2 * 3 * 2 equally likely galleries.
    gallery = images([1, 1, 1, 2, 2, 2, 3, 3], [0, 1, 2, 1, 1, 1, 1, 1])
    distances = torch.tensor([[0.0, 0.3, 0.6, 0.1, 0.5, 0.9, 0.4, 0.8]])
    choices = list(itertools.product([0.3, 0.6], [0.1, 0.5, 0.9], [0.4, 0.8]))
    expected = sum(right < min(others) for right, *others in choices) / len(choices)

    scores = single_shot_cmc_and_map(distances, query, gallery, repeats=20_000)
    assert scores["rank1"] == pytest.approx(expected, abs=0.02)
    assert scores["rank5"] == 1
    assert scores["mAP"] == cmc_and_map(distances, query, gallery)["mAP"]


def test_single_shot_is_repeatable():
    query, gallery = random_images(30, 1), random_images(200, 2)
    distances = distance_function("cosine")(query, gallery)
    state = torch.get_rng_state()
    first, again = (single_shot_cmc_and_map(distances, query, gallery, seed=3) for _ in range(2))
    assert first == again
    assert first != single_shot_cmc_and_map(distances, query, gallery, seed=4)
    assert torch.equal(torch.get_rng_state(), state)


# --- distances -----------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_distances(device, small_blocks):
    query, gallery = random_images(20, 1), random_images(30, 2)
    a, b = query.embeddings.double(), gallery.embeddings.double()
    euclidean = distance_function("euclidean", device=device)(query, gallery)
    assert torch.allclose(euclidean, (a[:, None] - b).square().sum(2).float(), atol=1e-4)
    cosine = distance_function("cosine", device=device)(query, gallery)
    assert torch.allclose(cosine, 1 - torch.cosine_similarity(a[:, None], b, dim=2).float(), atol=1e-6)
    for matrix in (euclidean, cosine):
        assert (matrix.dtype, matrix.device.type, matrix.shape) == (torch.float32, "cpu", (20, 30))

    subset = distance_function("cosine", device=device)(query[query.camids == 1], gallery[[3, 1]])
    assert torch.allclose(subset, cosine[query.camids == 1][:, [3, 1]], atol=1e-6)


def test_distances_reject_what_cannot_be_compared():
    with pytest.raises(ValueError, match="Unknown metric 'l2'"):
        distance_function("l2")
    distance = distance_function("cosine")
    with pytest.raises(ValueError, match="0 query with 2 gallery"):
        distance(images([]), images([1, 2]))
    with pytest.raises(ValueError, match="1 numbers, and gallery embeddings 3"):
        distance(images([1]), images([1], embeddings=torch.zeros(1, 3)))


@pytest.mark.parametrize("device", DEVICES)
def test_distances_are_exact_when_the_caller_wants_speed(device):
    query, gallery = random_images(20, 1, width=256), random_images(30, 2, width=256)
    distance = distance_function("euclidean", device=device)
    expected = distance(query, gallery)
    before = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        with torch.autocast(device, dtype=torch.bfloat16):
            assert torch.equal(distance(query, gallery), expected)
        assert torch.get_float32_matmul_precision() == "high"
    finally:
        torch.set_float32_matmul_precision(before)


# --- re-ranking ----------------------------------------------------------------------


def test_reranking_through_the_distance_function(small_blocks):
    query, gallery = random_images(30, 1), random_images(200, 2)
    plain, reranked = (distance_function("euclidean", rerank=on)(query, gallery) for on in (False, True))
    compare = distance_function("euclidean")
    matrices = [plain, compare(query, query), compare(gallery, gallery)]
    copies = [matrix.clone() for matrix in matrices]
    assert torch.equal(reranked, rerank(*matrices))
    assert all(torch.equal(matrix, copy) for matrix, copy in zip(matrices, copies, strict=True))
    assert cmc_and_map(reranked, query, gallery)["mAP"] > cmc_and_map(plain, query, gallery)["mAP"] + 0.05


def test_reranking_equal_images_gives_numbers():
    assert rerank(torch.zeros(2, 3), torch.zeros(2, 2), torch.zeros(3, 3)).isfinite().all()


def test_reranking_checks_shapes():
    with pytest.raises(ValueError, match="does not fit 2 query and 3 gallery"):
        rerank(torch.zeros(3, 2), torch.zeros(2, 2), torch.zeros(3, 3))


def test_reranking_refuses_what_does_not_fit_in_memory(monkeypatch, caplog):
    sizes = {"SC_PAGE_SIZE": 1000, "SC_PHYS_PAGES": 1000}  # 1 MB, enough for 500 images
    monkeypatch.setattr(os, "sysconf", sizes.__getitem__)
    distance = distance_function("cosine", rerank=True)
    with caplog.at_level(logging.WARNING):
        distance(random_images(100, 1), random_images(200, 2))
        assert not caplog.records
        distance(random_images(100, 1), random_images(300, 2))
        assert "400 images" in caplog.text
    with pytest.raises(MemoryError, match="Set eval.rerank to false"):
        distance(random_images(100, 1), random_images(401, 2))


@pytest.mark.parametrize(
    ("groups", "file"),
    [
        ("0::/jobs/mine", "sys/fs/cgroup/memory.max"),  # version 2, as seen in a container
        ("0::/jobs/mine", "sys/fs/cgroup/jobs/memory.max"),
        ("5:cpu:/\n4:memory:/jobs/mine", "sys/fs/cgroup/memory/jobs/mine/memory.limit_in_bytes"),
    ],
)
def test_reranking_respects_the_memory_limit_of_the_program(tmp_path, monkeypatch, groups, file):
    monkeypatch.setattr(reranking, "_SYSTEM", tmp_path)
    monkeypatch.setattr(os, "sysconf", {"SC_PAGE_SIZE": 1000, "SC_PHYS_PAGES": 10**6}.__getitem__)
    for name, text in {
        "proc/self/cgroup": groups,
        "sys/fs/cgroup/jobs/mine/memory.max": "max",
        file: "1000000",
    }.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(f"{text}\n")
    reranking.check_memory(500)
    with pytest.raises(MemoryError, match=r"can use 0\.0 GB"):
        reranking.check_memory(501)


def test_reranking_warns_if_other_programs_use_the_memory(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(reranking, "_SYSTEM", tmp_path)
    monkeypatch.setattr(os, "sysconf", {"SC_PAGE_SIZE": 1000, "SC_PHYS_PAGES": 10**8}.__getitem__)  # 100 GB
    (tmp_path / "proc").mkdir()
    (tmp_path / "proc" / "meminfo").write_text("MemTotal: 97656250 kB\nMemAvailable: 9765625 kB\n")  # 10 GB free
    reranking.check_memory(49_000)
    assert not caplog.records
    reranking.check_memory(51_000)
    assert "only 10.0 GB are free now" in caplog.text


# --- embeddings ----------------------------------------------------------------------


def toy_model(**backbone):
    torch.manual_seed(0)
    config = ModelConfig(init="random", input_size=(32, 16), backbone={"name": "toy", **backbone})
    return build_model(config, 5)


@pytest.fixture
def toy_items(toy_components, toy_data):
    return DATASETS.build("toy", toy_data).gallery


@pytest.mark.parametrize("device", DEVICES)
def test_embeddings_are_those_of_each_image(device, toy_items):
    model = toy_model().to(device).eval()
    result = embed_images(model, toy_items, batch_size=16, workers=0)
    pixels = torch.stack([model.preprocess(Image.open(path)) for path, *_ in toy_items])
    with torch.no_grad():
        expected = model(pixels.to(device)).embedding.cpu()
    assert torch.allclose(result.embeddings, expected, atol=1e-5)
    assert (result.embeddings.dtype, result.embeddings.device.type) == (torch.float32, "cpu")
    assert not result.embeddings.requires_grad
    labels = zip(result.pids.tolist(), result.camids.tolist(), result.dsetids.tolist(), strict=True)
    assert list(labels) == [item[1:] for item in toy_items]


@pytest.mark.parametrize("fails", [False, True])
def test_embedding_leaves_training_undisturbed(fails, toy_items):
    model = toy_model().train()
    model.backbone.bn.eval()  # a frozen layer
    if fails:
        nn.init.constant_(model.backbone.fc.weight, torch.nan)

    def state():
        weights = {name: value.clone() for name, value in model.state_dict().items() if "backbone.fc" not in name}
        return [module.training for module in model.modules()], weights, torch.get_rng_state()

    modes, weights, torch_state = state()
    python_state, numpy_state = random.getstate(), np.random.get_state()[1].copy()
    if fails:
        with pytest.raises(ValueError, match="not finite"):
            embed_images(model, toy_items, workers=0)
    else:
        first, again = (embed_images(model, toy_items, workers=0).embeddings for _ in range(2))
        assert torch.equal(first, again)  # so dropout was off
    new_modes, new_weights, new_torch_state = state()
    assert new_modes == modes
    assert all(torch.equal(value, new_weights[name]) for name, value in weights.items())
    assert torch.equal(new_torch_state, torch_state)
    assert random.getstate() == python_state
    assert np.array_equal(np.random.get_state()[1], numpy_state)
    assert torch.is_grad_enabled()


class DtypeHead(nn.Module):
    """Embeds an image as the precision it was calculated in."""

    def embed(self, features):
        return torch.full((len(features.pooled), 1), torch.finfo(features.pooled.dtype).bits)

    forward = embed


@pytest.mark.parametrize(("precision", "bits"), [(None, 32), ("fp32", 32), ("bf16", 16)])
def test_precision(precision, bits, toy_items):
    model = ReIDModel(toy_model().backbone, DtypeHead())
    options = {} if precision is None else {"precision": precision}
    with torch.autocast("cpu", dtype=torch.bfloat16):  # has no effect
        result = embed_images(model, toy_items, workers=0, **options)
    assert result.embeddings.unique().tolist() == [bits]


class BrokenHead(nn.Module):
    """Gives infinite numbers from the image at position ``bad`` onwards."""

    def __init__(self, bad):
        super().__init__()
        self.bad = bad
        self.seen = 0

    def embed(self, features):
        rows = torch.arange(self.seen, self.seen + len(features.pooled))
        self.seen += len(rows)
        return torch.where(rows[:, None] >= self.bad, torch.inf, features.pooled)

    forward = embed


def test_embedding_that_is_not_finite_names_the_image(toy_items):
    model = ReIDModel(toy_model().backbone, BrokenHead(bad=13))
    with pytest.raises(ValueError, match=r"not finite.*learning rate") as error:
        embed_images(model, toy_items, batch_size=5, workers=0)
    assert toy_items[13][0] in str(error.value)


def test_embedding_rejects_bad_requests(toy_items):
    with pytest.raises(ValueError, match="no images"):
        embed_images(toy_model(), [], workers=0)
    with pytest.raises(ValueError, match="Unknown precision 'half'"):
        embed_images(toy_model(), toy_items, workers=0, precision="half")


# --- evaluate ------------------------------------------------------------------------


@pytest.fixture
def toy_config(toy_components, toy_data):
    def make(**sections):
        return toy_run_config(toy_data, **sections)

    return make


@pytest.mark.parametrize("rerank", [False, True])
def test_evaluate_is_embedding_comparing_and_scoring(toy_config, toy_data, rerank, caplog):
    config = toy_config(eval={"metric": "cosine", "rerank": rerank, "batch_size": 30}, data={"test": ["toy"]})
    model = toy_model()
    with caplog.at_level(logging.INFO, logger="pi_torchreid"):
        results = evaluate(model, config)

    dataset = DATASETS.build("toy", toy_data)
    query, gallery = (embed_images(model, items, workers=0) for items in (dataset.query, dataset.gallery))
    expected = cmc_and_map(distance_function("cosine", rerank=rerank)(query, gallery), query, gallery)
    assert results == {"toy": pytest.approx(expected, abs=1e-6)}
    assert "toy: embedded 51 images" in caplog.text
    assert f"mAP       {expected['mAP']:.4f}\n" in caplog.text


def test_evaluate_uses_worker_processes_and_the_same_numbers(toy_config):
    model = toy_model()
    alone, together = (evaluate(model, toy_config(data={"test": ["toy"], "workers": n})) for n in (0, 2))
    assert alone == together


def test_evaluate_applies_degradations(toy_config):
    test = {"test": ["toy"]}
    noise = [{"name": "gaussian_noise", "std": 0.5}]
    model = toy_model()
    clean, noisy, again = (
        evaluate(model, toy_config(data=test | {"eval_transforms": transforms})) for transforms in ([], noise, noise)
    )
    assert noisy == again != clean


def test_random_degradations_follow_the_seed_of_the_run(toy_config, toy_data, monkeypatch):
    class ShowsSum(type(DATASETS.build("toy", toy_data))):
        def evaluate(self, query, gallery, distance):
            return {"sum": query.embeddings.double().sum()}

    monkeypatch.setitem(DATASETS._factories, "toy", ShowsSum)
    config = toy_config(data={"eval_transforms": [{"name": "gaussian_noise"}]})
    model = build_model(config.model, 12)
    results = []
    for config.train.seed in (1, 2, 1):
        results.append(evaluate(model, config)["toy"]["sum"])
    assert results[0] == results[2] != results[1]


def test_evaluate_reads_each_image_once(toy_config, toy_data, monkeypatch):
    """As in CUHK03's classic split, where all test images are both query and gallery."""

    class Shared(Dataset):
        def __init__(self):
            self.gallery = DATASETS.build("toy", toy_data).gallery[3:]
            # The same files, in another order and with other labels.
            self.query = [(path, pid, camid + 10, 5) for path, pid, camid, _ in reversed(self.gallery)]

        def evaluate(self, query, gallery, distance):
            assert query.pids.tolist() == [item[1] for item in self.query]
            assert query.camids.tolist() == [item[2] for item in self.query]
            assert query.dsetids.unique().tolist() == [5]
            assert gallery.camids.tolist() == [item[2] for item in self.gallery]
            assert torch.equal(query.embeddings, gallery.embeddings.flip(0))
            return {"images": len(query)}

    read = []
    resize = type(toy_model().preprocess).resize
    monkeypatch.setattr("pi_torchreid.preprocess.Preprocess.resize", lambda *args: read.append(1) or resize(*args))
    assert evaluate(toy_model(), toy_config(), {"shared": Shared()}) == {"shared": {"images": 36.0}}
    assert len(read) == 36


def test_protocol_per_source_that_searches_the_training_images(toy_config, toy_data):
    """As in WildlifeReID-10k: accuracy per source and individual, among known individuals."""

    class Wildlife(Dataset):
        ignore_same_camera = False

        def __init__(self):
            images = DATASETS.build("toy", toy_data, sources=["a", "b"]).train
            self.train = images[1::2]
            self.query, self.gallery = images[::2], self.train

        def evaluate(self, query, gallery, distance):
            assert query.embeddings.shape[1] == gallery.embeddings.shape[1] == 32
            results = {}
            for source in query.dsetids.unique().tolist():
                mine, theirs = query[query.dsetids == source], gallery[gallery.dsetids == source]
                right = theirs.pids[distance(mine, theirs).argmin(1)] == mine.pids
                individuals = [right[mine.pids == pid].float().mean() for pid in mine.pids.unique()]
                results[f"accuracy_{source}"] = torch.stack(individuals).mean()
            return results | {"accuracy": sum(results.values()) / len(results)}

    results = evaluate(toy_model(width=16), toy_config(), {"wildlife": Wildlife(), "again": Wildlife()})
    assert list(results) == ["wildlife", "again"]
    scores = results["wildlife"]
    assert list(scores) == ["accuracy_0", "accuracy_1", "accuracy"]
    assert all(type(value) is float for value in scores.values())
    assert scores["accuracy"] == pytest.approx((scores["accuracy_0"] + scores["accuracy_1"]) / 2)
    # Colours are easy to recognise from the same camera, even without training.
    assert scores["accuracy"] > 0.9


def test_evaluate_shows_all_metrics_in_one_table(toy_config, toy_data, caplog):
    class Other(Dataset):
        def __init__(self, scores):
            self.scores = scores
            self.query = self.gallery = DATASETS.build("toy", toy_data).query

        def evaluate(self, query, gallery, distance):
            return self.scores

    with caplog.at_level(logging.INFO, logger="pi_torchreid"):
        evaluate(toy_model(), toy_config(), {"a": Other({"mAP": 0.5}), "a_long_name": Other({"accuracy": 1})})
    assert caplog.messages[-1].splitlines() == [
        "Results:",
        "                 a  a_long_name",
        "mAP         0.5000            -",
        "accuracy         -       1.0000",
    ]


@pytest.mark.parametrize("scores", [0.5, None, {"mAP": "0.5"}, {"mAP": torch.zeros(2)}, {1: 0.5}])
def test_protocol_must_return_numbers_by_name(toy_config, toy_data, scores):
    dataset = DATASETS.build("toy", toy_data)
    dataset.evaluate = lambda query, gallery, distance: scores
    with pytest.raises(TypeError, match="dataset 'mine' must return numbers by name"):
        evaluate(toy_model(), toy_config(), {"mine": dataset})


def test_evaluate_without_datasets(toy_config):
    assert evaluate(toy_model(), toy_config(data={"test": []})) == {}


# --- ranked images -------------------------------------------------------------------


def test_ranked_images(tmp_path):
    colours = {"blue": (0, 0, 255), "yellow": (255, 255, 0), "grey": (128, 128, 128), "purple": (128, 0, 128)}
    for name, colour in colours.items():
        Image.new("RGB", (30, 60), colour).save(tmp_path / f"{name}.png")
    query = [(str(tmp_path / "blue.png"), 1, 0, 0)] * 2
    gallery = [(str(tmp_path / f"{name}.png"), pid, camid, 0) for name, pid, camid in
               (("yellow", 1, 1), ("grey", 2, 0), ("purple", 1, 0))]  # fmt: skip
    distances = torch.tensor([[0.3, 0.2, 0.1], [0.1, 0.1, 0.1]])
    folder = tmp_path / "new" / "folder"

    def look(name, places):
        with Image.open(folder / name) as picture:
            assert picture.height == 80
            pixels = np.asarray(picture).astype(int)
        # For each place, a border and a middle pixel.
        lefts = [0, *(40 + 50 + i * 50 for i in range(places))]
        return [(pixels[40, left + 1], pixels[40, left + 20]) for left in lefts], picture.width

    def check(found, expected):
        for (border, middle), (border_colour, name) in zip(found, expected, strict=True):
            assert np.abs(border - border_colour).max() < 60
            assert np.abs(middle - colours[name]).max() < 20

    green, red, black = (0, 255, 0), (255, 0, 0), (0, 0, 0)
    save_ranked_images(folder, distances, query, gallery, top=2, size=(80, 40))
    assert sorted(path.name for path in folder.iterdir()) == ["00000_blue.jpg", "00001_blue.jpg"]
    for name in ("00000_blue.jpg", "00001_blue.jpg"):  # the same: at equal distances, wrong ones come first
        found, width = look(name, 2)
        assert width == 40 + 50 + 40 + 10 + 40
        check(found, [(black, "blue"), (red, "grey"), (green, "yellow")])

    # The query's camera is kept, and places without an image stay empty.
    save_ranked_images(folder, distances, query, gallery, top=4, size=(80, 40), ignore_same_camera=False)
    found, _ = look("00000_blue.jpg", 4)
    check(found[:4], [(black, "blue"), (green, "purple"), (red, "grey"), (green, "yellow")])
    assert min(found[4][1]) > 250

    with pytest.raises(ValueError, match="do not fit 1 query"):
        save_ranked_images(folder, distances, query[:1], gallery)


class Brightness(Backbone):
    """Finds two features in each square of 8 pixels: how much of it is white, and how much is not."""

    def __init__(self, cls=None):
        super().__init__()
        self.preprocess = Preprocess((64, 32), mean=(0, 0, 0), std=(1, 1, 1))
        self.scale = nn.Parameter(torch.ones(1))
        self.cls = None if cls is None else torch.tensor([cls])

    def forward(self, images):
        white = self.scale * nn.functional.avg_pool2d(images[:, :1], 8)
        patches = torch.cat([white, 0.5 * (1 - white)], 1)
        cls = None if self.cls is None else self.cls.expand(len(images), -1)
        return BackboneOutput(patches.mean((2, 3)), patches, cls)


@pytest.mark.parametrize(
    ("cls", "white_is_hot"), [(None, True), ([1.0, 0.0], True), ([0.0, 1.0], False)], ids=["cnn", "vit", "other vit"]
)
def test_activation_maps(cls, white_is_hot, tmp_path):
    pixels = np.zeros((128, 64, 3), np.uint8)
    pixels[32:64, 32:] = 255  # after resizing, the third and fourth row of squares, on the right
    items = []
    for folder in "ab":
        (tmp_path / folder).mkdir()
        Image.fromarray(pixels).save(tmp_path / folder / "x.png")
        items.append((str(tmp_path / folder / "x.png"), 0, 0, 0))
    model = ReIDModel(Brightness(cls), nn.Identity()).train()
    save_activation_maps(tmp_path / "new" / "maps", model, items, batch_size=1, workers=0)

    assert model.training
    assert sorted(path.name for path in (tmp_path / "new" / "maps").iterdir()) == ["00000_x.jpg", "00001_x.jpg"]
    picture = np.asarray(Image.open(tmp_path / "new" / "maps" / "00001_x.jpg")).astype(int)
    assert picture.shape == (64, 3 * 32 + 2 * 10, 3)
    image, heat, both = picture[:, :32], picture[:, 42:74], picture[:, 84:]
    assert np.abs(image - pixels[::2, ::2]).mean() < 5
    hot = heat[..., 0] > heat[..., 2] + 50  # red, not blue
    white = image[..., 0] > 128
    assert (hot == (white if white_is_hot else ~white)).mean() > 0.95
    assert np.abs(both - (0.3 * image + 0.7 * heat)).mean() < 10


def test_activation_maps_ignore_the_precision_of_the_caller(tmp_path):
    Image.new("RGB", (32, 64), "white").save(tmp_path / "x.png")
    model = build_model(ModelConfig(init="random", input_size=(64, 32), backbone={"name": "osnet_x0_25"}), 2)
    for name, enabled in (("plain", False), ("autocast", True)):
        with torch.autocast("cpu", torch.bfloat16, enabled=enabled):
            save_activation_maps(tmp_path / name, model, [(str(tmp_path / "x.png"), 0, 0, 0)], workers=0)
    assert (tmp_path / "plain/00000_x.jpg").read_bytes() == (tmp_path / "autocast/00000_x.jpg").read_bytes()


# --- compared with the plainest way to calculate them, on more images --------------------


def simple_scores(distances, query, gallery, k=(1, 5, 10, 20)):
    """Sorts the gallery for each query, as the evaluation code of Market-1501 does."""
    precisions, firsts = [], []
    for row, pid, camid in zip(distances.tolist(), query.pids.tolist(), query.camids.tolist(), strict=True):
        labels = zip(row, gallery.pids.tolist(), gallery.camids.tolist(), strict=True)
        right = [other == pid for _, other, camera in sorted(labels) if (other, camera) != (pid, camid)]
        if any(right):
            places = [place for place, match in enumerate(right, start=1) if match]
            precisions.append(np.mean([number / place for number, place in enumerate(places, start=1)]))
            firsts.append(places[0])
    return np.mean(precisions), [np.mean(np.array(firsts) <= rank) for rank in k]


@pytest.mark.parametrize("metric", ["cosine", "euclidean"])
def test_scores_equal_simple_ones(metric, small_blocks):
    for seed in range(5):
        # Some queries have no match at all, or only from their own camera.
        query, gallery = random_images(60, seed, pids=40), random_images(150, seed + 100, pids=40)
        distances = distance_function(metric)(query, gallery)
        mAP, cmc = simple_scores(distances, query, gallery)
        scores = cmc_and_map(distances, query, gallery)
        assert 0.02 < scores["mAP"] < 0.98
        assert scores["mAP"] == pytest.approx(mAP, abs=1e-6)
        assert [scores[f"rank{k}"] for k in (1, 5, 10, 20)] == pytest.approx(cmc, abs=1e-6)


def test_single_shot_scores_equal_simple_ones_on_average():
    query, gallery = random_images(30, 1), random_images(90, 2)
    distances = distance_function("cosine")(query, gallery)
    random = np.random.RandomState(0)
    draws = []
    for _ in range(50):
        for q in range(len(query)):
            # One image of each individual, after leaving out those of the query's own camera.
            allowed = (gallery.pids != query.pids[q]) | (gallery.camids != query.camids[q])
            if (gallery.pids[allowed] == query.pids[q]).any():
                shot = [random.choice(np.flatnonzero(allowed & (gallery.pids == pid))) for pid in gallery.pids.unique()]
                _, cmc = simple_scores(distances[q : q + 1, shot], query[[q]], gallery[shot], k=(1, 5))
                draws.append(cmc)
    scores = single_shot_cmc_and_map(distances, query, gallery, repeats=500)
    assert 0.1 < scores["rank1"] < 0.9
    assert [scores["rank1"], scores["rank5"]] == pytest.approx(np.mean(draws, 0).tolist(), abs=0.015)
    assert scores["mAP"] == pytest.approx(simple_scores(distances, query, gallery)[0], abs=1e-6)


def simple_reranking(query_gallery, query_query, gallery_gallery, k1=20, k2=6, lambda_value=0.3):
    """The formulas of the paper, with a set of neighbours for each image."""
    queries, half = len(query_query), round(k1 / 2)
    distances = np.block([[query_query, query_gallery], [query_gallery.T, gallery_gallery]]) ** 2
    distances /= distances.max(1, keepdims=True)
    order = distances.argsort(1).tolist()

    def reciprocal(image, k):
        return {other for other in order[image][: k + 1] if image in order[other][: k + 1]}

    encoded = np.zeros_like(distances)
    for image in range(len(distances)):
        near = reciprocal(image, k1)
        others = [reciprocal(other, half) for other in near]
        members = sorted(near.union(*(other for other in others if 3 * len(other & near) > 2 * len(other))))
        weights = np.exp(-distances[image, members])
        encoded[image, members] = weights / weights.sum()
    if k2 != 1:
        encoded = np.stack([encoded[order[image][:k2]].mean(0) for image in range(len(distances))])
    overlap = np.stack([np.minimum(row, encoded[queries:]).sum(1) for row in encoded[:queries]])
    jaccard = 1 - overlap / (2 - overlap)
    return (1 - lambda_value) * jaccard + lambda_value * distances[:queries, queries:]


@pytest.mark.parametrize("options", [{}, {"k1": 7, "k2": 1, "lambda_value": 0.6}, {"k1": 5, "k2": 9}])
@pytest.mark.parametrize("metric", ["cosine", "euclidean"])
def test_reranking_equals_a_simple_one(metric, options, small_blocks):
    query, gallery = random_images(30, 1), random_images(200, 2)
    distance = distance_function(metric)
    matrices = [distance(a, b) for a, b in ((query, gallery), (query, query), (gallery, gallery))]
    simple = simple_reranking(*(matrix.numpy() for matrix in matrices), **options)
    assert np.abs(rerank(*matrices, **options).numpy() - simple).max() < 1e-6
