from pathlib import Path

from PIL import Image
import pytest
import torch

from pi_torchreid import DATASETS, Dataset, EmbeddingSet
from pi_torchreid.datasets.base import find_images


def embed(items, embeddings):
    return EmbeddingSet(torch.tensor(embeddings), *(torch.tensor([item[i] for item in items]) for i in (1, 2, 3)))


def distance(query, gallery):
    return torch.cdist(query.embeddings, gallery.embeddings)


def test_all_images_are_unique_and_without_junk():
    class Shop(Dataset):
        junk_pids = frozenset({-1})

        def __init__(self):
            self.train = [("a", 1, 0, 0), ("b", 2, 0, 0)]
            self.query = [("c", 3, 0, 0)]
            self.gallery = [("a", 1, 0, 0), ("c", 3, 0, 0), ["d", 3, 1, 0], ("e", -1, 1, 0)]

    assert Shop().all_images() == [("a", 1, 0, 0), ("b", 2, 0, 0), ("c", 3, 0, 0), ("d", 3, 1, 0)]


def test_dataset_may_leave_out_lists():
    class TrainingOnly(Dataset):
        train_only = True

        def __init__(self):
            self.train = [("a", 1, 0, 0)]

    dataset = TrainingOnly()
    assert dataset.all_images() == dataset.train
    assert not dataset.query and not dataset.gallery


@pytest.mark.parametrize("ignore_same_camera", [True, False])
def test_default_scoring_gets_the_distances_and_the_camera_rule(monkeypatch, ignore_same_camera):
    calls = []
    monkeypatch.setattr(
        "pi_torchreid.datasets.base.cmc_and_map", lambda *args, **kw: calls.append((args, kw)) or {"x": 1}
    )
    dataset = Dataset()
    dataset.ignore_same_camera = ignore_same_camera
    images = embed([("a", 1, 0, 0), ("b", 2, 0, 0)], [[0.0], [1.0]])
    assert dataset.evaluate(images, images[:1], distance) == {"x": 1}
    ((distances, query, gallery), options) = calls[0]
    assert distances.tolist() == [[0.0], [1.0]]
    assert query is images and len(gallery) == 1
    assert options == {"ignore_same_camera": ignore_same_camera}


def test_closed_set_scored_per_source_and_individual():
    """The protocol of WildlifeReID-10k: search the training images, average by source and individual."""

    class Wildlife(Dataset):
        ignore_same_camera = False

        def __init__(self):
            # Source 0 has individuals 1 and 2, source 1 has 3 and 4.
            self.train = [("t1", 1, 0, 0), ("t2", 2, 0, 0), ("t3", 3, 0, 1), ("t4", 4, 0, 1)]
            self.query = [("q1", 1, 0, 0), ("q2", 1, 0, 0), ("q3", 1, 0, 0), ("q4", 2, 0, 0), ("q5", 3, 0, 1)]
            self.gallery = self.train

        def evaluate(self, query, gallery, distance):
            results = {}
            for source in query.dsetids.unique():
                mine, theirs = query[query.dsetids == source], gallery[gallery.dsetids == source]
                right = theirs.pids[distance(mine, theirs).argmin(1)] == mine.pids
                individuals = [right[mine.pids == pid].float().mean() for pid in mine.pids.unique()]
                results[f"accuracy_{source}"] = float(torch.stack(individuals).mean())
            return results | {"accuracy": sum(results.values()) / len(results)}

    dataset = Wildlife()
    gallery = embed(dataset.gallery, [[1.0], [2.0], [3.0], [4.0]])
    # q4 is taken for 1, and q5 is nearest to 2, which belongs to the other source.
    query = embed(dataset.query, [[1.0], [1.1], [0.9], [1.2], [2.1]])
    assert dataset.evaluate(query, gallery, distance) == {"accuracy_0": 0.5, "accuracy_1": 1.0, "accuracy": 0.75}
    assert dataset.all_images() == [*dataset.train, *dataset.query]


def test_find_images_sorts_and_explains(tmp_path):
    for name in ("b.jpg", "a.jpg", "c.png"):
        (tmp_path / name).touch()
    assert [path.name for path in find_images(tmp_path, source="x")] == ["a.jpg", "b.jpg"]
    for folder in (tmp_path / "missing", tmp_path):
        with pytest.raises(FileNotFoundError, match=r"no \*\.bmp in .*https://example\.org"):
            find_images(folder, "*.bmp", source="https://example.org")


def test_toy_dataset_keeps_its_promises(toy_data):
    """Other tests rely on these."""
    a, b, both = (DATASETS.build("toy", toy_data, sources=sources) for sources in (["a"], ["b"], ["a", "b"]))
    assert {item[1:] for item in a.train} == {item[1:] for item in b.train}
    assert {item[0] for item in a.train}.isdisjoint(item[0] for item in b.train)
    assert (len(a.train), len(a.query), len(a.gallery)) == (72, 12, 39)
    assert {pid for _, pid, _, _ in a.train}.isdisjoint(pid for _, pid, _, _ in a.query)
    assert {(pid, camid) for _, pid, camid, _ in a.query} <= {(pid, camid) for _, pid, camid, _ in a.gallery}
    assert len(both.all_images()) == 240
    assert {dsetid: {pid for _, pid, _, d in both.train if d == dsetid} for dsetid in (0, 1)} == {
        0: set(range(1, 7)),
        1: set(range(101, 107)),
    }
    path = Path(a.train[0][0])
    assert Image.open(path).size == (20, 40)
