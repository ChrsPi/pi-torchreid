import pytest
import torch
from torch.utils.data import DataLoader

from pi_torchreid import Batch, EmbeddingSet


def embedding_set(n=5):
    labels = torch.arange(n)
    return EmbeddingSet(torch.rand(n, 3), labels, labels + 10, labels % 2)


@pytest.mark.parametrize(
    ("select", "positions"),
    [(slice(1, 3), [1, 2]), (torch.tensor([True, False, False, False, True]), [0, 4]), ([3, 0], [3, 0]), ([], [])],
)
def test_subset_of_embeddings(select, positions):
    images = embedding_set()
    subset = images[select]
    assert len(subset) == len(positions)
    assert torch.equal(subset.embeddings, images.embeddings[torch.tensor(positions, dtype=torch.long)])
    assert subset.pids.tolist() == positions
    assert subset.camids.tolist() == [p + 10 for p in positions]
    assert subset.dsetids.tolist() == [p % 2 for p in positions]


def test_embeddings_cannot_be_taken_one_by_one():
    with pytest.raises(TypeError, match="not one number"):
        embedding_set()[0]
    with pytest.raises(TypeError, match="not one number"):
        list(embedding_set())


@pytest.mark.parametrize(
    ("embeddings", "pids"),
    [(torch.rand(4, 3), 5), (torch.rand(5), 5), (torch.rand(5, 3), (5, 1)), (torch.rand(5, 3), 4)],
)
def test_embeddings_and_labels_must_agree(embeddings, pids):
    with pytest.raises(ValueError, match="Expected .N, D. embeddings"):
        EmbeddingSet(embeddings, torch.zeros(pids), torch.zeros(5), torch.zeros(5))


def collate(images):
    n = len(images)
    return Batch(torch.stack(images), torch.arange(n), torch.arange(n), torch.zeros(n, dtype=torch.long), ["x"] * n)


def test_batch_moves_every_tensor():
    batch = collate([torch.zeros(3, 2, 2)] * 4).to("meta")
    assert {t.device.type for t in (batch.images, batch.pids, batch.camids, batch.dsetids)} == {"meta"}
    assert batch.paths == ["x"] * 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_data_loader_pins_a_batch():
    (batch,) = DataLoader([torch.zeros(3, 2, 2)] * 4, batch_size=4, collate_fn=collate, pin_memory=True)
    assert all(t.is_pinned() for t in (batch.images, batch.pids, batch.camids, batch.dsetids))
    assert batch.paths == ["x"] * 4
