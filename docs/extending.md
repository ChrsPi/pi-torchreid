# Extending the library

A Python package of your own can add backbones, heads, losses, datasets, transforms and trainers. Nobody has to change the library for it. A config then uses your parts by name, like the built-in ones.

## A complete package

This package adds a head, a loss and a dataset. Its files are:

```text
my-reid/
    pyproject.toml
    my_reid/__init__.py
```

The *entry point* in `pyproject.toml` tells Pi-Torchreid which module to import:

```toml
# pyproject.toml
[project]
name = "my-reid"
version = "0.1"
dependencies = ["pi-torchreid"]

[project.entry-points."pi_torchreid.plugins"]
my_reid = "my_reid"

[build-system]
requires = ["setuptools"]
build-backend = "setuptools.build_meta"
```

The module registers each part under a name:

```python
# my_reid/__init__.py
import csv
from pathlib import Path

from torch import nn

from pi_torchreid import DATASETS, HEADS, LOSSES, Dataset, ReIDOutput


@HEADS.register("attention_pool")
class AttentionPoolHead(nn.Module):
    """Lets the model learn where to look, instead of averaging the whole image."""

    def __init__(self, info, num_classes, queries=4):
        super().__init__()
        self.score = nn.Conv2d(info.patch_dim, queries, 1)
        self.bn = nn.BatchNorm1d(info.patch_dim * queries)
        self.classifier = nn.Linear(info.patch_dim * queries, num_classes, bias=False)

    def forward(self, features):
        weights = self.score(features.patches).flatten(2).softmax(-1)
        parts = weights @ features.patches.flatten(2).transpose(1, 2)
        pooled = parts.flatten(1)
        embedding = self.bn(pooled)
        return ReIDOutput(embedding, {"global": self.classifier(embedding)}, {"global": pooled})


@LOSSES.register("camera_centre")
class CameraCentreLoss(nn.Module):
    """Pulls the average features of the cameras together."""

    def forward(self, output, batch):
        x = output.metric_features["global"]
        centres = [x[batch.camids == c].mean(0) for c in batch.camids.unique()]
        return sum((c - x.mean(0)).pow(2).mean() for c in centres) / len(centres)


@DATASETS.register("my_products")
class MyProducts(Dataset):
    ignore_same_camera = False  # these images have no camera labels

    def __init__(self, root, labels="labels.csv"):
        splits = {"train": [], "query": [], "gallery": []}
        with open(Path(root) / labels) as file:
            for row in csv.DictReader(file):
                splits[row["split"]].append((str(Path(root) / row["path"]), int(row["pid"]), 0, 0))
        self.train, self.query, self.gallery = splits.values()
```

Install it into the same environment, with `pip install -e my-reid` or `uv pip install -e my-reid`. The new names are then in the lists:

```bash
pi-torchreid list heads
```

A config uses them like any other:

```yaml
# my_products.yaml
model:
  input_size: [256, 128]
  backbone: {name: timm, model: vit_pe_core_small_patch16_384.fb}
  head: {name: attention_pool, queries: 6}
losses:
  - {name: cross_entropy, label_smoothing: 0.1}
  - {name: triplet, margin: 0.3}
  - {name: camera_centre, weight: 0.1}
data:
  root: my-data
  train: [my_products]
  test: [my_products]
```

The loss compares cameras, so with this dataset, which has no camera labels, it stays 0. It is here to show the form.

In a script or notebook you need no package: importing a module that registers the part is enough. Do not define a transform in a notebook cell, because the processes that read images may not find it there. After a change, restart the notebook, because a name can be registered only once.

## What each part must provide

| Part | Registry | Built with | Must provide |
|---|---|---|---|
| [Backbone](#backbone) | `BACKBONES` | `input_size, pretrained` | `forward(images) -> BackboneOutput`, and `preprocess` |
| [Head](#head) | `HEADS` | `info, num_classes` | `forward(features) -> ReIDOutput` |
| [Loss](#loss) | `LOSSES` | only options | `forward(output, batch) -> scalar` |
| [Dataset](#dataset) | `DATASETS` | `root` | lists `train`, `query`, `gallery` |
| [Transform](#transform) | `TRANSFORMS` | only options | `__call__(image) -> image` |
| Trainer | `TRAINERS` | `config, run_dir`; `state` and `device` by name | `run() -> results` |

The keys that a config gives to a part, such as `queries: 6`, are passed to its constructor as options. An option that the constructor does not have is an error that lists the ones it has. A name can be registered only once.

The interface of trainers may still change. The other parts are described in full in the [API reference](api/index.md).

### Backbone

```python
from torch import nn

from pi_torchreid import BACKBONES, Backbone, BackboneOutput, Preprocess


@BACKBONES.register("tiny")
class Tiny(Backbone):
    def __init__(self, input_size, pretrained, width=64):
        super().__init__()
        self.preprocess = Preprocess(input_size or (256, 128))
        self.conv = nn.Conv2d(3, width, 16, stride=16)

    def forward(self, images):
        patches = self.conv(images)  # [B, C, H, W]
        return BackboneOutput(pooled=patches.mean((2, 3)), patches=patches)
```

- `input_size` is `(height, width)`, or `None` for the size that suits the backbone best.
- With `pretrained=False` it must not download anything.
- `preprocess` states the size, mean, standard deviation and interpolation that it needs. Nothing else in the library sets them.
- `patches` is always a map `[B, C, H, W]`, also for a transformer. If there is a class token, return it as `cls`.
- Set `source` and `licence` if there are published weights, so that saved models name them.

Feature sizes are measured by the library, so you do not declare them.

### Head

- `info` has the feature sizes: `pooled_dim`, `patch_dim`, `grid` and `has_cls`. Use them, and the head fits any backbone.
- Return the same fields in training and evaluation.
- `logits` has one entry per classifier and `metric_features` one per feature for the triplet loss. Call a single one `global`.
- All weights that are learned belong to the head and not to a loss, also class centres.
- A method `embed(features)` that returns only the embedding is optional. It saves the time for the classifiers.

### Loss

- It gets the `ReIDOutput` of the model and a `Batch` with `images`, `pids`, `camids`, `dsetids` and `paths`.
- It is a `torch.nn.Module` without weights. What it keeps between steps goes into buffers.
- [`over_streams`](api/training.md) gives it the `streams` option of the built-in losses.

### Dataset

[A dataset of your own](datasets.md#a-dataset-of-your-own) explains the lists. To score in another way, override `evaluate`. This one counts how often the nearest image is right:

```python
from pi_torchreid import Dataset


class NearestImage(Dataset):
    def evaluate(self, query, gallery, distance):
        nearest = distance(query, gallery).argmin(1)
        return {"accuracy": float((gallery.pids[nearest] == query.pids).float().mean())}
```

`query` and `gallery` hold embeddings and labels. `distance` applies the metric and the re-ranking of the config.

### Transform

It receives and returns an RGB image as a `uint8` tensor `[3, H, W]`, which already has the input size of the model. Random numbers may come from PyTorch, NumPy or Python. The library seeds all three for each image, so that a run can be repeated.

## Models that need your package

`model.safetensors` records the name and version of the package that its backbone or head comes from. Whoever loads the model must have it installed. Loading a file never imports or installs code that the file names.
