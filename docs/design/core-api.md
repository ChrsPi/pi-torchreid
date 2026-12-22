# Core API design

Status: approved. Implementation follows the steps below.

## The design in brief

- A model is a **backbone** plus a **head**. **Losses** are separate and never change what the model returns.
- `forward` always returns the same typed object, in train and eval mode.
- Other packages add backbones, heads, losses, datasets, transforms and trainers through registries and a standard Python entry point.
- One timm adapter supplies modern backbones. OSNet, ResNet-50/IBN and PCB stay as fully supported models, and their existing torchreid weights keep loading.
- Typed Pydantic models loaded from YAML replace yacs.
- The backbone states the preprocessing it needs, and every saved model carries it.
- Training and inference speed count as much as accuracy. Every published result reports both.

Interfaces, examples and timm statements were tried in a throwaway prototype (timm 1.0.32, PyTorch 2.10).

## Decisions

| Question | Decision |
|---|---|
| Default backbone | PE-Core Small (Apache-2.0, 24M parameters), provisional until step 8 has ReID results. SigLIP2 ViT-B/16 (Apache-2.0, 93M) is the larger, accuracy-first recipe |
| Configuration | Pydantic replaces yacs. Old YAML files stop working |
| `projects/` | Deleted in step 7; git history keeps it |
| ResNet variants | ResNet-50 only: plain, `fc512`, IBN-a and IBN-b |
| `k_tfm` and `GPU-Re-Ranking/` | Deleted |
| RMSprop, RAdam, step schedules, domain and dataset samplers | Kept |
| Licence of published weights; version number | Open, to settle before the first release |

## Speed

Measured on one RTX 4070 Ti SUPER (256x128, batch 64, bf16, random weights, model only, no data loading). Each figure is the median of three short timings; the GPU also drove a display, so treat small differences as noise.

| Model | Parameters (M) | Training img/s | Training memory (GB) | Inference img/s |
|---|---|---|---|---|
| `osnet_x1_0` | 2.6 | 1087 | 2.7 | 3150 |
| `resnet50` | 25.0 | 1276 | 2.4 | 3952 |
| `pcb_p6` | 25.2 | 952 | 2.7 | 3527 |
| PE-Core ViT-S/16 | 23.7 | 1252 | 2.2 | 3816 |
| DINOv3 ViT-S/16 | 21.9 | 847 | 2.3 | 3703 |
| DINOv3 ConvNeXt-T | 28.4 | 709 | 3.2 | 3756 |
| SigLIP2 ViT-B/16 | 93.4 | 483 | 4.6 | 1551 |
| DINOv3 ConvNeXt-S | 50.0 | 464 | 5.1 | 1687 |
| DINOv3 ViT-B/16 | 86.2 | 353 | 5.4 | 1444 |

- **Small backbones come first.** PE-Core Small is about as fast as ResNet-50. The ViT-B models are roughly 2.5 to 3.5 times slower to train.
- **Every results table** lists training time to the final result, training and inference throughput, memory, and embedding size. Embedding size drives search cost: `pcb_p6` gives 12,288 numbers per image, a ViT-S gives 384.
- **Known cost:** the head also computes logits in eval mode, so the output always has the same fields. For PCB this made single-image inference about 10% slower than the old model (4.6 to 5.1 ms) and batches of 64 about 1% slower. Whether extraction may skip the logits is still open, and will be decided in step 5.
- **`pi-torchreid benchmark`** produces the model figures for any config, including external plugins.
- **Data loading is part of speed.** The trainer logs the share of time spent waiting for data, because decoding images can easily take longer than a small model's training step.
- `train.compile: true` turns on `torch.compile`. It is off by default because it delays the start.

## Model interface

```python
@dataclass
class BackboneOutput:
    pooled: Tensor               # [B, P]        the backbone's own pooling
    patches: Tensor              # [B, C, H, W]  always a spatial map, CNN or ViT
    cls: Tensor | None = None    # [B, C]        None if there is no class token
    extras: dict[str, Tensor] = field(default_factory=dict)  # e.g. an earlier layer

@dataclass
class FeatureInfo:               # what a head needs to know to build its layers
    pooled_dim: int              # P, which can differ from C
    patch_dim: int               # C
    grid: tuple[int, int]        # H, W
    has_cls: bool

@dataclass
class ReIDOutput:
    embedding: Tensor                     # [B, D]  compare images with this
    logits: dict[str, Tensor]             # stream name -> [B, num_ids]
    metric_features: dict[str, Tensor]    # stream name -> features for triplet-style losses
    extras: dict[str, Tensor] = field(default_factory=dict)  # for a matching custom loss

class ReIDModel(nn.Module):
    def forward(self, images) -> ReIDOutput:
        return self.head(self.backbone(images))
```

When building a model, the library sends one blank image through the backbone and fills in `FeatureInfo`, so backbone authors declare nothing. The two widths are separate because they often differ: OSNet x0_25 has 128-channel patches but a 512-wide pooled feature.

`embedding` is not normalised; the evaluator applies the configured metric. Eval mode changes only dropout and batch norm, never the fields.

## What an extension must provide

| Part | Constructor | Must provide |
|---|---|---|
| Backbone | `(input_size, pretrained, **options)` | `forward(images) -> BackboneOutput`; attributes `preprocess`, `source`, `licence` |
| Head | `(info: FeatureInfo, num_classes, **options)` | `forward(BackboneOutput) -> ReIDOutput` |
| Loss | `(**options)` | `forward(ReIDOutput, Batch) -> scalar` |
| Dataset | `(root, **options)` | `train`, `query`, `gallery`: lists of `(path, pid, camid, dsetid)` |
| Transform | `(**options)` | `__call__(image) -> image` |

- **Backbone:** `input_size` is `(height, width)`, or `None` for the native size. The base class supplies `param_groups(lr, weight_decay, layer_decay)`; override it to support `layer_decay`, which otherwise raises an error.
- **Batch:** a dataclass with `images`, `pids`, `camids`, `dsetids` (tensors) and `paths`.
- **Losses hold no learnable weights.** Classifiers, class centres and prompts belong in the head, so they are always saved and optimised.
- **Transform:** receives and returns an RGB `uint8` tensor `[3, H, W]`, already at the model's input size. Normalisation follows. Any torchvision v2 class name also works without registration, as today.

**Datasets own their scoring.** The base class has one method to override:

```python
def evaluate(self, query, gallery, distance) -> dict[str, float]
```

`query` and `gallery` hold embeddings plus all three labels. `distance(query, gallery)` applies the configured metric and works on subsets. The default returns CMC and mAP, skipping same-camera matches unless the dataset sets `ignore_same_camera = False`. CUHK03 overrides the method. So does WildlifeReID-10k, whose closed-set protocol averages accuracy over source datasets (`dsetid`) and individuals, and searches the training images.

## A complete external package

```toml
# pyproject.toml
[project]
name = "my-reid"
version = "0.1"
dependencies = ["pi-torchreid"]

[project.entry-points."pi_torchreid.plugins"]
my_reid = "my_reid"
```

```python
# my_reid/__init__.py
import csv
from pathlib import Path
from torch import nn
from pi_torchreid import DATASETS, HEADS, LOSSES, Dataset, ReIDOutput

@HEADS.register("attention_pool")
class AttentionPoolHead(nn.Module):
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
class CameraCentreLoss(nn.Module):   # pulls each camera's average feature together
    def forward(self, output, batch):
        x = output.metric_features["global"]
        centres = [x[batch.camids == c].mean(0) for c in batch.camids.unique()]
        return sum((c - x.mean(0)).pow(2).mean() for c in centres) / len(centres)

@DATASETS.register("my_products")
class MyProducts(Dataset):
    ignore_same_camera = False       # these images have no camera labels

    def __init__(self, root, labels="labels.csv"):
        splits = {"train": [], "query": [], "gallery": []}
        with open(Path(root) / labels) as file:
            for row in csv.DictReader(file):
                splits[row["split"]].append((str(Path(root) / row["path"]), int(row["pid"]), 0, 0))
        self.train, self.query, self.gallery = splits.values()
```

```bash
pi-torchreid train --config my.yaml model.head.name=attention_pool model.head.queries=6
```

Each registry has `register(name)` and `build(name, ...)`. Duplicate names are errors; unknown names list what is available. Installed plugins are imported once, at first lookup. In a notebook, importing the module is enough. A checkpoint records the plugins that supply its backbone and head, but loading one never imports code named inside the file.

## Heads and losses

| Head | `embedding` | `logits` | `metric_features` |
|---|---|---|---|
| `linear` (OSNet compatible) | pooled feature | 1 | pooled feature |
| `bnneck` (default) | feature after batch norm | 1 | feature before batch norm |
| `pcb` | normalised parts, joined | 1 per part | same as embedding |

PCB becomes a head over `patches`, so it works with any backbone. Classic PCB is `resnet50` with `last_stride: 1` plus this head, and must match today's PCB in training as well as evaluation. It ships as a maintained recipe.

The trainer adds up a weighted list of losses and logs each. By default, `cross_entropy` and `triplet` average over all streams. A method with unequal streams sets group weights:

```yaml
- {name: triplet, margin: 0.3, streams: {global: 1.0, "part_*": 0.5}}
```

Each pattern is averaged, then weighted. A pattern that matches nothing is an error.

**Check against published methods.** FM-ReID fits as one head plus one diversity loss: `info.grid` sizes its position embedding, `streams` expresses its loss weights, and `extras` feeds the diversity loss. CLIP-ReID also needs a text encoder and two training stages, so it will bring its own trainer, selected with `train.trainer`. The `Trainer` subclass interface stays marked unstable until then.

## The timm adapter

`backbone: {name: timm, model: <timm name>}`. Supported families: DINOv3 (ViT and ConvNeXt), SigLIP2, PE-Core, plain ViTs and ordinary CNNs. At construction, the adapter checks the output layout and rejects anything else, such as Swin, Hiera and variable-resolution "NaFlex" models.

| timm behaviour | Adapter |
|---|---|
| SigLIP2 and PE-Core reject 256x128 unless built for it | Passes `img_size`; timm resamples position embeddings when loading weights |
| ViTs return tokens, with 0 (SigLIP2), 1 (PE-Core base) or 5 (DINOv3) extra ones first | Reads the count, fills `cls` if there is one, reshapes the rest to `patches` |
| Default pooling and mean/std differ by family | Keeps timm's pooling as `pooled`; copies mean/std into `preprocess` |
| A size that is not a multiple of the patch size is silently cropped | Raises an error |

We keep our own ResNet-50 because timm has no IBN variants, and its finer-feature-map option adds dilation, unlike the standard ReID change. The three near-identical ResNet files become one, with `ibn` and `last_stride` options.

## Configuration

**Recommendation: Pydantic plus YAML.** It gives typed objects and clear errors, and rejects misspelt keys, for one new dependency. Yacs needs every key declared in advance, which fights plugins. Plain dataclasses would leave us writing the validation. Hydra is more than we need.

```yaml
model:
  init: pretrained              # or "random", or a .safetensors file to fine-tune
  input_size: [256, 128]        # omit to use the backbone's native size
  backbone: {name: timm, model: vit_pe_core_small_patch16_384.fb}
  head: {name: bnneck}
losses:
  - {name: cross_entropy, weight: 1.0, label_smoothing: 0.1}
  - {name: triplet, weight: 1.0, margin: 0.3}
data:
  root: reid-data
  train: [market1501]           # or {name: cuhk03, labeled: true} to pass options
  test: [market1501, msmt17]    # cross-dataset results come from this list
  sampler: {name: identity, images_per_id: 4}   # or random, domain, dataset
  transforms: [{name: RandomHorizontalFlip}, {name: random_erase, p: 0.5}]
optim:
  {name: AdamW, lr: 3.0e-4, backbone_lr: 3.0e-5, layer_decay: 0.75, weight_decay: 0.05}
train: {trainer: standard, epochs: 60, batch_size: 64, warmup_epochs: 5, precision: bf16, seed: 1}
eval: {metric: cosine}
```

Learning rates are untuned. For a component, keys other than `name` (and a loss's `weight`) go to its constructor, which rejects unknown ones. Our loader must read `3e-4` as a number; PyYAML treats it as text. It also rejects repeated keys, of which PyYAML keeps only the last.

Options must be plain JSON values, because checkpoints store the config as JSON: infinities, dates and mapping keys that are not text are errors, and tuples become lists. An override can change part of a section the file leaves out, but not an item of a default list: `losses.1.margin=0.5` needs `losses` in the file.

**Fine-tuning from a file:** every backbone tensor must match, which for SigLIP2 and PE-Core includes the input size. Head tensors load where name and shape match, so a different number of identities gets a new classifier. Skipped tensors are logged. The model takes mean, std and interpolation from the file, and keeps its own input size. Convert old torchreid files first.

## Command line

```bash
pi-torchreid train   --config market1501_pe_core_s16 data.root=/data
pi-torchreid train   --resume runs/my_run/last.pt
pi-torchreid eval    --weights model.safetensors 'data.test=[msmt17]'
pi-torchreid extract --weights model.safetensors --images crops/ --out features.npz
pi-torchreid convert old_pcb.pth --arch pcb_p6 --out model.safetensors
pi-torchreid benchmark --config market1501_pe_core_s16
pi-torchreid list    heads
```

`--config` takes a file or the name of a recipe shipped in the package. `eval`, `extract` and `--resume` rebuild the model from the file and never download pretrained weights. Each command is a thin wrapper over a Python function.

## Preprocessing

The backbone creates `Preprocess(size, mean, std, interpolation)`. Training, evaluation and extraction all use it, and nothing else defines image size or normalisation. This removes the 256x128 assumption.

We resize the whole crop and ignore timm's `crop_pct`, since trimming an already tight crop loses information.

## Optimiser

- `optim.name` is any `torch.optim` class whose step needs no closure, and extra keys go to its constructor. `RAdam` sets `decoupled_weight_decay=True`, which matches the old hand-written version.
- The head uses `lr`; the backbone uses `backbone_lr`, reduced for earlier layers by `layer_decay`.
- Biases, normalisation weights, and position and class tokens get no weight decay.
- Warmup and cosine decay scale all groups together.
- Triplet distances stay in float32 under mixed precision.

**A trap to avoid:** timm's layer grouping only attaches an `lr_scale` value, which PyTorch optimisers ignore. The adapter must multiply it into `lr`, and a test must cover this.

## Checkpoints

- **`model.safetensors`**, for sharing: weights plus a JSON header. It cannot run code when loaded, and loading is strict.
- **`last.pt`**, for resuming: model, optimiser, scheduler, gradient scaler, epoch, random state and config.

```json
{"format": 1, "library": "<version>", "num_classes": 751, "metric": "cosine",
 "config": {"...": "full resolved config"},
 "preprocess": {"size": [256, 128], "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5],
                "interpolation": "bicubic"},
 "licence": {"weights": null, "backbone": "apache-2.0",
             "backbone_source": "timm/vit_base_patch16_siglip_224.v2_webli"},
 "training_data": ["market1501"], "results": {}, "plugins": {}}
```

The backbone licence comes from the backbone's `licence` attribute. The weights licence starts empty and must be set before we publish. DINOv3 models print a licence notice: Meta requires derivative works to be shared under its agreement, with a copy included.

**Old torchreid weights.** `load_torchreid(path, arch="pcb_p6")` returns a normal `ReIDModel`. It covers every model we keep: all OSNet variants, `resnet50`, `resnet50_fc512`, `resnet50_ibn_a`, `resnet50_ibn_b`, `pcb_p4` and `pcb_p6`. It uses today's safe loader, moves `classifier.*` (and PCB's `conv5.*`) to the head and the rest to the backbone, and fails on any mismatch. For OSNet, a prototype loaded 13 files (nine ImageNet, four public MSMT17) with embeddings bit-identical to the current code on CPU. The implementation is bit-identical for all fifteen models, in eval and train mode; no public PCB or IBN ResNet ReID files were found to try.

Old files record neither preprocessing nor metric. The loader and `convert` therefore accept input size, mean, std and metric. They default to today's settings (256x128, ImageNet values, Euclidean) and print what was assumed.

## Today's features: kept or removed

| Feature | Outcome |
|---|---|
| Freezing the backbone first (`fixbase_epoch`) | Kept: `train.freeze_backbone_epochs` |
| Training on all images (`combineall`) | Kept, per training dataset: `{name: msmt17, all_images: true}` |
| Re-ranking | Kept: `eval.rerank` |
| Test-time degradations | Kept: `data.eval_transforms`, using the same transforms |
| Ranked-result images | Kept as a Python function |
| Adam/AMSGrad, SGD, RMSprop, RAdam | Kept: PyTorch's own optimisers, by name; our `radam.py` is deleted |
| Domain and dataset samplers | Kept: `data.sampler` |
| Step schedules | Kept: classic ResNet and PCB recipes use them |
| Old OSNet, ResNet-50/IBN and PCB weights | Kept: `load_torchreid` |
| Repeated augmentation (`k_tfm`), `GPU-Re-Ranking/` | Removed |
| Old config files and import paths | Removed |

## Implementation steps

Each step is one reviewable change that keeps tests passing. New code sits beside the old until step 7, when `scripts/`, `configs/`, yacs, `projects/` and the two loss-specific engines go away.

| # | Step | Accepted when |
|---|---|---|
| 1 | Registries, plugin loading, config, `Preprocess`, output types, `ReIDModel` | A separately installed test plugin works; misspelt keys fail |
| 2 | Heads, OSNet and ResNet | Every head runs on every OSNet width; same fields in train and eval; PCB and ResNet outputs match today's in train and eval |
| 3 | Checkpoints and `load_torchreid` | embeddings identical to today's for every kept model, including ReID-trained checkpoints; save and load is exact; fine-tuning accepts a new identity count |
| 4 | timm adapter | All four families pass at 256x128 and a square size with all heads; real weights load; Swin and Hiera are rejected |
| 5 | Datasets, transforms, losses, optimiser, `Trainer`, `Evaluator` | Per-layer rates checked; OSNet, ResNet-50 and PCB metrics match today's; a per-source protocol works on toy data; a resumed run matches an uninterrupted one; time spent waiting for data is logged |
| 6 | Command line | Installed wheel, outside the repo, trains, resumes, evaluates, extracts and benchmarks |
| 7 | Move `FeatureExtractor`, tools and docs; delete the old path | No yacs or old engine left; full suite passes |
| 8 | Market1501 and MSMT17 recipes, including classic ResNet-50 and PCB; compare Apache backbones | One command reproduces each result; accuracy and speed reported together; default backbone confirmed |
| 9 | VeRi-776, WildlifeReID-10k and cross-dataset results | Protocols and licences checked against their sources; published as in step 8 |

CLIP-ReID and an FM-ReID-style head follow, as examples of adding methods.

## Left out on purpose

- **Video, DukeMTMC and text encoders** are not in v1.0.
- **Multi-GPU:** `DataParallel` goes. The trainer calls only `model(images)` and computes losses outside it, as PyTorch's distributed wrapper needs. Samplers will need a distributed version. Heads that ignore `pooled` leave some backbone weights unused, so the wrapper will need `find_unused_parameters=True`.
- **MLflow:** metrics go through one `log(step, values)` method, with TensorBoard first.
- **Registries for optimisers and samplers:** none until there is a real need. PyTorch's optimisers and the four built-in samplers are chosen by name.
