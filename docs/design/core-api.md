# Core API design

Status: approved. Steps 1 to 7 of the [implementation](#implementation-steps) are done. The version is 2.0.0b1 until all steps are.

## The design in brief

- A model is a **backbone** plus a **head**. **Losses** are separate and never change what the model returns.
- `forward` always returns the same typed object, in train and eval mode. `embed` returns only the embedding, and is what evaluation and extraction use.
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
| `projects/` | Deleted; git history keeps it |
| ResNet variants | ResNet-50 only: plain, `fc512`, IBN-a and IBN-b |
| `k_tfm` and `GPU-Re-Ranking/` | Deleted |
| RMSprop, RAdam, step schedules, domain and dataset samplers | Kept |
| Datasets for tuning and comparing | VRIC (vehicles) and Amazon Berkeley Objects (products), because everybody can get them and they tell models apart. A drone dataset of buildings is to follow. RandPerson is the one for people, but too easy for tuning. Market-1501 has no official source any more, MSMT17 and VeRi-776 come only on request, and the archive of WildlifeReID-10k could not be downloaded in December 2026 |
| Version number | 2.0.0 for the first release, because this library continues torchreid 1.4.0, but programs written for that do not run on it. 2.0.0b1 until then |
| Licence of published weights | Open, to settle before 2.0.0 |

## Speed

Measured on one RTX 4070 Ti SUPER with the finished trainer: batch 64, bf16, random weights. Training is the trainer's whole step (cross-entropy and triplet loss, AdamW) on a batch that is already on the GPU, and inference is `embed`. Each figure is the median of three timings; the GPU also drove a display, and a second run on a busier machine differed by up to 13%, and by 25% for DINOv3 ViT-B/16.

| Model | Input | Parameters (M) | Training img/s | Training memory (GB) | Inference img/s |
|---|---|---|---|---|---|
| `osnet_x1_0` | 256x128 | 2.6 | 1390 | 2.7 | 5200 |
| `resnet50` | 256x128 | 25.0 | 1570 | 2.3 | 5360 |
| `pcb_p6` | 256x128 | 25.2 | 1220 | 2.6 | 4270 |
| PE-Core ViT-S/16 | 256x128 | 23.7 | 1430 | 2.2 | 5200 |
| **PE-Core ViT-S/16, the default** | **384x384** | 23.7 | 300 | 8.1 | 900 |
| DINOv3 ViT-S/16 | 256x128 | 21.9 | 1360 | 2.3 | 4770 |
| DINOv3 ConvNeXt-T | 256x128 | 28.4 | 1300 | 3.2 | 4260 |
| SigLIP2 ViT-B/16 | 256x128 | 93.4 | 680 | 4.6 | 2360 |
| DINOv3 ConvNeXt-S | 256x128 | 50.0 | 830 | 5.1 | 2680 |
| DINOv3 ViT-B/16 | 256x128 | 86.2 | 550 | 5.3 | 1770 |

- **Set `input_size`.** Without it a backbone uses its native size, which for the default one is 384x384: about five times slower than 256x128, with almost four times the memory. That suits square objects; for people, use `[256, 128]`.
- **Whole epochs** with 8 workers ran at 1500 to 1570 images/s for `resnet50`, 1240 to 1330 for `osnet_x1_0` and 1180 to 1200 for `pcb_p6` (cross-entropy loss). Training stood still for 1 to 3% of the time, waiting for data.
- **Small backbones come first.** PE-Core Small is about as fast as ResNet-50. The ViT-B models are roughly 2 to 3 times slower to train.
- **Every results table** lists training time to the final result, training and inference throughput, memory, and embedding size. Embedding size drives search cost: `pcb_p6` gives 12,288 numbers per image, a ViT-S gives 384.
- **Extraction and evaluation skip the classifiers.** `forward` also computes logits in eval mode, so that its output always has the same fields. For PCB, `ReIDModel.embed` is about 8% faster than `forward` on single images and 1% on batches of 64. For heads with one classifier there is no measurable difference.
- **`pi-torchreid benchmark`** produces the model figures for any config, including external plugins. It measures as described above the table, so for example the `pcb_p6` row is `benchmark --config market1501_pe_core_s16 "model.backbone={name: resnet50, last_stride: 1}" "model.head={name: pcb}"`. Memory is what tensors took at most, in units of 10^9 bytes. The speeds need a GPU that does nothing else.
- **Data loading is part of speed.** The trainer logs the share of time spent waiting for data, because decoding images can easily take longer than a small model's training step. Only time in which the GPU stood still counts, so it is a low estimate: a slow loader costs a small model up to about 0.1 more than the share says.
- **Memory format:** a backbone can set `channels_last = True`, and training, evaluation and extraction then use that format on a GPU. ResNet-50 and `osnet_x1_0` do, for training steps that are 15 to 20% shorter. Narrow OSNets get slower, and ViTs do not change. All three must do the same, because a GPU rounds differently in each format: only then does `eval` repeat the results of the run exactly.
- `train.compile: true` turns on `torch.compile` for training steps. It made them 20 to 30% shorter for ResNet-50, PCB, `osnet_x1_0` and a ViT-S. It is off by default because it delays the start by up to a minute, and again when a frozen backbone starts to learn. Evaluation always runs the uncompiled model, and saved files are the same.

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

    def embed(self, images) -> Tensor:        # exactly forward(images).embedding
        ...
```

A head may define `embed(features: BackboneOutput) -> Tensor` to skip its classifiers, as all built-in heads do. Without it, `embed` runs `forward` and returns the embedding, so other heads need nothing. A subclass that replaces only `forward` does not use the `embed` it inherits. In train mode dropout applies to both, so they agree for the same random state.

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
| Trainer | `(config, run_dir, *, state, device)`; `state` is `None` in a new run | `run() -> results`; may still change |

- **Backbone:** `input_size` is `(height, width)`, or `None` for the native size. The base class supplies `param_groups(lr, weight_decay, layer_decay)`; override it to support `layer_decay`, which otherwise raises an error.
- **Batch:** a dataclass with `images`, `pids`, `camids`, `dsetids` (tensors) and `paths`. In training, pids run from 0 to `num_classes - 1` over all datasets, and no two datasets share a pid, camid or dsetid.
- **Losses hold no learnable weights.** Classifiers, class centres and prompts belong in the head, so they are always saved and optimised. What a loss keeps between steps without learning it, such as running centres or a memory bank, goes in buffers, which `last.pt` saves.
- **Transform:** receives and returns an RGB `uint8` tensor `[3, H, W]`, already at the model's input size. Normalisation follows. Any torchvision v2 class name also works without registration. Random numbers come from the global generators, which are seeded for each image.
- **Dataset:** labels are any whole numbers, and are renumbered for training. The same pid means the same individual in `train`, `query` and `gallery`, so a dataset whose parts are numbered separately adds an offset. `junk_pids` are never trained on; `train_only` marks a dataset without a test set. Building a dataset twice must give the same lists, because it is built separately for training, testing and resuming, so a random split uses a generator of its own with a fixed seed. As a safeguard, the library seeds the global generators for each construction. ABO, RandPerson, University-1652 and VRIC are downloaded if they are missing; any other missing dataset is an error that says which files are expected where.
- **Training and test data:** a query image that is also trained on is an error, for example with `all_images` or different splits. The gallery may hold training images, because closed-set protocols search them. An image in two training datasets is an error too. Two variants of one dataset, such as CUHK03 detected and labelled, count as different individuals.

**Datasets own their scoring.** The base class has one method to override:

```python
def evaluate(self, query, gallery, distance) -> dict[str, float]
```

`query` and `gallery` are `EmbeddingSet`s: embeddings plus all three labels, as CPU tensors in the order of the dataset's lists. A slice, mask or list of positions gives a subset, as in `query[query.dsetids == 2]`. `distance(query, gallery)` applies the configured metric and re-ranking to two such sets, and returns a matrix. The default returns CMC and mAP as shares from 0 to 1 (`mAP`, `rank1`, `rank5`, `rank10`, `rank20`, `mINP`), skipping same-camera matches unless the dataset sets `ignore_same_camera = False`. At equal distances wrong matches rank first, so a model that gives every image the same embedding scores near 0. CUHK03 overrides the method for its classic split. A dataset such as WildlifeReID-10k would do so too: its closed-set protocol averages accuracy over source datasets (`dsetid`) and individuals, and searches the training images: its `gallery` is its `train` list.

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

PCB becomes a head over `patches`, so it works with any backbone. Classic PCB is `resnet50` with `last_stride: 1` plus this head, and matches torchreid's PCB in training as well as evaluation. It ships as a maintained recipe.

The trainer adds up a weighted list of losses and logs each. By default, `cross_entropy` and `triplet` average over all streams. A method with unequal streams sets group weights:

```yaml
- {name: triplet, margin: 0.3, streams: {global: 1.0, "part_*": 0.5}}
```

Each pattern is averaged, then weighted. A pattern that matches nothing is an error. Losses of other packages get the same option from `pi_torchreid.losses.over_streams`. `margin: null` gives the triplet loss its soft margin. A first batch that shows a single individual is an error of the triplet loss; a later one gives NaN, which stops the run, because checking each batch would make the GPU wait.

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
  sampler: {name: identity, images_per_id: 4}   # or random, domain (cameras_per_batch), dataset (datasets_per_batch)
  transforms: [{name: RandomHorizontalFlip}, {name: random_erase, p: 0.5}]
  workers: 8                    # processes that read images
optim:
  {name: AdamW, lr: 3.0e-4, backbone_lr: 3.0e-5, weight_decay: 0.05}   # also layer_decay, for ViTs
train: {trainer: standard, epochs: 60, batch_size: 64, warmup_epochs: 5, precision: bf16, seed: 1}
eval: {metric: cosine, batch_size: 100, every: 0}   # every: epochs between evaluations; 0 is only at the end
```

Learning rates are untuned. For a component, keys other than `name` (and a loss's `weight`) go to its constructor, which rejects unknown ones. Our loader must read `3e-4` as a number; PyYAML treats it as text. It also rejects repeated keys, of which PyYAML keeps only the last.

Options must be plain JSON values, because checkpoints store the config as JSON: infinities, dates and mapping keys that are not text are errors, and tuples become lists. An override can change part of a section the file leaves out, but not an item of a default list: `losses.1.margin=0.5` needs `losses` in the file.

**Fine-tuning from a file:** every backbone tensor must match, which for SigLIP2 and PE-Core includes the input size. Head tensors load where name and shape match, so a different number of identities gets a new classifier. Skipped tensors are logged. The model takes mean, std and interpolation from the file, and keeps its own input size. Convert old torchreid files first.

## Command line

```bash
pi-torchreid train   --config market1501_pe_core_s16 data.root=/data
pi-torchreid train   --resume runs/my_run/last.pt
pi-torchreid eval    --weights model.safetensors data.root=/data 'data.test=[msmt17]'
pi-torchreid extract --weights model.safetensors --images crops/ --out features.npz
pi-torchreid export  --weights model.safetensors --out model.onnx
pi-torchreid convert old_pcb.pth --arch pcb_p6 --out model.safetensors
pi-torchreid benchmark --config market1501_pe_core_s16
pi-torchreid list    heads
```

`--config` takes a file or the name of a recipe shipped in the package, as `load_config` does. `eval`, `extract` and `--resume` rebuild the model from the file and never download pretrained weights. `python -m pi_torchreid` is the same command. Each one is a thin wrapper over a Python function:

| Command | Function | Printed to stdout |
|---|---|---|
| `train` | `train`, `resume` | results, as one line of JSON |
| `eval` | `evaluate` | results, as one line of JSON |
| `extract` | `extract` | nothing; the file holds everything |
| `export` | `export_onnx` | nothing |
| `convert` | `legacy.convert_torchreid` | nothing |
| `benchmark` | `benchmark` | the figures, as one line of JSON |
| `list` | `Registry.names`, `config.recipe_names` | one name per line |

- **Recipes** are YAML files in `pi_torchreid/recipes/`: `market1501_pe_core_s16`, `market1501_resnet50`, `market1501_pcb_p6` and `market1501_osnet_x1_0`. They are starting points until step 8 tunes them, and each names the source of its settings.
- **The folder of a run** is `runs/<config name>`, or `--run-dir`. A resumed run stays in its folder and takes its settings from there, so `--resume` accepts no overrides.
- **A shared file does not keep `data.root`,** so `eval` needs it unless the datasets are in `reid-data`.
- **An override that would change nothing is an error.** `eval` accepts `data.root`, `data.test`, `data.eval_transforms`, `data.workers`, `eval.metric`, `eval.rerank`, `eval.batch_size` and `train.seed`, which seeds random `eval_transforms`. `benchmark` accepts `model` except `init`, `losses`, `optim` except `lr` and `backbone_lr`, and `train.batch_size`, `train.precision`, `train.compile` and `train.trainer`.
- **`extract`** searches a folder and its subfolders for images, and writes an `.npz` that NumPy reads without pickle: `embeddings` (float32), `paths` relative to the folder, by which the rows are sorted, and `metric`, the distance to compare them with. It calculates in fp32 unless `--precision` says otherwise. The name must end in `.npz`, so that a slip cannot replace the model.
- **`export`** writes one ONNX file that takes `uint8` RGB images `[B, 3, H, W]` of the model's size, for any `B`, and returns embeddings. Normalisation is inside, so nobody can get it wrong. The metadata holds `size`, `interpolation` and `metric`. It needs the `export` extra and PyTorch 2.8: older exporters fail for many of the models. OpenVINO reads ONNX itself.
- **`benchmark`** needs no dataset. It times the trainer's own `training_step`, and `embed`, on random images, and takes less than a minute for the models above.
- **Messages** go to stderr. Those of a training run also go to `train.log` in its folder, from the moment the run starts: until then a mistake in the config leaves no file. A few show only in the first batch, such as a `streams` pattern that fits nothing. Only the command line sets up logging; importing the library does not.
- **Mistakes** give a message without a traceback and exit code 1, or 2 for wrong arguments. A missing file always counts as one. Another error does if its type stands for wrong input, and a `raise` statement in this library gave its message, or in a component that refused its options while it was built. All else is a defect and keeps its traceback, such as a layer that gets a wrong shape, or Python's own `TypeError` for `None + 1`.
- **Ctrl-C** ends a run with exit code 130 and prints the command that continues it after the last finished epoch. In the first two seconds, while Python imports the library, it still shows a traceback.

## Preprocessing

The backbone creates `Preprocess(size, mean, std, interpolation)`. Training, evaluation and extraction all use it, and nothing else defines image size or normalisation. This removes the 256x128 assumption.

A worker process decodes and resizes an image and applies the transforms, all in `uint8`. The batch is normalised on the device.

We resize the whole crop and ignore timm's `crop_pct`, since trimming an already tight crop loses information.

**`FeatureExtractor`** is the same for programs, such as trackers that embed the crops of each video frame:

```python
extractor = pi_torchreid.FeatureExtractor("model.safetensors")   # or a ReIDModel
embeddings = extractor([frame[y1:y2, x1:x2] for x1, y1, x2, y2 in boxes])   # float32 [N, D], on the CPU
```

It takes one image or a list, as paths, PIL images or `uint8` RGB arrays `[H, W, 3]`, or a `uint8` RGB batch `[B, 3, H, W]` that already has the model's size. Embeddings equal those of evaluation.

## Training and evaluation

```python
results = pi_torchreid.train(config, "runs/my_run")      # dataset -> metric -> value
results = pi_torchreid.resume("runs/my_run/last.pt")
results = pi_torchreid.evaluate(model, config)           # the datasets in data.test
```

A run's folder holds `config.yaml` (every value filled in), `last.pt` (written after each epoch), TensorBoard events, `train.log` if the command line started it, and at the end `model.safetensors` with the results. The model is that of the last epoch. None is chosen by its results, because those come from the test sets. An existing run is never overwritten, and two processes cannot train in one folder: the first locks the file `.lock` in it, and the system ends that lock however the process ends. Nor does a resumed run replace a `last.pt` that became newer while it was starting. Windows and some network drives have no such lock.

- **Repeatable:** which images form a batch, and how each is transformed, depend only on the seed, the epoch and the position in the epoch. They do not depend on the number of workers. A resumed run therefore matches an uninterrupted one, bit for bit in our tests on a CPU and on one GPU. While training, the trainer makes cuDNN use deterministic algorithms, which fp32 needs for this and which cost no measurable speed. `random_patch` is the exception, because each worker collects patches from the images it has seen.
- **Mistakes come first:** the trainer builds everything before it writes a file or trains a step, including the test datasets and `eval_transforms`. It tries the transforms on a blank image, and checks that re-ranking fits in memory.
- **Resuming** takes the settings from the run's `config.yaml`. There, `data.root`, `data.workers`, `train.compile` and everything about evaluation may be edited. Any other change is an error, because the result would belong to neither config. So are other training images: `last.pt` holds a code for their names, labels and order. To train longer, start a new run with `model.init` set to the finished `model.safetensors`.
- **Freezing:** `freeze_backbone_epochs` leaves the backbone's weights and batch-norm statistics as they are. When it starts to learn, it gets a warmup of its own, because by then the head's may be over.
- **A loss that is not finite stops the run** before weights change, and weights that are not finite are never saved to `last.pt`. The check does not make the GPU wait. Only `fp16` does, because it reads the loss scale at each step.
- **Another trainer** can subclass `Trainer` and replace single steps, such as `start_epoch`, `compute_losses` or `log`. `benchmark` replaces `load_data` and `build_loader`, to time the rest without a dataset.
- **Loss precision:** the model runs under autocast; losses run outside it and get float32 values.
- **Evaluation runs in full precision** and leaves the training state untouched. It first gives back the GPU memory that PyTorch keeps for training steps, which it may need.
- **Files are replaced, never overwritten:** `config.yaml`, `last.pt` and `model.safetensors` each appear only once complete, so a full disk or a killed process leaves the previous one.
- **Metrics** are logged against finished epochs, including images per second and the share of time spent waiting for data.

## Optimiser

- `optim.name` is any `torch.optim` class whose step needs no closure, and extra keys go to its constructor. `RAdam` sets `decoupled_weight_decay=True`, which matches torchreid's own version.
- The head uses `lr`; the backbone uses `backbone_lr`, reduced for earlier layers by `layer_decay`. Without `backbone_lr`, a CNN uses `lr` and a ViT a tenth of it: a backbone states this as `relative_lr`. See below.
- `backbone_lr: 0` keeps the backbone's weights, but its batch-norm statistics still follow the images. `freeze_backbone_epochs` stops both.
- Biases, normalisation weights, and position and class tokens get no weight decay. In torchreid they did.
- Warmup and cosine or step decay scale all groups together, except for the warmup of a backbone that was frozen. The factor is set at every step and is a plain function of the progress of the run, so there is no scheduler to save.
- Triplet distances stay in float32 under mixed precision.

**Why ViTs learn at a tenth of the rate.** mAP after 3 epochs on 100 VeRi-CARLA vehicles, pretrained backbone, `lr: 3.0e-4`, 256x128, bf16, seeds 1, 2 and 3:

| Backbone | At `lr` | At a tenth |
|---|---|---|
| PE-Core ViT-S/16 | 0.844, 0.680, 0.378 | 0.940, 0.924, 0.938 |
| `resnet50` | 0.878, 0.868, 0.859 | 0.662, 0.658, 0.652 |
| `osnet_x1_0` | 0.759, 0.765, 0.762 | 0.409, 0.410, 0.413 |

At the full rate the ViT depends on the seed; one seed was still 0.11 behind another after 12 epochs. With `layer_decay: 0.75` as well, it reached 0.878, 0.874 and 0.879, so that stays off by default. These runs are short and on one small dataset; step 8 tunes the recipes. Other ViTs were not tried.

**A trap to avoid:** timm's layer grouping only attaches an `lr_scale` value, which PyTorch optimisers ignore. The adapter must multiply it into `lr`, and a test must cover this.

## Checkpoints

- **`model.safetensors`**, for sharing: weights plus a JSON header. It cannot run code when loaded, and loading is strict.
- **`last.pt`**, for resuming: model, optimiser, gradient scaler, buffers of the losses, epoch, random state, config and the code of the training images.

`model.safetensors` leaves out where things were on the machine that wrote it. `data.root` returns to its default, and `model.init` keeps only a file's name. In the rest of the config, which is not needed to rebuild the model, any text with a slash or backslash keeps only its last part. In the `model` section and in names, such as `timm/vit_small`, only what looks like a local path is shortened; a bare relative path there cannot be told from a name. A backbone or head must therefore not need a local file to be rebuilt. `last.pt` keeps all paths, because resuming needs them; it stays on the machine, like the rest of the run's folder.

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

**Old torchreid weights.** `load_torchreid(path, arch="pcb_p6")` returns a normal `ReIDModel`. It covers every model we keep: all OSNet variants, `resnet50`, `resnet50_fc512`, `resnet50_ibn_a`, `resnet50_ibn_b`, `pcb_p4` and `pcb_p6`. It loads nothing but weights, so a file cannot run code, moves `classifier.*` (and PCB's `conv5.*`) to the head and the rest to the backbone, and fails on any mismatch. For OSNet, a prototype loaded 13 files (nine ImageNet, four public MSMT17) with embeddings bit-identical to those of torchreid's code on a CPU. The implementation was bit-identical for all fifteen models, in eval and train mode, as long as both were in this repository. Since then, tests compare it with saved results of torchreid's models. No public PCB or IBN ResNet ReID files were found to try.

Old files record neither preprocessing nor metric. The loader and `convert` therefore accept input size, mean, std and metric. They default to torchreid's settings (256x128, ImageNet values, Euclidean) and print what was assumed.

## Features of torchreid: kept or removed

| Feature | Outcome |
|---|---|
| Freezing the backbone first (`fixbase_epoch`) | Kept: `train.freeze_backbone_epochs` |
| Training on all images (`combineall`) | Kept, per training dataset: `{name: msmt17, all_images: true}` |
| Re-ranking | Kept: `eval.rerank` |
| Test-time degradations | Kept: `data.eval_transforms`, using the same transforms |
| `random_crop` | Changed: it now cuts at a random place. The old one always cut the same central part of tall images |
| Ranked-result images | Kept as a Python function: `evaluation.save_ranked_images` |
| Activation maps | Kept as a Python function: `evaluation.save_activation_maps`. For backbones with a class token, it shows how similar each patch is to that. The old sum of squares marked the background there, for a PE-Core model trained on VeRi-CARLA |
| `FeatureExtractor` | Kept, rewritten: all preprocessing comes from the model |
| ONNX export | Kept: `pi-torchreid export`. OpenVINO and TFLite conversion needed abandoned packages and are removed |
| Downloading datasets | Only from Google Drive or over HTTPS: ABO, RandPerson, University-1652 and VRIC. Torchreid's other four used plain HTTP, where anybody on the way could send another file; an archive put in place by hand is still extracted |
| Adam/AMSGrad, SGD, RMSprop, RAdam | Kept: PyTorch's own optimisers, by name; our `radam.py` is deleted |
| Domain and dataset samplers | Kept: `data.sampler` |
| Step schedules | Kept: classic ResNet and PCB recipes use them |
| Old OSNet, ResNet-50/IBN and PCB weights | Kept: `load_torchreid` |
| Repeated augmentation (`k_tfm`), `GPU-Re-Ranking/`, `projects/` | Removed |
| Cython extension for ranking | Removed: scoring is fast without it, so the package needs no compiler |
| `tools/compute_mean_std.py`, `tools/parse_test_res.py` | Removed: the backbone states its preprocessing, and results are JSON |
| Old config files and import paths | Removed |

## Implementation steps

Each step is one reviewable change that keeps tests passing. Step 7 deleted torchreid's code, which had stayed beside the new one until then.

| # | Step | Accepted when |
|---|---|---|
| 1 | Registries, plugin loading, config, `Preprocess`, output types, `ReIDModel` | A separately installed test plugin works; misspelt keys fail |
| 2 | Heads, OSNet and ResNet | Every head runs on every OSNet width; same fields in train and eval; PCB and ResNet outputs match torchreid's in train and eval |
| 3 | Checkpoints and `load_torchreid` | embeddings identical to torchreid's for every kept model, including ReID-trained checkpoints; save and load is exact; fine-tuning accepts a new identity count |
| 4 | timm adapter | All four families pass at 256x128 and a square size with all heads; real weights load; Swin and Hiera are rejected |
| 5 | Datasets, transforms, losses, optimiser, `Trainer`, `evaluate` | Per-layer rates checked; OSNet, ResNet-50 and PCB metrics match torchreid's; a per-source protocol works on toy data; a resumed run matches an uninterrupted one; time spent waiting for data is logged |
| 6 | Command line | Installed wheel, outside the repo, trains, resumes, evaluates, extracts and benchmarks |
| 7 | Move `FeatureExtractor`, tools and docs, with a documentation site for GitHub Pages; delete the old path | No yacs or old engine left; the site builds without warnings; full suite passes |
| 8 | Add VRIC, Amazon Berkeley Objects and RandPerson; recipes tuned on the first two, including classic ResNet-50 and PCB; compare Apache backbones | Protocols and licences checked against their sources; settings chosen on validation data, never on the test (VRIC holds out training vehicles for that); one command reproduces each result; accuracy and speed reported together; default backbone confirmed |
| 9 | Cross-dataset results | Published as in step 8 |
| 10 | Release 2.0.0 | A last check of the whole library, with whatever it brings up; licence of published weights settled; Docker image tried |

CLIP-ReID and an FM-ReID-style head follow, as examples of adding methods.

## Left out on purpose

- **Video, DukeMTMC and text encoders** are not in 2.0.
- **Multi-GPU:** `DataParallel` is gone. The trainer calls only `model(images)` and computes losses outside it, as PyTorch's distributed wrapper needs. Samplers will need a distributed version. Heads that ignore `pooled` leave some backbone weights unused, so the wrapper will need `find_unused_parameters=True`.
- **MLflow:** metrics go through one `log(epoch, values)` method, with TensorBoard first.
- **Registries for optimisers and samplers:** none until there is a real need. PyTorch's optimisers and the four built-in samplers are chosen by name.
