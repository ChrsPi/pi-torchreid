# Training

A run is described by one YAML file. This trains with it:

```bash
pi-torchreid train --config my.yaml
```

## Recipes

A recipe is a config that comes with the library. `--config` takes its name instead of a file:

| Recipe | Model | Losses |
|---|---|---|
| `market1501_pe_core_s16` | PE-Core ViT-S/16 with a BNNeck head | cross-entropy and triplet |
| `market1501_resnet50` | ResNet-50, as in torchreid | cross-entropy |
| `market1501_osnet_x1_0` | OSNet x1.0, as in torchreid | cross-entropy |
| `market1501_pcb_p6` | PCB with 6 parts | cross-entropy |

They are starting points. They are not tuned yet, so we state no accuracy for them. Each [file](https://github.com/ChrsPi/pi-torchreid/tree/main/pi_torchreid/recipes) names the source of its settings. To write your own config, copy one and change it.

## Change settings on the command line

Add `key=value` pairs after the options. A dot leads into a section, and a number picks an item of a list:

```bash
pi-torchreid train --config market1501_pe_core_s16 --run-dir runs/slower \
  optim.lr=1e-4 losses.1.margin=0.5 "data.train=[market1501, msmt17]"
```

- Put a list or mapping in quotes, or write it without spaces.
- A misspelt key or a wrong value is an error that names it.
- The items of a list can only be changed one by one if the list is in the file.

## The config, section by section

Every key has a default. A section or key that you leave out keeps it. The [API reference](api/config.md) lists all keys.

### model

```yaml
model:
  init: pretrained        # or random, or a model.safetensors to fine-tune
  input_size: [256, 128]  # height, width; without it, the native size of the backbone
  backbone: {name: timm, model: vit_pe_core_small_patch16_384.fb}
  head: {name: bnneck}
```

Any backbone works with any head. [Models](models.md) lists them and their options.

Set `input_size` to the shape of your images: `[256, 128]` suits people, and a square suits objects without a typical shape. The images are resized to it as a whole; nothing is cut off.

### losses

```yaml
losses:
  - {name: cross_entropy, label_smoothing: 0.1}
  - {name: triplet, margin: 0.3, weight: 1.0}
```

The training minimises the sum of all losses, each times its `weight`, which is 1 unless you set it.

- `cross_entropy` teaches the model to name the individuals of the training set.
- `triplet` pulls images of one individual together and pushes others away. It needs the `identity` sampler. `margin: null` uses the soft margin.

A model with several classifiers or features, such as PCB, has several *streams*. A loss averages over them. The option `streams` gives them weights, as in `streams: {"part_*": 0.5}`.

### data

```yaml
data:
  root: reid-data
  train: [market1501, {name: cuhk03, labeled: true}]
  test: [market1501]
  sampler: {name: identity, images_per_id: 4}
  transforms:
    - {name: RandomHorizontalFlip}
    - {name: random_erase, p: 0.5}
  workers: 8
```

`train` and `test` are lists of [datasets](datasets.md), by name or with options. Several training datasets are joined, and their individuals count as different ones. `all_images: true` also trains on the query and gallery images of a dataset, which you then cannot test on.

`sampler` decides which images form a batch:

| Sampler | A batch holds | Option |
|---|---|---|
| `identity` (default) | several images of each individual, for the triplet loss | `images_per_id: 4` |
| `random` | random images | |
| `domain` | equally many images of some cameras | `cameras_per_batch` |
| `dataset` | equally many images of some datasets | `datasets_per_batch` |

`transforms` are applied to training images in the order you give. Without the key there are none. A name is one of our own or any class of [`torchvision.transforms.v2`](https://docs.pytorch.org/vision/stable/transforms.html), such as `RandomHorizontalFlip` or `ColorJitter`:

| Transform | What it does |
|---|---|
| `random_crop` | enlarges the image and cuts out a random part of the original size |
| `random_erase` | covers a random rectangle with one colour |
| `random_patch` | pastes a piece of an earlier image. Runs with it cannot be repeated exactly |

The others in `pi-torchreid list transforms` degrade an image in a fixed way. They are meant for [robustness tests](evaluation.md#test-robustness).

### optim

```yaml
optim: {name: AdamW, lr: 3.0e-4, backbone_lr: 3.0e-5, weight_decay: 0.05}
```

`name` is an optimiser of [`torch.optim`](https://docs.pytorch.org/docs/stable/optim.html). Other keys, such as `momentum`, go to it.

- `lr` is the learning rate of the head and `backbone_lr` that of the backbone. Without `backbone_lr`, a CNN uses `lr` and a vision transformer a tenth of it. At the full rate, the results of a transformer depended strongly on the random seed in [our tests](design/core-api.md#optimiser).
- `layer_decay: 0.75` gives each earlier layer of a timm backbone a lower rate.
- Biases and normalisation weights get no weight decay.

### train

```yaml
train:
  epochs: 60
  batch_size: 64
  warmup_epochs: 5
  schedule: {name: cosine}   # or {name: step, milestones: [40], gamma: 0.1}
  freeze_backbone_epochs: 0  # train only the head at first
  precision: bf16            # or fp16, or fp32
  compile: false
  seed: 1
```

The same config, seed and software give the same model again, bit for bit in our tests on a CPU and on one GPU. The number of workers makes no difference.

### eval

```yaml
eval: {metric: cosine, rerank: false, batch_size: 100, every: 0}
```

`every: 10` also evaluates after every tenth epoch. The model is always scored after the last one. [Evaluation](evaluation.md) explains the rest.

## What a run writes

The folder of a run is `runs/` and the name of the config, or what you give to `--run-dir`. A run never overwrites another one.

| File | Content |
|---|---|
| `model.safetensors` | the finished model, its preprocessing, config and results. It appears at the end, and is the file to use and share |
| `last.pt` | the state after the last finished epoch, for resuming |
| `config.yaml` | the config with every value filled in |
| `train.log` | the messages |
| `events.out.tfevents.*` | the curves, for TensorBoard |

```bash
tensorboard --logdir runs
```

The model is that of the last epoch. None is chosen by its score, because the scores come from the test images.

Share only `model.safetensors`. It leaves out the paths of your machine; the other files do not. To look into it:

```python
from pi_torchreid.checkpoint import read_header

header = read_header("model.safetensors")
print(header.config.model.backbone, header.preprocess, header.results)
```

## Resume a run

```bash
pi-torchreid train --resume runs/market1501_pe_core_s16/last.pt
```

The run continues after its last finished epoch, and ends with the same model as one that was never interrupted. After Ctrl-C, the library prints this command.

A resumed run takes its settings from the `config.yaml` in its folder. There you may change `data.root`, `data.workers`, `train.compile` and what is evaluated. Other changes are errors, because the model would then fit neither config.

## Fine-tune a model

Set `model.init` to a finished model, and use the backbone and options that it was trained with:

```bash
pi-torchreid train --config market1501_pe_core_s16 --run-dir runs/fine_tuned \
  model.init=model.safetensors "data.train=[msmt17]"
```

This is also how to train a finished model for longer. The new data can have another number of individuals. PE-Core and SigLIP 2 also need the input size of the finished model, because their position embeddings depend on it. Weights from torchreid must be [converted](coming-from-torchreid.md#convert-old-weights) first.

## Speed

Measure a config before a long run. This needs no dataset:

```bash
pi-torchreid benchmark --config market1501_pe_core_s16 train.batch_size=128
```

What matters most, with figures from [our measurements](models.md#speed):

1. **`model.input_size`.** The default backbone has a native size of 384x384. That is about five times slower than 256x128 and needs almost four times the memory.
2. **The backbone.** The small ones are about as fast as ResNet-50. The ViT-B models train two to three times slower.
3. **`data.workers`.** After each epoch, the log shows `data_wait`, the share of time in which training stood still because images were not ready. If it is above a few percent, raise `data.workers` towards the number of processor cores, or store smaller images.
4. **`train.compile: true`** made training steps 20 to 30% shorter for ResNet-50, PCB, OSNet x1.0 and a ViT-S. It delays the start by up to a minute, so it pays off in long runs.
5. **`train.precision: bf16`** is the default, and almost twice as fast as `fp32` for ResNet-50 and PE-Core ViT-S/16. Use `fp16` on a GPU that does not support it.

If the GPU runs out of memory, lower `train.batch_size` or `model.input_size`.

Training on several GPUs is not supported yet.

## From Python

Each command is a thin layer over a function:

```python
import pi_torchreid

if __name__ == "__main__":
    config = pi_torchreid.load_config("my.yaml", ["train.epochs=2"])
    results = pi_torchreid.train(config, "runs/my_run")
    print(results["market1501"]["mAP"])
```

Keep the line `if __name__ == "__main__":` in a script. Images are read by other processes, and on macOS, on Windows and with Python 3.14 each of them runs the file again up to that line. A notebook does not need it.

`pi_torchreid.resume("runs/my_run/last.pt")` continues a run. Mistakes in the config raise an error before anything is written.
