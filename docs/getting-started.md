# Getting started

## Install

Pi-Torchreid needs Python 3.10 or newer and PyTorch 2.6 or newer. It is tested on Python 3.10, 3.11 and 3.12. It is not on PyPI, so install it from GitHub.

### In a clone

[uv](https://docs.astral.sh/uv/) installs the exact versions that the tests run with:

```bash
git clone https://github.com/ChrsPi/pi-torchreid.git
cd pi-torchreid
uv sync --python 3.12
```

Without `--python`, uv takes the newest Python that you have, which may be one that we do not test. Start commands with `uv run`, as in `uv run pi-torchreid list recipes`. The other pages leave out `uv run`.

On Linux with an x86-64 processor this installs PyTorch with CUDA, and a GPU only needs a recent NVIDIA driver. For other builds see the [PyTorch guide of uv](https://docs.astral.sh/uv/guides/integration/pytorch/).

### In your own project

```bash
uv add "pi-torchreid @ git+https://github.com/ChrsPi/pi-torchreid"       # with uv
pip install "pi-torchreid @ git+https://github.com/ChrsPi/pi-torchreid"  # with pip
```

This installs the newest dependencies that fit.

### Extras

| Extra | Needed for |
|---|---|
| `export` | [ONNX export](using-a-model.md#export-to-onnx). It needs PyTorch 2.8 or newer |
| `cuhk03` | reading the original CUHK03 file |
| `dev` | tests and linting |
| `docs` | building this documentation |

```bash
uv sync --extra export --extra cuhk03   # in a clone
pip install "pi-torchreid[export] @ git+https://github.com/ChrsPi/pi-torchreid"
```

### Check the installation

```bash
pi-torchreid benchmark --config market1501_pe_core_s16
```

This measures how fast the model trains and embeds on your machine. It uses random images and random weights, so it downloads nothing.

## Train a first model

Most datasets must be [requested or downloaded by hand](datasets.md). To try the library without one, draw a small one. [toy_data.py](https://github.com/ChrsPi/pi-torchreid/blob/main/docs/examples/toy_data.py) writes 384 images of 48 "people" in plain clothes, in the layout of Market-1501. In a clone:

```bash
python docs/examples/toy_data.py toy-data
pi-torchreid train --config market1501_pe_core_s16 --run-dir runs/toy \
  data.root=toy-data train.epochs=3 train.warmup_epochs=1
```

The first run downloads the pretrained backbone, which is 94 MB. After that, the command takes about ten seconds with a GPU, and half a minute on eight processor cores. The last line is the result:

```text
{"market1501": {"mAP": 0.94, "rank1": 0.94, "rank5": 1.0, "rank10": 1.0, "rank20": 1.0, "mINP": 0.93}}
```

The numbers will differ a little on your machine. They say nothing about real images.

`runs/toy/` now holds the model, `model.safetensors`, and what is needed to [resume the run](training.md#resume-a-run).

With the real Market-1501 in `reid-data/`, the command is shorter:

```bash
pi-torchreid train --config market1501_pe_core_s16
```

Continue with [Training](training.md), or with [a dataset of your own](datasets.md#a-dataset-of-your-own).

## Embed images

An embedding is a row of numbers that describes an image. Images of the same object should have similar embeddings.

```python
from pathlib import Path

import pi_torchreid

extractor = pi_torchreid.FeatureExtractor("runs/toy/model.safetensors")
images = sorted(Path("toy-data/market1501/Market-1501-v15.09.15/query").glob("*.jpg"))
embeddings = extractor(images)

print(embeddings.shape)  # torch.Size([32, 384])
print(extractor.metric)  # cosine: how to compare them
```

The extractor resizes and normalises images as the model needs it. [Using a model](using-a-model.md) shows how to compare embeddings, how to embed a whole folder, and how to export the model.

### With a model that knows people

The author of OSNet published models trained for person re-identification, under the MIT licence. This one was trained on MSMT17:

```bash
curl -L -o osnet_ain.pth https://huggingface.co/kaiyangzhou/osnet/resolve/main/osnet_ain_x1_0_msmt17_256x128_amsgrad_ep50_lr0.0015_coslr_b64_fb10_softmax_labsmth_flip_jitter.pth
pi-torchreid convert osnet_ain.pth --arch osnet_ain_x1_0 --metric cosine --out osnet_ain.safetensors
```

Give `osnet_ain.safetensors` to `FeatureExtractor`, together with images that are cropped to one person each. The [model zoo](model-zoo.md) lists more models.

## Docker

The [Dockerfile](https://github.com/ChrsPi/pi-torchreid/blob/main/Dockerfile) installs the locked dependencies with CUDA. It needs Docker with BuildKit and, for a GPU, the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

```bash
make build-image
make run                              # a shell with all GPUs
make run GPUS=                        # without a GPU
make run DATA_DIR=/path/to/reid-data  # datasets from another folder
```

`reid-data/`, `runs/` and the downloaded weights in `~/.cache` are shared with the host. `DATA_DIR`, `RUNS_DIR` and `CACHE_DIR` change where they are.
