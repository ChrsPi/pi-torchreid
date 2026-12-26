# Pi-Torchreid

[![CI](https://github.com/ChrsPi/pi-torchreid/actions/workflows/ci.yml/badge.svg)](https://github.com/ChrsPi/pi-torchreid/actions/workflows/ci.yml)

Pi-Torchreid is a [PyTorch](https://pytorch.org/) library for object re-identification: finding images of the same person, vehicle or other object among many. It trains models that turn an image into an embedding, scores them on the usual datasets, and uses them from the command line or from Python.

It continues [Torchreid](https://github.com/KaiyangZhou/deep-person-reid) by Kaiyang Zhou and is developed independently of it.

- **Modern backbones.** Vision transformers and CNNs from [timm](https://github.com/huggingface/pytorch-image-models), such as PE-Core, SigLIP 2 and DINOv3, next to OSNet and ResNet-50. Every backbone works with every head.
- **Speed.** Mixed precision, normalisation on the GPU and `torch.compile` for training. The library measures [the speed of every config](docs/models.md#speed) and warns if reading images slows a training down.
- **Your own parts.** A package of yours can add [backbones, heads, losses and datasets](docs/extending.md) without changing the library.
- **Old weights still work.** [Converted Torchreid models](docs/coming-from-torchreid.md) give the same embeddings as before. Old configs and Python code do not work any more.

**[Documentation](https://chrspi.github.io/pi-torchreid/)** · [Getting started](docs/getting-started.md) · [Datasets](docs/datasets.md) · [Coming from Torchreid](docs/coming-from-torchreid.md) · [Changelog](CHANGELOG.md)

## Install

With [uv](https://docs.astral.sh/uv/), which also installs Python if needed:

```bash
git clone https://github.com/ChrsPi/pi-torchreid.git
cd pi-torchreid
uv sync --python 3.12
```

To use the library in your own project instead, with Python 3.11 or newer:

```bash
pip install "pi-torchreid @ git+https://github.com/ChrsPi/pi-torchreid"
```

## Train a first model

Most datasets must be [requested or downloaded by hand](docs/datasets.md). These commands draw a small one and train on it, which takes about ten seconds with a GPU after the pretrained backbone (94 MB) is downloaded:

```bash
uv run python docs/examples/toy_data.py toy-data
uv run pi-torchreid train --config market1501_pe_core_s16 --run-dir runs/toy \
  data.root=toy-data train.epochs=3 train.warmup_epochs=1
```

With the real Market-1501 in `reid-data/`:

```bash
uv run pi-torchreid train --config market1501_pe_core_s16
uv run pi-torchreid eval --weights runs/market1501_pe_core_s16/model.safetensors
```

`market1501_pe_core_s16` is one of four [recipes](docs/training.md#recipes). They are starting points that are not tuned yet: version 2.0.0 is still in development, and defaults can change until its release.

## Embed images

```python
from pathlib import Path

import pi_torchreid

extractor = pi_torchreid.FeatureExtractor("runs/toy/model.safetensors")
images = sorted(Path("toy-data/market1501/Market-1501-v15.09.15/query").glob("*.jpg"))
embeddings = extractor(images)  # one row per image
```

It also takes PIL images and NumPy arrays, such as the crops of a video frame. For real images of people, [convert a published model](docs/getting-started.md#with-a-model-that-knows-people).

## What is included

| | |
|---|---|
| [Backbones](docs/models.md#backbones) | timm models (PE-Core, SigLIP 2, DINOv3, ConvNeXt and others), OSNet, OSNet-IBN, OSNet-AIN, ResNet-50, ResNet-50-IBN |
| [Heads](docs/models.md#heads) | BNNeck, linear, PCB |
| [Losses](docs/training.md#losses) | cross-entropy with label smoothing, triplet with hard mining, any weighted sum |
| [Vehicles, buildings and more](docs/datasets.md#vehicles-buildings-and-other-objects) | Amazon Berkeley Objects (products), VRIC and VeRi-CARLA (vehicles), University-1652 (buildings) |
| [Person datasets](docs/datasets.md#person-datasets) | RandPerson, Market-1501, MSMT17, CUHK01, CUHK02, CUHK03, CUHK-SYSU, GRID, PRID 2011, SenseReID, VIPeR, i-LIDS |
| [Evaluation](docs/evaluation.md) | CMC, mAP and mINP, cross-dataset tests, re-ranking, robustness tests, pictures of results |
| [Use](docs/using-a-model.md) | Python, command line, ONNX |

Training on several GPUs and video re-identification are not supported.

## Help and contributing

Ask questions and report bugs in the [issues](https://github.com/ChrsPi/pi-torchreid/issues). [Contributing](docs/contributing.md) explains how to run the tests and what a pull request needs. The [design](docs/design/core-api.md) explains how the library works and what comes next.

## Credit and licence

This library builds on [Torchreid](https://github.com/KaiyangZhou/deep-person-reid) by Kaiyang Zhou and its contributors. OSNet and its published weights come from there. The code has the [MIT licence](LICENSE). Pretrained weights and datasets have [terms of their own](docs/models.md#licences).

## Citation

If you use this code or the models in your research, please give credit to the following papers:

```bibtex
@article{torchreid,
  title={Torchreid: A Library for Deep Learning Person Re-Identification in Pytorch},
  author={Zhou, Kaiyang and Xiang, Tao},
  journal={arXiv preprint arXiv:1910.10093},
  year={2019}
}

@inproceedings{zhou2019osnet,
  title={Omni-Scale Feature Learning for Person Re-Identification},
  author={Zhou, Kaiyang and Yang, Yongxin and Cavallaro, Andrea and Xiang, Tao},
  booktitle={ICCV},
  year={2019}
}

@article{zhou2021osnet,
  title={Learning Generalisable Omni-Scale Representations for Person Re-Identification},
  author={Zhou, Kaiyang and Yang, Yongxin and Cavallaro, Andrea and Xiang, Tao},
  journal={TPAMI},
  year={2021}
}
```
