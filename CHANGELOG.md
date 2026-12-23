# Changelog

What changed in Pi-Torchreid since it split off from [Torchreid](https://github.com/KaiyangZhou/deep-person-reid) 1.4.0 in January 2026, newest first. Earlier changes, and who contributed them, are in its release notes and in the git history. There has been no release since, and the version number is still Torchreid's, so entries are grouped by month.

## December 2026

A new core, described in the [design](docs/design/core-api.md). It stands beside the old code, which it will replace.

### Added

- **Any backbone with any head.** OSNet, ResNet-50 (also IBN) and [timm](https://github.com/huggingface/pytorch-image-models) backbones such as PE-Core, DINOv3, SigLIP2 and ConvNeXt, with linear, BNNeck and PCB heads.
- **Plugins:** other packages can add backbones, heads, losses, datasets, transforms and trainers.
- **Typed configs** in YAML, which reject misspelt keys and wrong values.
- **The `pi-torchreid` command** to train, resume, evaluate, extract embeddings, convert old checkpoints and measure speed, with four recipes for Market-1501 that are not tuned yet.
- **A trainer** for any weighted sum of losses, with mixed precision, `torch.compile` and warmup. An interrupted run that is resumed gives the same weights as an uninterrupted one, except with `random_patch`.
- **`model.safetensors`** for sharing models. The file holds the config, preprocessing and results, leaves out local paths and cannot run code.
- **Faster training and evaluation:** images are normalised on the GPU, evaluation skips the classifiers, and scoring is fast without the Cython extension and needs far less memory.
- Mixed precision (`train.precision`) in the old engines too.

### Changed

- PyTorch 2.6 is the oldest supported version. The Docker image is built with uv.
- Weights of the models that were kept still load, also those trained for re-identification.
- In the new core, vision transformers learn at a tenth of the learning rate by default, biases and normalisation weights get no weight decay, `random_crop` cuts at a random place, and training on test queries is an error.
- The new core downloads no dataset over plain HTTP. Market-1501, VIPeR, GRID and i-LIDS must be put in place by hand there.

### Removed

- All models except OSNet, OSNet-IBN, OSNet-AIN, ResNet-50, ResNet-50-IBN and PCB.
- Video re-identification.
- DukeMTMC, which its authors withdrew.

### Fixed

- Reloading and resuming checkpoints of the old engines.
- Download and extraction of University-1652.

## March 2026

- The package is now called `pi_torchreid`.
- Augmentation is built on torchvision's v2 transforms, and any of them can be used by its name.
- Added the VeRi-CARLA dataset.
- `FeatureExtractor` can use the same preprocessing as evaluation.
- The Cython extension is optional.

## January 2026

- Support for NumPy 2, current PyTorch and Python 3.10 or higher.
- Installation with uv, and linting and formatting with ruff.
- A test suite, run on every pull request together with the linter.
- Logging instead of printing, and type hints in the public API.
