# Changelog

What changed in Pi-Torchreid since it split off from [Torchreid](https://github.com/KaiyangZhou/deep-person-reid) 1.4.0 in January 2026, newest first. Earlier changes, and who contributed them, are in its release notes and in the git history. There has been no release since, and the version number is still Torchreid's, so entries are grouped by month.

## December 2026

The library was rewritten, as described in the [design](docs/design/core-api.md). Python programs, commands and configs written for the old code no longer work, but its weights do: `pi-torchreid convert` turns them into the new file format. [Coming from Torchreid](docs/coming-from-torchreid.md) lists what replaces what.

### Added

- **Any backbone with any head.** OSNet, ResNet-50 (also IBN) and [timm](https://github.com/huggingface/pytorch-image-models) backbones such as PE-Core, DINOv3, SigLIP2 and ConvNeXt, with linear, BNNeck and PCB heads.
- **Plugins:** other packages can add backbones, heads, losses, datasets, transforms and trainers.
- **Typed configs** in YAML, which reject misspelt keys and wrong values.
- **The `pi-torchreid` command** to train, resume, evaluate, extract embeddings, convert old checkpoints and measure speed, with four recipes for Market-1501 that are not tuned yet.
- **A trainer** for any weighted sum of losses, with mixed precision, `torch.compile` and warmup. An interrupted run that is resumed gives the same weights as an uninterrupted one, except with `random_patch`.
- **A new `FeatureExtractor`**, `pi_torchreid.FeatureExtractor`, for embedding images from within a program. It takes a `model.safetensors` and all preprocessing from it, and prepares 128 crops four times as fast as before.
- **`pi-torchreid export`** writes ONNX files that take `uint8` images and normalise them inside.
- **Activation maps** for CNNs and vision transformers, without OpenCV: `evaluation.save_activation_maps`.
- **`model.safetensors`** for sharing models. The file holds the config, preprocessing and results, leaves out local paths and cannot run code.
- **Faster training and evaluation:** images are normalised on the GPU, evaluation skips the classifiers, and scoring needs far less memory and no compiled extension.
- **New documentation** in [docs/](docs/index.md), which can also be built as a website. Tests run its examples.

### Changed

- Python 3.11 to 3.14 are supported. Python 3.10, which gets no security updates any more, is not.
- PyTorch 2.6 is the oldest supported version. The Docker image is built with uv.
- Weights of the models that were kept still load, also those trained for re-identification.
- Vision transformers learn at a tenth of the learning rate by default, biases and normalisation weights get no weight decay, `random_crop` cuts at a random place, and training on test queries is an error.
- No dataset is downloaded over plain HTTP any more, so Market-1501, VIPeR, GRID and i-LIDS must be put in place by hand.

### Removed

- All models except OSNet, OSNet-IBN, OSNet-AIN, ResNet-50, ResNet-50-IBN and PCB.
- Video re-identification.
- `scripts/main.py`, its YAML files and the `ImageDataManager` and `Engine` classes. The command, the recipes and `pi_torchreid.train` replace them. Interrupted runs of the old engines cannot be resumed.
- Training on several GPUs with `DataParallel`.
- Export to OpenVINO and TFLite, which needed abandoned packages. OpenVINO reads ONNX files itself.
- The Cython extension and re-ranking on the GPU (`GPU-Re-Ranking/`).
- `projects/` and `tools/`.
- Torchreid's documentation and its list of papers. The [model zoo](docs/model-zoo.md) stays, without the models that cannot be loaded any more.
- The dependencies yacs and OpenCV, and for the extras imageio, onnxsim and pandas.
- DukeMTMC, which its authors withdrew.

### Fixed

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
