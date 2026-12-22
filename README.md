# Pi-Torchreid

Pi-Torchreid is a general object re-identification library for [PyTorch](https://pytorch.org/), released under the MIT license. It continues [Torchreid](https://github.com/KaiyangZhou/deep-person-reid) by Kaiyang Zhou, the library behind [Omni-Scale Feature Learning for Person Re-Identification (ICCV'19)](https://arxiv.org/abs/1905.00953), and is developed independently of it. Most of the bundled datasets and pretrained weights are for person re-ID.

It is not a drop-in replacement for Torchreid: the package is called `pi_torchreid`, and old APIs and configs may change. Existing Torchreid OSNet weights still load.

Features:

- end-to-end training and evaluation (CMC and mAP), with softmax and triplet loss
- training on several datasets at once and cross-dataset evaluation
- OSNet, OSNet-IBN, OSNet-AIN, ResNet-50, ResNet-50-IBN and PCB models, with ImageNet weights
- augmentation built on torchvision transforms v2
- a feature extractor for inference that reuses the evaluation preprocessing
- multi-GPU training with `torch.nn.DataParallel`
- TensorBoard logging, ranked-result and activation-map visualization
- registration of your own datasets

A new core is being built. It can already be used from Python, but not yet from the training script:

- [timm](https://github.com/huggingface/pytorch-image-models) backbones, including vision transformers, with any head
- plugins from other packages, checked configs and safe model files

See the [design](docs/design/core-api.md) for how it works and what is still missing.

Documentation is in [docs/](docs): [how-to guide](docs/user_guide.rst), [datasets](docs/datasets.rst), [evaluation](docs/evaluation.rst) and [model zoo](docs/MODEL_ZOO.md). The [original Torchreid documentation](https://kaiyangzhou.github.io/deep-person-reid/) and [tech report](https://arxiv.org/abs/1910.10093) are useful background, but they describe the original library.

The original OSNet weights are also on [Hugging Face](https://huggingface.co/kaiyangzhou/osnet). [projects/](projects) contains research code built on the library.


## Torchreid history

These are the release notes of the original Torchreid, up to the version this library started from. "We" is its original author.

- [Aug 2022] We have added model export capabilities to the following frameworks: ONNX, OpenVINO and TFLite. The export script can be found [here](https://github.com/KaiyangZhou/deep-person-reid/blob/master/tools/export.py).
- [Aug 2021] We have released the ImageNet-pretrained models of ``osnet_ain_x0_75``, ``osnet_ain_x0_5`` and ``osnet_ain_x0_25``. The pretraining setup follows [pycls](https://github.com/facebookresearch/pycls/blob/master/configs/archive/imagenet/resnet/R-50-1x64d_step_8gpu.yaml).
- [Apr 2021] We have updated the appendix in the [TPAMI version of OSNet](https://arxiv.org/abs/1910.06827v5) to include results in the multi-source domain generalization setting. The trained models can be found in the [Model Zoo](https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO.html).
- [Apr 2021] We have added a script to automate the process of calculating average results over multiple splits. For more details please see ``tools/parse_test_res.py``.
- [Apr 2021] ``v1.4.0``: We added the person search dataset, [CUHK-SYSU](http://www.ee.cuhk.edu.hk/~xgwang/PS/dataset.html).  Please see the [documentation](https://kaiyangzhou.github.io/deep-person-reid/) regarding how to download the dataset (it contains cropped person images).
- [Apr 2021] All models in the model zoo have been moved to google drive. Please raise an issue if any model's performance is inconsistent with the numbers shown in the model zoo page (could be caused by wrong links).
- [Mar 2021] [OSNet](https://arxiv.org/abs/1910.06827) will appear in the TPAMI journal! Compared with the conference version, which focuses on discriminative feature learning using the omni-scale building block, this journal extension further considers generalizable feature learning by integrating [instance normalization layers](https://arxiv.org/abs/1607.08022) with the OSNet architecture. We hope this journal paper can motivate more future work to taclke the generalization issue in cross-dataset re-ID.
- [Mar 2021] Generalization across domains (datasets) in person re-ID is crucial in real-world applications, which is closely related to the topic of *domain generalization*. Interested in learning how the field of domain generalization has developed over the last decade? Check our recent survey in this topic at https://arxiv.org/abs/2103.02503, with coverage on the history, datasets, related problems, methodologies, potential directions, and so on (*methods designed for generalizable re-ID are also covered*!).
- [Feb 2021] ``v1.3.6`` Added [University-1652](https://dl.acm.org/doi/abs/10.1145/3394171.3413896), a new dataset for multi-view multi-source geo-localization (credit to [Zhedong Zheng](https://github.com/layumi)).
- [Feb 2021] ``v1.3.5``: Now the [cython code](https://github.com/KaiyangZhou/deep-person-reid/pull/412) works on Windows (credit to [lablabla](https://github.com/lablabla)).
- [Jan 2021] Our recent work, [MixStyle](https://openreview.net/forum?id=6xHJ37MVxxp) (mixing instance-level feature statistics of samples of different domains for improving domain generalization), has been accepted to ICLR'21. The code has been released at https://github.com/KaiyangZhou/mixstyle-release where the person re-ID part is based on Torchreid.
- [Jan 2021] A new evaluation metric called `mean Inverse Negative Penalty (mINP)` for person re-ID has been introduced in [Deep Learning for Person Re-identification: A Survey and Outlook (TPAMI 2021)](https://arxiv.org/abs/2001.04193). Their code can be accessed at [https://github.com/mangye16/ReID-Survey](https://github.com/mangye16/ReID-Survey).
- [Aug 2020] ``v1.3.3``: Fixed bug in ``visrank`` (caused by not unpacking ``dsetid``).
- [Aug 2020] ``v1.3.2``: Added ``_junk_pids`` to ``grid`` and ``prid``. This avoids using mislabeled gallery images for training when setting ``combineall=True``.
- [Aug 2020] ``v1.3.0``: (1) Added ``dsetid`` to the existing 3-tuple data source, resulting in ``(impath, pid, camid, dsetid)``. This variable denotes the dataset ID and is useful when combining multiple datasets for training (as a dataset indicator). E.g., when combining ``market1501`` and ``cuhk03``, the former will be assigned ``dsetid=0`` while the latter will be assigned ``dsetid=1``. (2) Added ``RandomDatasetSampler``. Analogous to ``RandomDomainSampler``, ``RandomDatasetSampler`` samples a certain number of images (``batch_size // num_datasets``) from each of specified datasets (the amount is determined by ``num_datasets``).
- [Aug 2020] ``v1.2.6``: Added ``RandomDomainSampler`` (it samples ``num_cams`` cameras each with ``batch_size // num_cams`` images to form a mini-batch).
- [Jun 2020] ``v1.2.5``: (1) Dataloader's output from ``__getitem__`` has been changed from ``list`` to ``dict``. Previously, an element, e.g. image tensor, was fetched with ``imgs=data[0]``. Now it should be obtained by ``imgs=data['img']``. See this [commit](https://github.com/KaiyangZhou/deep-person-reid/commit/aefe335d68f39a20160860e6d14c2d34f539b8a5) for detailed changes. (2) Added ``k_tfm`` as an option to image data loader, which allows data augmentation to be applied ``k_tfm`` times *independently* to an image. If ``k_tfm > 1``, ``imgs=data['img']`` returns a list with ``k_tfm`` image tensors.
- [May 2020] Added the person attribute recognition code used in [Omni-Scale Feature Learning for Person Re-Identification (ICCV'19)](https://arxiv.org/abs/1905.00953). See ``projects/attribute_recognition/``.
- [May 2020] ``v1.2.1``: Added a simple API for feature extraction (``pi_torchreid/utils/feature_extractor.py``). See the [documentation](https://kaiyangzhou.github.io/deep-person-reid/user_guide.html) for the instruction.
- [Apr 2020] Code for reproducing the experiments of [deep mutual learning](https://zpascal.net/cvpr2018/Zhang_Deep_Mutual_Learning_CVPR_2018_paper.pdf) in the [OSNet paper](https://arxiv.org/pdf/1905.00953v6.pdf) (Supp. B) has been released at ``projects/DML``.
- [Apr 2020] Upgraded to ``v1.2.0``. The engine class has been made more model-agnostic to improve extensibility. See [Engine](pi_torchreid/engine/engine.py) and [ImageSoftmaxEngine](pi_torchreid/engine/image/softmax.py) for more details. Credit to [Dassl.pytorch](https://github.com/KaiyangZhou/Dassl.pytorch).
- [Dec 2019] Our [OSNet paper](https://arxiv.org/pdf/1905.00953v6.pdf) has been updated, with additional experiments (in section B of the supplementary) showing some useful techniques for improving OSNet's performance in practice.
- [Nov 2019] ``ImageDataManager`` can load training data from target datasets by setting ``load_train_targets=True``, and the train-loader can be accessed with ``train_loader_t = datamanager.train_loader_t``. This feature is useful for domain adaptation research.


## Installation

Pi-Torchreid needs Python 3.10 or higher; it is tested on 3.10, 3.11 and 3.12. It needs PyTorch 2.6 or higher. It is not published on PyPI, so install it from GitHub.

### From a clone, with uv (recommended)

[uv](https://github.com/astral-sh/uv) installs the exact versions in `uv.lock`.

```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

git clone https://github.com/ChrsPi/pi-torchreid.git
cd pi-torchreid/

# Create .venv/ and install the locked dependencies
uv sync

# Verify installation
uv run python -c "import pi_torchreid; print(pi_torchreid.__version__)"
```

On Linux x86_64 the locked PyTorch wheels include CUDA, so a GPU only needs a recent enough NVIDIA driver. For other builds see the [uv PyTorch guide](https://docs.astral.sh/uv/guides/integration/pytorch/).

### As a dependency of another project

```bash
# uv project
uv add "pi-torchreid @ git+https://github.com/ChrsPi/pi-torchreid"

# pip
pip install "pi-torchreid @ git+https://github.com/ChrsPi/pi-torchreid"
```

This resolves the newest compatible dependencies instead of the locked ones.

### Optional dependencies

| Extra | Needed for |
| :--- | :--- |
| `cuhk03` | reading the raw CUHK03 dataset |
| `export` | ONNX export with `tools/export.py` |
| `dev` | tests and linting |

```bash
uv sync --extra cuhk03 --extra export
```

### Optional Cython acceleration

Ranking during evaluation has a pure-Python implementation and a faster Cython one. The Cython extension is not built by default. To build it you need a C compiler:

```bash
PI_TORCHREID_USE_CYTHON=1 uv sync --reinstall-package pi-torchreid

# or, with pip
PI_TORCHREID_USE_CYTHON=1 pip install .
```

If compiling fails, the installation continues without the extension. Set `PI_TORCHREID_FORCE_EXT=1` as well to get an error instead. In a clone, the build leaves a generated `rank_cy.c` next to `rank_cy.pyx`, and later installs compile that file without needing `PI_TORCHREID_USE_CYTHON`; `PI_TORCHREID_DISABLE_EXT=1` skips the extension.

### Docker

The [Dockerfile](Dockerfile) installs the locked dependencies, including the CUDA build of PyTorch, and the Cython extension. The host needs Docker with BuildKit and, for GPU use, an NVIDIA driver and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

```bash
make build-image

# Interactive shell with all GPUs; reid-data/ and log/ are mounted from the host
make run

# Other data directory, or no GPU
make run DATA_DIR=/path/to/reid-data
make run GPUS=

# Remove this project's container
make clean
```

### Linting

This project uses [ruff](https://github.com/astral-sh/ruff) for fast linting and formatting:

```bash
# Install dev dependencies
uv sync --extra dev

# Check for linting issues
uv run ruff check .

# Auto-fix linting issues (where possible)
uv run ruff check . --fix

# Format code
uv run ruff format .
```

### Testing

This project includes a comprehensive test suite with pytest. The test suite covers models, losses, metrics, transforms, data loading, optimizers, and utilities.

```bash
# Install dev dependencies
uv sync --extra dev

# Run all tests
uv run pytest

# Run with coverage report
uv run pytest --cov=pi_torchreid --cov-report=html

# Run specific test file
uv run pytest tests/test_models.py

# Run specific test
uv run pytest tests/test_models.py::TestModelBuilding::test_build_model_invalid_name

# Run with verbose output
uv run pytest -v

# Run only fast tests (exclude slow benchmarks)
uv run pytest -m "not slow"
```

The suite has unit tests, checks that the Cython and Python ranking agree, and mock datasets, so it needs no real data. The Cython tests are skipped when the extension is not built.

### CI/CD

GitHub Actions runs on pushes to `main` and on pull requests that target it:

- **Linting**: ruff checks for code quality and formatting
- **Testing**: the full test suite on Python 3.10, 3.11 and 3.12, and once more with the oldest supported PyTorch
- **Packaging**: builds the package with and without the Cython extension, installs it and imports it

The repository also uses [Greptile](https://www.greptile.com/) for AI-assisted code reviews. Greptile automatically reviews pull requests when opened, or you can manually trigger a review by commenting `@greptileai` on any PR.

See [docs/CI_CD.md](docs/CI_CD.md) for more details on the CI/CD setup.

## Get started: 30 seconds to Pi-Torchreid

These steps need the Market1501 dataset under `reid-data/`; see [docs/datasets.rst](docs/datasets.rst).

1. Import ``pi_torchreid``

```python
import pi_torchreid
```

2. Load data manager

```python
datamanager = pi_torchreid.data.ImageDataManager(
    root="reid-data",
    sources="market1501",
    targets="market1501",
    height=256,
    width=128,
    batch_size_train=32,
    batch_size_test=100,
    transforms=["RandomHorizontalFlip", "random_crop"]
)
```

3. Build model, optimizer and lr_scheduler

```python
model = pi_torchreid.models.build_model(
    name="resnet50",
    num_classes=datamanager.num_train_pids,
    loss="softmax",
    pretrained=True
)

model = model.cuda()

optimizer = pi_torchreid.optim.build_optimizer(
    model,
    optim="adam",
    lr=0.0003
)

scheduler = pi_torchreid.optim.build_lr_scheduler(
    optimizer,
    lr_scheduler="single_step",
    stepsize=20
)
```

4. Build engine

```python
engine = pi_torchreid.engine.ImageSoftmaxEngine(
    datamanager,
    model,
    optimizer=optimizer,
    scheduler=scheduler,
    label_smooth=True
)
```

5. Run training and test

```python
engine.run(
    save_dir="log/resnet50",
    max_epoch=60,
    eval_freq=10,
    print_freq=10,
    test_only=False
)
```


## A unified interface

In "scripts/", we provide a unified interface to train and test a model. See "scripts/main.py" and "scripts/default_config.py" for more details. The folder "configs/" contains some predefined configs which you can use as a starting point.

Below we provide an example to train and test [OSNet (Zhou et al. ICCV'19)](https://arxiv.org/abs/1905.00953). Assume `PATH_TO_DATA` is the directory containing reid datasets. The environmental variable `CUDA_VISIBLE_DEVICES` is omitted, which you need to specify if you have a pool of gpus and want to use a specific set of them.

### Augmentation pipeline (torchvision v2)

Training and test transforms are now built from `pi_torchreid.data.transforms` using a config-driven backend (`aug.backend: torchvision_v2`).

- Basic train-time toggle list: `data.transforms`
  - Shortcut tokens stay lowercase: `random_crop`, `random_erase`, `random_patch`, `rand_augment`
  - Torchvision v2 passthrough transforms use PascalCase, e.g. `RandomHorizontalFlip`, `ColorJitter`
  - Legacy aliases `random_flip` and `color_jitter` are still accepted for migration, but new configs should use the canonical names above
- Detailed params: `aug.train.<name>.*`
- Evaluation degradations: `aug.test.*` (`jpeg`, `resolution`, `grayscale`, `rotation`, `gaussian_blur`, `gaussian_noise`, `brightness`, `contrast`)

Behavior details:

- `data.transforms: []` means no stochastic train augmentations (no fallback to `RandomHorizontalFlip`)
- `aug.disable_stochastic: True` disables all stochastic train transforms, including ones listed in `data.transforms`
- Normalization uses `data.norm_mean` / `data.norm_std` as final values; these override `aug.normalize.mean` / `aug.normalize.std`

Example override from CLI:

```bash
uv run python scripts/main.py \
  --config-file configs/im_osnet_x1_0_softmax_256x128_amsgrad_cosine.yaml \
  --root $PATH_TO_DATA \
  aug.disable_stochastic True \
  data.transforms "[]" \
  aug.test.jpeg.enabled True \
  aug.test.jpeg.quality 30
```

### Conventional setting

To train OSNet on Market1501, do

```bash
uv run python scripts/main.py \
  --config-file configs/im_osnet_x1_0_softmax_256x128_amsgrad_cosine.yaml \
  --transforms RandomHorizontalFlip random_erase \
  --root $PATH_TO_DATA
```


The config file sets Market1501 as the default dataset. If you wanna use MSMT17, do

```bash
uv run python scripts/main.py \
  --config-file configs/im_osnet_x1_0_softmax_256x128_amsgrad_cosine.yaml \
  -s msmt17 \
  -t msmt17 \
  --transforms RandomHorizontalFlip random_erase \
  --root $PATH_TO_DATA \
  data.save_dir log/osnet_x1_0_msmt17_softmax_cosinelr
```

The code will automatically (download and) load the ImageNet pretrained weights. After the training is done, the model will be saved as "log/osnet_x1_0_market1501_softmax_cosinelr/model.pth.tar-250". Under the same folder, you can find the [tensorboard](https://pytorch.org/docs/stable/tensorboard.html) file. To visualize the learning curves using tensorboard, you can run `tensorboard --logdir=log/osnet_x1_0_market1501_softmax_cosinelr` in the terminal and visit `http://localhost:6006/` in your web browser.

Evaluation is automatically performed at the end of training. To run the test again using the trained model, do

```bash
uv run python scripts/main.py \
  --config-file configs/im_osnet_x1_0_softmax_256x128_amsgrad_cosine.yaml \
  --root $PATH_TO_DATA \
  model.load_weights log/osnet_x1_0_market1501_softmax_cosinelr/model.pth.tar-250 \
  test.evaluate True
```


### Cross-domain setting

Suppose you wanna train OSNet on MSMT17 and test its performance on Market1501, you can do

```bash
uv run python scripts/main.py \
  --config-file configs/im_osnet_x1_0_softmax_256x128_amsgrad.yaml \
  -s msmt17 \
  -t market1501 \
  --transforms RandomHorizontalFlip ColorJitter \
  --root $PATH_TO_DATA
```

Here we only test the cross-domain performance. However, if you also want to test the performance on the source dataset, i.e. MSMT17, you can set `-t msmt17 market1501`, which will evaluate the model on the two datasets separately.

Different from the same-domain setting, here we replace `random_erase` with `ColorJitter`. This can improve the generalization performance on the unseen target dataset.

Pretrained models are available in the [Model Zoo](docs/MODEL_ZOO.md).

### Offline feature extraction

`FeatureExtractor` is available from `pi_torchreid.utils` and can reuse the same evaluation preprocessing as `ImageDataManager`.

```python
from yacs.config import CfgNode as CN
from pi_torchreid.utils import FeatureExtractor

cfg = CN()
cfg.data = CN()
cfg.data.height = 256
cfg.data.width = 128
cfg.data.norm_mean = [0.485, 0.456, 0.406]
cfg.data.norm_std = [0.229, 0.224, 0.225]
cfg.aug = CN()
cfg.aug.backend = "torchvision_v2"
cfg.aug.seed = None
cfg.aug.disable_stochastic = False
cfg.aug.test = CN()
cfg.aug.test.jpeg = CN()
cfg.aug.test.jpeg.enabled = True
cfg.aug.test.jpeg.quality = 30

extractor = FeatureExtractor(
    model_name="osnet_x1_0",
    model_path="checkpoint.pth.tar",
    cfg=cfg,
    device="cuda",
)
```


## Datasets

Most datasets have to be downloaded by hand, and some of the original download pages are gone. See [docs/datasets.rst](docs/datasets.rst) for the current state of each one.

### Person datasets

- [Market1501](https://www.cv-foundation.org/openaccess/content_iccv_2015/papers/Zheng_Scalable_Person_Re-Identification_ICCV_2015_paper.pdf)
- [CUHK03](https://www.cv-foundation.org/openaccess/content_cvpr_2014/papers/Li_DeepReID_Deep_Filter_2014_CVPR_paper.pdf)
- [MSMT17](https://arxiv.org/abs/1711.08565)
- [VIPeR](http://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.331.7285&rep=rep1&type=pdf)
- GRID
- CUHK01
- [SenseReID](http://openaccess.thecvf.com/content_cvpr_2017/papers/Zhao_Spindle_Net_Person_CVPR_2017_paper.pdf)
- QMUL-iLIDS
- [PRID](https://pdfs.semanticscholar.org/4c1b/f0592be3e535faf256c95e27982db9b3d3d3.pdf)
- CUHK02
- [CUHK-SYSU](https://arxiv.org/abs/1604.01850) (training only)

### Vehicle datasets

- [VeRi-CARLA](https://github.com/sekilab/VehicleReIdentificationDataset) (synthetic)

### Geo-localization datasets

- [University-1652](https://dl.acm.org/doi/abs/10.1145/3394171.3413896)


## Models

### ResNet baselines

- [ResNet-50](https://arxiv.org/abs/1512.03385) (`resnet50`, `resnet50_fc512`)
- [IBN-Net](https://arxiv.org/abs/1807.09441) (`resnet50_ibn_a`, `resnet50_ibn_b`)

### ReID-specific models

- [PCB](https://arxiv.org/abs/1711.09349)
- [OSNet](https://arxiv.org/abs/1905.00953)
- [OSNet-AIN](https://arxiv.org/abs/1910.06827)


## Useful links

- [OSNet-IBN1-Lite (test-only code with lite docker container)](https://github.com/RodMech/OSNet-IBN1-Lite)
- [Deep Learning for Person Re-identification: A Survey and Outlook](https://github.com/mangye16/ReID-Survey)


## Citation

If you use this code or the models in your research, please give credit to the following papers:

```bash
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
