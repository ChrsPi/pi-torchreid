# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Pi-Torchreid is a public, general PyTorch library for object re-identification (re-ID): finding images of the same person, vehicle or other object among many. It is the successor of [Torchreid](https://github.com/KaiyangZhou/deep-person-reid) and developed independently of it. Speed of training and inference matters as much as accuracy.

The documentation is in `docs/`, starting at `docs/index.md`. The design and the remaining steps are in `docs/design/core-api.md`.

## Modernization Guidelines

This codebase is undergoing modernization. When making changes:

- **No backward compatibility required**: Feel free to remove old implementations and replace them with better designs. We don't need to maintain legacy APIs or support old config formats.
- **Replace rather than wrap**: If a better approach exists (e.g., torchvision.transforms.v2 vs custom augmentations), replace the old code entirely rather than adding compatibility layers.
- **Update configs and tests**: When changing APIs, update all affected config files and tests to use the new approach.

## Common Commands

```bash
uv sync --python 3.12 --extra dev                       # add --extra export --extra cuhk03 to run those tests too

uv run ruff check .                                     # add --fix to repair
uv run ruff format .

uv run pytest                                           # everything
uv run pytest tests/test_heads.py -k pcb                # one file or test
uv run pytest -m "not slow"

uv sync --extra dev --extra docs
uv run sphinx-build -W --keep-going docs docs/_build/html

uv run pi-torchreid list backbones                      # or heads, losses, datasets, transforms, trainers, recipes
uv run pi-torchreid train --config market1501_pe_core_s16 data.root=reid-data
uv run pi-torchreid train --resume runs/market1501_pe_core_s16/last.pt
uv run pi-torchreid eval --weights model.safetensors "data.test=[market1501]"
uv run pi-torchreid extract --weights model.safetensors --images crops --out features.npz
uv run pi-torchreid export --weights model.safetensors --out model.onnx
uv run pi-torchreid convert old.pth.tar --arch osnet_x1_0 --out model.safetensors
uv run pi-torchreid benchmark --config market1501_pe_core_s16

make build-image                                        # Docker
make run
```

Run `uv lock` after changing dependencies in `pyproject.toml`. The code must run on Python 3.11 and with PyTorch 2.6; only the ONNX export needs PyTorch 2.8.

GitHub Actions runs the linter, the tests, a check of the installed wheel (`ci.yml`) and a strict build of the documentation (`docs.yml`) for every pull request. Greptile reviews pull requests; `@greptileai` in a comment asks for a review.

## Architecture

A `ReIDModel` is any backbone with any head. `model.embed(images)` gives the embeddings that are compared.

- **`registry.py`**: registries for backbones, heads, losses, datasets, transforms and trainers. Other packages add parts through an entry point; see `docs/extending.md`.
- **`config.py`**: Pydantic models for the YAML config. Unknown keys and wrong values are errors. `recipes/` holds the configs that come with the library.
- **`model.py`, `types.py`, `preprocess.py`**: the model, the data passed between parts, and preprocessing, which always comes from the model.
- **`backbones/`** (timm, OSNet, ResNet-50), **`heads/`** (linear, BNNeck, PCB), **`losses/`**
- **`datasets/`, `samplers.py`, `transforms.py`, `loading.py`**: images are `(path, pid, camid, dsetid)`. `dsetid` tells datasets apart when several are trained together.
- **`training.py`, `optimizer.py`, `schedule.py`**: `train`, `resume` and the `Trainer`
- **`evaluation/`**: embedding, distances, CMC, mAP and mINP, re-ranking, pictures of results
- **`checkpoint.py`**: `model.safetensors` for sharing, `last.pt` for resuming
- **`legacy.py`**: converts Torchreid checkpoints
- **`feature_extractor.py`, `extraction.py`, `export.py`, `benchmarking.py`, `cli.py`**: using models

```python
import pi_torchreid

extractor = pi_torchreid.FeatureExtractor("model.safetensors")
embeddings = extractor(["a.jpg", "b.jpg"])
```

## Rules That Tests Protect

- Torchreid weights of OSNet, OSNet-IBN, OSNet-AIN, ResNet-50 (also IBN) and PCB must keep loading with the same embeddings. `tests/torchreid_models.npz` holds values calculated by the old code, which is gone, so never regenerate it with the new code.
- `tests/test_docs.py` runs the examples in `README.md` and `docs/`. Change them together with the code.
- User-visible changes get a line in `CHANGELOG.md`.
