# GitHub Actions CI/CD

This document describes the GitHub Actions workflows for automated testing and linting.

## Workflows

### `ci.yml` - Continuous Integration

Runs on pushes to `main` and on pull requests that target `main`.

**Jobs** (they run in parallel):
1. **Lint** - `ruff check` and `ruff format --check`, on Python 3.12
2. **Test** - the full pytest suite on Python 3.10, 3.11 and 3.12, and on Python 3.10 with the oldest PyTorch and torchvision that `pyproject.toml` allows
3. **Package** - builds the sdist and wheel with and without the Cython extension, installs each wheel into a clean environment outside the checkout and imports it. Then it runs the `pi-torchreid` commands on generated images with `tests/check_installed.py`

All jobs install with `uv`. Lint and test use `uv sync --locked`, so they fail if `uv.lock` does not match `pyproject.toml`; run `uv lock` after changing dependencies. The package job installs the newest compatible dependencies, with the CPU build of PyTorch.

The Cython extension is not built in the test job, so the tests that compare it with the Python ranking are skipped there. CI does not build the Docker image or run GPU tests.

## Status Badges

```markdown
![CI](https://github.com/ChrsPi/pi-torchreid/actions/workflows/ci.yml/badge.svg)
```

## Local Testing

The same checks can be run without GitHub:

```bash
uv sync --locked --extra dev
uv run ruff check .
uv run ruff format --check .
uv run pytest
uv build --out-dir /tmp/pi-torchreid-dist
```

## Code Review

This repository uses [Greptile](https://www.greptile.com/) for AI-assisted code reviews. Greptile automatically reviews pull requests when they're opened. You can also manually trigger a review by commenting `@greptileai` on any PR.
