# Contributing

Questions, bug reports and ideas are welcome as [issues on GitHub](https://github.com/ChrsPi/pi-torchreid/issues). For a bug, please add the command or code, the full message, and the versions of Pi-Torchreid, PyTorch and Python.

Before you write a larger change, open an issue, so that we can agree on it first. A new backbone, head, loss or dataset often needs no change here at all: it can live in [a package of your own](extending.md).

## Set up

```bash
git clone https://github.com/ChrsPi/pi-torchreid.git
cd pi-torchreid
uv sync --python 3.12 --extra dev
```

## Before you open a pull request

```bash
uv run ruff check .
uv run ruff format .
uv run pytest
```

- The tests need no dataset, network or GPU. Those for a GPU, ONNX or CUHK03 are skipped if you lack what they need. `uv sync --extra dev --extra export --extra cuhk03` installs the last two.
- One file or test is faster: `uv run pytest tests/test_heads.py -k pcb`.
- A new feature comes with tests of what it does, and with a line in `CHANGELOG.md`.
- If you change dependencies in `pyproject.toml`, run `uv lock`.
- The code must run on Python 3.11 and with PyTorch 2.6. Only the ONNX export needs a newer PyTorch.

## Documentation

The pages are Markdown files in `docs/`. The API reference comes from the docstrings.

```bash
uv sync --extra dev --extra docs
uv run sphinx-build -W --keep-going docs docs/_build/html
```

Then open `docs/_build/html/index.html`. `-W` turns warnings, such as broken links between pages, into errors.

The Python examples in the pages are run by `tests/test_docs.py`. It also checks every `pi-torchreid` command and every config. Examples should therefore use the files that this test prepares, such as `model.safetensors`, `my.yaml`, `reid-data/` and `crops/`.

## Checks on GitHub

These run for each pull request to `main`, and after each push to `main`:

| Job | What it does |
|---|---|
| Lint | ruff, on Python 3.12 |
| Test | all tests on Python 3.11 to 3.14, and again on 3.11 with the oldest supported PyTorch |
| Package | builds the wheel, installs it outside the checkout, and trains, resumes, evaluates, extracts and benchmarks with it on generated images |
| Documentation | builds this site. Warnings are errors |

They install the versions in `uv.lock`, and fail if it does not fit `pyproject.toml`. Only the package job uses the newest versions. Nothing runs on a GPU, and the Docker image is not built.

[Greptile](https://www.greptile.com/), an AI tool, comments on pull requests. Write `@greptileai` in a comment to ask it for a review.

## Publishing the documentation

The site is published to GitHub Pages after a push to `main`, if the repository variable `PUBLISH_DOCS` is `true`. In a repository without the variable, such as a fork, the site is only built.

To turn it on, choose *GitHub Actions* as the source under *Settings*, *Pages*. Then add the variable under *Settings*, *Secrets and variables*, *Actions*, *Variables*.
