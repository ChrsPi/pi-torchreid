"""Saving and loading models, and the state of an unfinished training run.

``model.safetensors`` is for sharing and holds the weights and a JSON :class:`Header`.
``last.pt`` is for resuming, and also holds the state of the optimiser, the losses and the
random generators. Both name everything needed to rebuild the model, so loading them
downloads nothing. Neither can run code: a name inside a file only selects a component that is
already registered, and is never imported.

Only ``last.pt`` keeps local paths, because resuming needs them. It stays where the run is.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
import json
import logging
from pathlib import Path
import random
import re
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, computed_field
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file
import torch
from torch import Tensor, nn

import pi_torchreid
from pi_torchreid.config import Config, ModelConfig
from pi_torchreid.model import ReIDModel, build_model
from pi_torchreid.preprocess import Preprocess
from pi_torchreid.registry import BACKBONES, HEADS, load_plugins
from pi_torchreid.writing import replace_file

__all__ = [
    "FORMAT",
    "Header",
    "Licence",
    "TrainingState",
    "load_for_finetuning",
    "load_model",
    "load_training_state",
    "read_header",
    "save_model",
    "save_training_state",
]

# Raise this when an older library would misread a new file. Added fields do not need it.
FORMAT = 1
_HEADER_KEY = "pi_torchreid"
# A local path at the start of a text, or in it after a quote, a space or a sign such as "=".
# "timm/vit_small" and "https://example.org/a" are none.
_LOCAL_PATH = re.compile(
    r"""
    ^\s*/ | (?<![a-z])(?:file:|[a-z]:[/\\]) | \\\\  # /data, file:///data, C:\data, \\server\data
    | (?:^|(?<=[\s"'`=,;:|(\[{<]))(?:
        /[^\s/]                                     # /data
        | \\[^\\]+\\                                # \data\labels.csv, on the current drive
        | ~[^/\\\s]*(?:[/\\]|$)                     # ~/data, ~name/data
        | \.\.?[/\\]                                # ../data
        | \$\{?\w+\}?[/\\] | %\w+%[/\\]             # $HOME/data, %USERPROFILE%\data
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)
# A home folder itself, whose last part is a user name: /home/name, C:\Users\name or ~name.
_HOME = re.compile(r"(?:(?:^|[/\\])(?:home|users)[/\\]+[^/\\]+|^\s*~(?:[a-z_][^/\\]*)?)[/\\]*\s*$", re.IGNORECASE)
_TRAINING_STATE = {"header", "epoch", "model", "optimizer", "scaler", "losses", "images", "random"}

logger = logging.getLogger(__name__)


class Licence(BaseModel):
    weights: str | None = None  #: of the weights in this file; to be set before publishing them
    backbone: str | None = None  #: of the published weights the backbone started from
    backbone_source: str | None = None


class Header(BaseModel):
    """What a file says about its model."""

    format: Literal[1] = FORMAT
    library: str  #: version that wrote the file
    num_classes: int
    config: Config
    preprocess: Preprocess
    licence: Licence = Licence()
    training_data: list[str] = []
    results: dict[str, dict[str, float | None]] = {}  #: dataset -> metric -> value; JSON has no NaN, so it becomes None
    plugins: dict[str, str] = {}  #: package -> version, of the plugins that supply the backbone or head

    @computed_field
    @property
    def metric(self) -> str:
        """How embeddings of this model are compared. Written out for readers without this library."""
        return self.config.eval.metric


# --- model.safetensors ---------------------------------------------------------------


def save_model(
    path: str | Path,
    model: nn.Module,
    config: Config,
    num_classes: int,
    *,
    training_data: Iterable[str] | None = None,
    results: Mapping[str, Mapping[str, float]] | None = None,
    weights_licence: str | None = None,
) -> None:
    """Saves a :class:`~pi_torchreid.ReIDModel` for sharing. Its preprocessing and metric go with it.

    The file leaves out where things are on this machine. ``data.root`` returns to its
    default and ``model.init`` keeps only a file's name. In the rest of the config, a text
    with a ``/`` or ``\\`` keeps only what follows the last one. The ``model`` section, which
    is needed to rebuild the model, and the other fields of the header may hold names such as
    ``timm/vit_small``, so there only what looks like a local path is shortened. A bare
    relative path, such as ``labels/x.txt``, cannot be told from a name and stays.

    A backbone or head that reads a file given by an option therefore cannot be rebuilt. It
    should keep what it read as weights.

    Args:
        config: the config the model was built from.
        training_data: dataset names. Defaults to those in ``config.data.train``.
        results: dataset name -> metric name -> value.
    """
    header = _without_local_paths(_make_header(model, config, num_classes, training_data, results, weights_licence))
    names = _plain_names(model)
    state = {}
    for name, value in model.state_dict().items():
        if not isinstance(value, Tensor):
            raise TypeError(f"Only tensors can be saved, but {name!r} is a {type(value).__name__}")
        # The format rejects tensors that share memory, so tied weights are written once
        # per name. The model's constructor ties them again.
        state[names[name]] = value.detach().to("cpu", copy=True).contiguous()
    # Other tools expect "format": "pt" in files written from PyTorch.
    metadata = {"format": "pt", _HEADER_KEY: header.model_dump_json()}
    replace_file(path, lambda file: save_file(state, file, metadata))


def read_header(path: str | Path) -> Header:
    """Reads what a model file says about itself, without its weights."""
    return _read_model_file(path, weights=False)[0]


def load_model(path: str | Path) -> tuple[ReIDModel, Header]:
    """Rebuilds a model saved by :func:`save_model`, on the CPU and in eval mode.

    Every tensor must match. Weights saved in half precision are loaded as float32.
    """
    header, state = _read_model_file(path)
    return _rebuild(header, state, path).eval(), header


def load_for_finetuning(model: nn.Module, path: str | Path) -> list[str]:
    """Starts a new model from the weights of a saved one, whose head may differ.

    Every backbone tensor must match. Head tensors load where name and shape match, so
    another number of identities gets a new classifier. The backbone keeps the
    normalisation its weights were trained with.

    Returns:
        The head tensors, of either model, that were not loaded. They are also logged.
    """
    header, saved = _read_model_file(path)
    names = _plain_names(model)
    target = {names[name]: value for name, value in model.state_dict().items()}

    skipped, problems = [], []
    for name in sorted(target.keys() | saved.keys()):
        if name not in saved:
            problem = f"{name} is not in the file"
        elif name not in target:
            problem = f"{name} is not in the new model"
        elif saved[name].shape != target[name].shape:
            problem = f"{name} is {list(saved[name].shape)} in the file and {list(target[name].shape)} in the new model"
        else:
            continue
        if name.startswith("backbone."):
            problems.append(problem)
        else:
            skipped.append(name)
            logger.info("Not loaded from %s: %s", path, problem)

    backbone = _unwrap(_unwrap(model).backbone)
    if problems:
        raise ValueError(
            f"The backbone in {path} does not match the new model:\n  "
            + "\n  ".join(problems[:10])
            + (f"\n  and {len(problems) - 10} more" if len(problems) > 10 else "")
            + f"\nThe file has backbone {header.config.model.backbone.model_dump()} at input size "
            f"{header.preprocess.size}; the new model's input size is {backbone.preprocess.size}."
        )

    _load_weights(model, {name: value for name, value in saved.items() if name not in skipped}, strict=False)
    backbone.preprocess = replace(header.preprocess, size=backbone.preprocess.size)
    return skipped


def _read_model_file(path: str | Path, weights: bool = True) -> tuple[Header, dict[str, Tensor]]:
    _refuse_folder(path, "model.safetensors")
    try:
        with safe_open(Path(path).expanduser(), "pt") as file:
            text = (file.metadata() or {}).get(_HEADER_KEY)
            header = None if text is None else _parse_header(text, path)
            state = {name: file.get_tensor(name) for name in file.keys()} if weights and header else {}  # noqa: SIM118
    except SafetensorError as error:
        raise ValueError(
            f"{path} is not a readable .safetensors file ({error}). A last.pt can only be resumed. Weights "
            "from torchreid must be converted first, with 'pi-torchreid convert' or pi_torchreid.legacy."
        ) from error
    if header is None:
        raise ValueError(f"{path} has no pi-torchreid header, so it does not say which model its weights belong to")
    return header, state


# --- last.pt -------------------------------------------------------------------------


@dataclass
class TrainingState:
    """An unfinished run. Move ``model`` to its device and build the rest, then :meth:`restore`."""

    header: Header
    model: ReIDModel  #: on the CPU, in train mode
    epoch: int  #: finished epochs
    images: str | None  #: what the run was trained on, as given to save_training_state
    states: dict[str, Any]  #: of the optimiser, scaler, losses and random generators

    @property
    def config(self) -> Config:
        return self.header.config

    def restore(self, optimizer: Any, scaler: Any = None, losses: Mapping[str, nn.Module] | None = None) -> None:
        """Restores the training objects and the global random states.

        Call it last: building a model or optimiser may use random numbers.
        """
        if (scaler is None) != (self.states["scaler"] is None):
            was, given = ("no", "one") if self.states["scaler"] is None else ("a", "none")
            raise ValueError(f"The run was saved with {was} scaler, but {given} was given")
        losses = losses or {}
        if losses.keys() != self.states["losses"].keys():
            before, now = (", ".join(names) or "none" for names in (self.states["losses"], losses))
            raise ValueError(f"The run was saved with other losses: {before}, not {now}")
        optimizer.load_state_dict(self.states["optimizer"])
        if scaler is not None:
            scaler.load_state_dict(self.states["scaler"])
        for name, loss in losses.items():
            loss.load_state_dict(self.states["losses"][name])
        _set_random_states(self.states["random"])


def save_training_state(
    path: str | Path,
    model: nn.Module,
    config: Config,
    num_classes: int,
    *,
    epoch: int,
    optimizer: Any,
    scaler: Any = None,
    losses: Mapping[str, nn.Module] | None = None,
    images: str | None = None,
) -> None:
    """Saves everything needed to continue a run after ``epoch`` finished epochs.

    Args:
        losses: by name. Their buffers are saved, such as running averages.
        images: a text that identifies the training images, to compare when resuming.
    """
    names = _plain_names(model)
    state = {
        # The same form as in model.safetensors, so that both files are checked alike.
        "header": _make_header(model, config, num_classes).model_dump_json(),
        "epoch": epoch,
        "model": {names[name]: value for name, value in model.state_dict().items()},
        "optimizer": optimizer.state_dict(),
        "scaler": None if scaler is None else scaler.state_dict(),
        "losses": {name: loss.state_dict() for name, loss in (losses or {}).items()},
        "images": images,
        "random": _random_states(),
    }

    def write(file: Path) -> None:
        torch.save(state, file)
        # An optimiser or loss may hold objects that safe loading refuses. Find out now, not
        # when the run has to be resumed. With mmap no tensor is read, so this is cheap.
        try:
            torch.load(file, map_location="cpu", weights_only=True, mmap=True)
        except Exception as error:
            raise ValueError(f"The training state could not be loaded again, so it was not saved: {error}") from error

    replace_file(path, write)


def load_training_state(path: str | Path) -> TrainingState:
    """Reads a file written by :func:`save_training_state` and rebuilds its model."""
    _refuse_folder(path, "last.pt")
    if Path(path).suffix == ".safetensors":
        raise ValueError(
            f"{path} is a finished model, not the last.pt of a run. To train it further, start a new run with "
            "model.init set to it"
        )
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except OSError:
        raise
    except Exception as error:
        # Without PyTorch's text, which advises unsafe loading.
        raise ValueError(
            f"{path} is not a readable training state: it is damaged, or not the last.pt of a run"
        ) from error
    if missing := sorted(_TRAINING_STATE - state.keys() if isinstance(state, dict) else _TRAINING_STATE):
        raise ValueError(
            f"{path} was not written by pi_torchreid.checkpoint.save_training_state: it has no {', '.join(missing)}"
        )
    header = _parse_header(state.pop("header"), path)
    model = _rebuild(header, state.pop("model"), path)
    return TrainingState(header, model, state.pop("epoch"), state.pop("images"), state)


def _random_states() -> dict[str, Any]:
    name, keys, *rest = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": [name, keys.tolist(), *rest],  # safe loading refuses NumPy arrays
        "torch": torch.get_rng_state(),
        # Asking an unused GPU for its state would start it and take memory.
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
    }


def _set_random_states(states: dict[str, Any]) -> None:
    random.setstate(states["python"])
    np.random.set_state(tuple(states["numpy"]))
    torch.set_rng_state(states["torch"])
    devices = torch.cuda.device_count()
    if len(states["cuda"]) > devices:
        logger.warning(
            "The run used %d GPUs and %d are here, so it will not continue exactly", len(states["cuda"]), devices
        )
    for device, state in enumerate(states["cuda"][:devices]):
        torch.cuda.set_rng_state(state, device)


# --- shared --------------------------------------------------------------------------


def _refuse_folder(path: str | Path, name: str) -> None:
    if Path(path).expanduser().is_dir():
        raise IsADirectoryError(f"{path} is a folder. Give the file in it, as in {Path(path, name)}")


def _make_header(
    model: nn.Module,
    config: Config,
    num_classes: int,
    training_data: Iterable[str] | None = None,
    results: Mapping[str, Mapping[str, float]] | None = None,
    weights_licence: str | None = None,
) -> Header:
    backbone = _unwrap(_unwrap(model).backbone)
    return Header(
        library=pi_torchreid.__version__,
        num_classes=num_classes,
        config=config,
        preprocess=backbone.preprocess,
        licence=Licence(weights=weights_licence, backbone=backbone.licence, backbone_source=backbone.source),
        training_data=[d.name for d in config.data.train] if training_data is None else list(training_data),
        results=results or {},
        plugins=_plugins_used(config.model),
    )


def _without_local_paths(header: Header) -> Header:
    values = header.model_dump(mode="json")
    config = values.pop("config")
    del config["data"]["root"]
    model = config.pop("model")
    model["init"] = _last_part(model["init"])  # may be a relative path
    config = _shorten(config, re.compile(r"[/\\]")) | {"model": model}
    return Header.model_validate(_shorten(values | {"config": config}, _LOCAL_PATH))


def _shorten(value: Any, path: re.Pattern[str]) -> Any:
    """Keeps only the last part of each text in which ``path`` is found, also in mapping keys."""
    if isinstance(value, dict):
        return {_shorten(key, path): _shorten(item, path) for key, item in value.items()}
    if isinstance(value, list):
        return [_shorten(item, path) for item in value]
    return _last_part(value) if isinstance(value, str) and path.search(value) else value


def _last_part(path: str) -> str:
    """Splits by hand, because pathlib knows only the paths of the system it runs on."""
    if _HOME.search(path):
        return "~"
    return re.split(r"[/\\]", path.rstrip("/\\"))[-1]


def _parse_header(text: str, path: str | Path) -> Header:
    try:
        values = json.loads(text)
        version, library = values["format"], values["library"]
        newer = version > FORMAT
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError(f"The header of {path} is damaged: {error!r}") from error
    # Checked before the rest, which a newer format may have changed.
    if newer:
        raise ValueError(
            f"{path} has format {version}, written by pi-torchreid {library}. Version "
            f"{pi_torchreid.__version__} reads up to format {FORMAT}, so pi-torchreid must be upgraded."
        )
    try:
        return Header.model_validate(values)
    except ValueError as error:
        raise ValueError(
            f"Cannot read the header of {path}, written by pi-torchreid {library} "
            f"(this is {pi_torchreid.__version__}): {error}"
        ) from error


def _rebuild(header: Header, state: dict[str, Tensor], path: str | Path) -> ReIDModel:
    model_config = header.config.model
    for registry, name in ((BACKBONES, model_config.backbone.name), (HEADS, model_config.head.name)):
        if name not in registry.names():
            raise ValueError(f"{path} needs the {registry.kind} {name!r}, which is not registered. {_advice(header)}")

    # The original weights are not needed, and the size is explicit because a backbone's
    # native size could change between versions.
    model_config = model_config.model_copy(update={"init": "random", "input_size": header.preprocess.size})
    try:
        model = build_model(model_config, header.num_classes)
        _load_weights(model, state)
    except (TypeError, ValueError, RuntimeError) as error:
        plugins = "".join(f", {name} {version}" for name, version in header.plugins.items())
        raise RuntimeError(
            f"Cannot rebuild the model in {path}, saved with pi-torchreid {header.library}{plugins}: {error}"
        ) from error
    model.backbone.preprocess = header.preprocess
    return model


def _advice(header: Header) -> str:
    if not header.plugins:
        return "The file names no plugin that supplies it. Import the module that registers it first."
    installed = {plugin.dist.name: plugin.dist.version for plugin in load_plugins() if plugin.dist}
    plugins = ", ".join(
        f"{name} {version} ({installed[name] + ' is installed' if name in installed else 'not installed'})"
        for name, version in header.plugins.items()
    )
    return f"The file was saved with these plugins: {plugins}. Install what is missing, if you trust it."


def _plugins_used(config: ModelConfig) -> dict[str, str]:
    providers = BACKBONES.provider(config.backbone.name), HEADS.provider(config.head.name)
    return {plugin.dist.name: plugin.dist.version for plugin in providers if plugin and plugin.dist}


def _load_weights(model: nn.Module, state: dict[str, Tensor], strict: bool = True) -> None:
    names = {plain: name for name, plain in _plain_names(model).items()}
    model.load_state_dict({names.get(name, name): value for name, value in state.items()}, strict=strict)


def _wrapped_child(module: nn.Module) -> str | None:
    """Returns the attribute holding the real module, if this is a wrapper around one."""
    if isinstance(module, (nn.DataParallel, nn.parallel.DistributedDataParallel)):
        return "module"
    # torch.compile's wrapper. Its class is private, and importing it is slow.
    return "_orig_mod" if "_orig_mod" in module._modules else None


def _unwrap(model: nn.Module) -> nn.Module:
    while (child := _wrapped_child(model)) is not None:
        model = getattr(model, child)
    return model


def _plain_names(model: nn.Module) -> dict[str, str]:
    """Maps each name in ``model.state_dict()`` to its name without wrappers.

    The model may be wrapped, and so may any of its parts.
    """
    parents = {}
    for name, module in model.named_modules(remove_duplicate=False):
        if (child := _wrapped_child(module)) is not None:
            parent = f"{name}." if name else ""
            parents[f"{parent}{child}."] = parent

    names = {}
    for name in model.state_dict():
        plain = name
        for prefix in sorted(parents, key=len, reverse=True):  # innermost first, so that outer prefixes stay valid
            if plain.startswith(prefix):
                plain = parents[prefix] + plain[len(prefix) :]
        names[name] = plain
    return names
