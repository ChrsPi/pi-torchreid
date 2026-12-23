"""The typed configuration, and reading it from YAML and the command line.

Keys the library owns are declared here, and misspelt ones are errors. A component (a
backbone, head, loss, dataset, sampler, transform or optimiser) also takes keys that are
not declared: they are its ``options``, given to its constructor, which rejects those it
does not know.
"""

from collections.abc import Iterable
import math
from pathlib import Path
import re
from typing import Annotated, Any, Literal, TextIO

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
    PositiveInt,
    field_validator,
    model_validator,
)
import yaml

from pi_torchreid.writing import replace_file

__all__ = [
    "BackboneConfig",
    "ComponentConfig",
    "Config",
    "DataConfig",
    "DatasetConfig",
    "EvalConfig",
    "HeadConfig",
    "LossConfig",
    "ModelConfig",
    "OptimConfig",
    "SamplerConfig",
    "ScheduleConfig",
    "TrainConfig",
    "TrainDatasetConfig",
    "apply_overrides",
    "load_config",
    "recipe_names",
    "save_config",
]

_RECIPES = Path(__file__).parent / "recipes"
_LIST_HINT = "Write a list without spaces or in quotes, as in 'data.test=[msmt17, market1501]'"

NonNegativeFloat = Annotated[float, Field(ge=0)]
NonNegativeInt = Annotated[int, Field(ge=0)]


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True, allow_inf_nan=False)


def _plain_option(value: Any) -> Any:
    """Allows only what JSON can hold, because configs are saved as JSON in checkpoints.

    Tuples become lists now, so that a component gets the same when it is rebuilt from a file.
    """
    if isinstance(value, dict):
        for key in value:
            if not isinstance(key, str):
                raise ValueError(f"keys must be text, got {key!r}; quote it")
        return {key: _plain_option(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_option(item) for item in value]
    if value is None or isinstance(value, (str, int)) or (isinstance(value, float) and math.isfinite(value)):
        return value
    raise ValueError(
        f"options must be finite numbers, text, booleans, None, or lists and mappings of these, got {value!r}"
    )


class ComponentConfig(_Section):
    """A component chosen by name. Undeclared keys are its constructor's options."""

    model_config = ConfigDict(extra="allow")
    __pydantic_extra__: dict[str, Annotated[Any, AfterValidator(_plain_option)]]

    name: str

    @property
    def options(self) -> dict[str, Any]:
        return dict(self.model_extra or {})


class BackboneConfig(ComponentConfig):
    name: str = "timm"


class HeadConfig(ComponentConfig):
    name: str = "bnneck"


class LossConfig(ComponentConfig):
    weight: NonNegativeFloat = 1.0


class DatasetConfig(ComponentConfig):
    """A dataset, written as ``{name: cuhk03, labeled: true}`` or just ``market1501``."""

    @model_validator(mode="before")
    @classmethod
    def _expand_name(cls, value: Any) -> Any:
        return {"name": value} if isinstance(value, str) else value


class TrainDatasetConfig(DatasetConfig):
    all_images: bool = False  # also train on the query and gallery images


class SamplerConfig(ComponentConfig):
    """How training batches are drawn; see :mod:`pi_torchreid.samplers`.

    ``identity`` takes ``images_per_id``, ``domain`` takes ``cameras_per_batch`` and
    ``dataset`` takes ``datasets_per_batch``.
    """

    name: Literal["identity", "random", "domain", "dataset"] = "identity"


class ModelConfig(_Section):
    init: str = "pretrained"  # or "random", or a .safetensors file to fine-tune
    input_size: tuple[PositiveInt, PositiveInt] | None = None  # height, width; None is the backbone's native size
    backbone: BackboneConfig = BackboneConfig(model="vit_pe_core_small_patch16_384.fb")
    head: HeadConfig = HeadConfig()

    @field_validator("init")
    @classmethod
    def _check_init(cls, value: str) -> str:
        if value not in ("pretrained", "random") and not value.endswith(".safetensors"):
            raise ValueError("must be 'pretrained', 'random' or a .safetensors file")
        return value


class DataConfig(_Section):
    root: str = "reid-data"
    train: list[TrainDatasetConfig] = []
    test: list[DatasetConfig] = []
    sampler: SamplerConfig = SamplerConfig()
    transforms: list[ComponentConfig] = []
    eval_transforms: list[ComponentConfig] = []  # e.g. to measure robustness to blur
    workers: NonNegativeInt = 8  # processes that read images; 0 reads them in the main process


class OptimConfig(ComponentConfig):
    """A ``torch.optim`` class and its options."""

    name: str = "AdamW"
    lr: PositiveFloat = 3e-4  # the head's
    backbone_lr: NonNegativeFloat | None = None  # None is lr for a CNN, and a tenth of it for a ViT
    layer_decay: Annotated[float, Field(gt=0, le=1)] | None = None
    weight_decay: NonNegativeFloat = 0.05


class ScheduleConfig(_Section):
    """How learning rates fall after warmup: a cosine, or ``gamma`` times less at each milestone."""

    name: Literal["cosine", "step"] = "cosine"
    milestones: list[PositiveInt] = []  # epochs
    gamma: PositiveFloat = 0.1

    @model_validator(mode="after")
    def _check_milestones(self) -> "ScheduleConfig":
        if (self.name == "step") != bool(self.milestones):
            raise ValueError("milestones are needed by the step schedule, and only by it")
        return self


class TrainConfig(_Section):
    trainer: str = "standard"
    epochs: PositiveInt = 60
    batch_size: PositiveInt = 64
    warmup_epochs: NonNegativeInt = 5
    schedule: ScheduleConfig = ScheduleConfig()
    freeze_backbone_epochs: NonNegativeInt = 0  # the backbone's warmup starts after them
    precision: Literal["bf16", "fp16", "fp32"] = "bf16"
    compile: bool = False  # torch.compile for training steps, not evaluation; faster, but a slow start
    seed: int = 1


class EvalConfig(_Section):
    metric: Literal["cosine", "euclidean"] = "cosine"
    rerank: bool = False
    batch_size: PositiveInt = 100  # changes speed and memory, and results only by rounding
    every: NonNegativeInt = 0  # epochs between evaluations while training; 0 is only at the end


class Config(_Section):
    """Everything that defines one training run."""

    model: ModelConfig = ModelConfig()
    losses: list[LossConfig] = [
        LossConfig(name="cross_entropy", label_smoothing=0.1),
        LossConfig(name="triplet", margin=0.3),
    ]
    data: DataConfig = DataConfig()
    optim: OptimConfig = OptimConfig()
    train: TrainConfig = TrainConfig()
    eval: EvalConfig = EvalConfig()


def recipe_names() -> list[str]:
    """Returns the names of the configs that come with the library, sorted."""
    return sorted(file.stem for file in _RECIPES.glob("*.yaml"))


def load_config(path: str | Path, overrides: Iterable[str] = ()) -> Config:
    """Reads a YAML file and applies ``key.path=value`` overrides to it.

    Args:
        path: a file, or the name of a recipe that comes with the library, such as
            ``market1501_resnet50``. If there are both, the file is read.

    Raises:
        FileNotFoundError: if there is neither. The message lists the recipes.
        pydantic.ValidationError: naming each key that is unknown or has a wrong value.
    """
    file = Path(path)
    if not file.is_file():
        names = recipe_names()
        if str(path) not in names:
            raise FileNotFoundError(f"There is no config file {path}, and no recipe of that name: {', '.join(names)}")
        file = _RECIPES / f"{path}.yaml"
    try:
        with open(file, encoding="utf-8") as stream:  # given the stream, YAML errors name the file
            data = _parse_yaml(stream)
    except UnicodeDecodeError as error:
        raise ValueError(f"{path} is not a YAML file, because it is not text") from error
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping, got {type(data).__name__}")
    return Config.model_validate(apply_overrides(data, overrides))


def save_config(config: Config, path: str | Path) -> None:
    """Writes every value of ``config`` as YAML, for :func:`~pi_torchreid.load_config` to read back.

    A file that is already there is replaced only once the new one is complete.
    """
    text = yaml.dump(config.model_dump(mode="json"), Dumper=_Dumper, sort_keys=False, allow_unicode=True)
    replace_file(path, lambda file: file.write_text(text, encoding="utf-8"))


def apply_overrides(data: dict[str, Any], overrides: Iterable[str]) -> dict[str, Any]:
    """Returns a copy of ``data`` with overrides such as ``optim.lr=3e-4`` applied.

    Values are read as YAML. A number in the path is a position in a list, as in
    ``losses.1.margin=0.5``, which must be in ``data``: default lists are not. Other keys
    that are missing are added, so that validation can report a misspelt one together with
    the rest.
    """
    data = _separate(data)
    for override in overrides:
        path, separator, text = override.partition("=")
        keys = path.split(".")
        if not separator or not all(keys):
            raise ValueError(f"Overrides look like key.path=value, got {override!r}. {_LIST_HINT}")
        try:
            value = _parse_yaml(text)
        except yaml.MarkedYAMLError as error:
            raise ValueError(
                f"{override!r}: what follows the = is not valid YAML: {error.problem}. {_LIST_HINT}"
            ) from error

        node: Any = data
        for depth, key in enumerate(keys):
            parent = ".".join(keys[:depth])
            if isinstance(node, list):
                if not key.isdecimal() or int(key) >= len(node):
                    raise ValueError(f"{override!r}: {parent} is a list of {len(node)}, so {key!r} is not in it")
                key = int(key)
            elif parent and not node and key.isdecimal():
                raise ValueError(
                    f"{override!r}: {parent} is not in the config file, and items of a default list cannot be "
                    f"changed one by one. Give the whole list, in the file or as {parent}=[...]"
                )
            elif not isinstance(node, dict):
                raise ValueError(f"{override!r}: {parent} is {node!r}, which has no keys")
            if depth == len(keys) - 1:
                node[key] = value
            elif isinstance(node, dict):
                # A section left empty in YAML is None.
                if node.get(key) is None:
                    node[key] = {}
                node = node[key]
            else:
                node = node[key]
    return data


def _separate(value: Any) -> Any:
    """Copies nested data. Unlike ``deepcopy``, it gives each YAML alias a copy of its own."""
    if isinstance(value, dict):
        return {key: _separate(item) for key, item in value.items()}
    return [_separate(item) for item in value] if isinstance(value, list) else value


class _Loader(yaml.SafeLoader):
    """Safe YAML that also reads ``3e-4`` and ``1.5e3`` as numbers, and refuses repeated keys.

    PyYAML reads the former as text, and keeps only the last of the latter.
    """

    # Checked here because construct_mapping also sees keys merged with "<<", which may repeat.
    def compose_mapping_node(self, anchor: str | None) -> yaml.MappingNode:
        node = super().compose_mapping_node(anchor)
        lines: dict[tuple[str, str], int] = {}
        for key, _ in node.value:
            if isinstance(key, yaml.ScalarNode):
                line = key.start_mark.line + 1
                if (key.tag, key.value) in lines:
                    first = lines[key.tag, key.value]
                    raise yaml.composer.ComposerError(
                        None, None, f"{key.value!r} is given twice, first on line {first}", key.start_mark
                    )
                lines[key.tag, key.value] = line
        return node


class _Dumper(yaml.SafeDumper):
    """Quotes text that :class:`_Loader` would otherwise read as a number, such as ``3e-4``."""


for _class in (_Loader, _Dumper):
    _class.add_implicit_resolver(
        "tag:yaml.org,2002:float",
        re.compile(r"^[-+]?(\.[0-9]+|[0-9]+(\.[0-9]*)?)[eE][-+]?[0-9]+$"),
        list("-+.0123456789"),
    )


def _parse_yaml(text: str | TextIO) -> Any:
    return yaml.load(text, _Loader)
