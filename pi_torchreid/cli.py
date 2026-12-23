"""The ``pi-torchreid`` command. Each subcommand is a thin layer over a Python function.

What a program may want to read goes to stdout: results as one line of JSON, or names one per
line. Messages go to stderr, and those of a training run also to ``train.log`` in its folder.

Exit codes: 0 for success, 1 for an error, 2 for wrong arguments, 130 after Ctrl-C.
"""

import argparse
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
import difflib
import json
import logging
from logging.handlers import MemoryHandler
import math
from pathlib import Path
import re
import shlex
import traceback
from typing import Any

from pydantic import ValidationError
import torch
import yaml

from pi_torchreid import registry
from pi_torchreid.benchmarking import benchmark
from pi_torchreid.checkpoint import load_model
from pi_torchreid.config import Config, apply_overrides, load_config, recipe_names
from pi_torchreid.evaluation import evaluate
from pi_torchreid.export import export_onnx
from pi_torchreid.extraction import extract
from pi_torchreid.legacy import ARCHITECTURES, convert_torchreid
from pi_torchreid.model import pick_device
from pi_torchreid.registry import construct
from pi_torchreid.training import resume, train
from pi_torchreid.transforms import TransformPipeline

__all__ = ["main"]

# The overrides that each command uses. Others would change nothing, so they are errors.
_EVAL_USES = (
    *("data.root", "data.test", "data.eval_transforms", "data.workers"),
    *("eval.metric", "eval.rerank", "eval.batch_size", "train.seed"),
)
_BENCHMARK_USES = (
    *("model.input_size", "model.backbone", "model.head", "losses", "optim"),
    *("train.batch_size", "train.precision", "train.compile", "train.trainer"),
)
_BENCHMARK_IGNORES = ("optim.lr", "optim.backbone_lr")  # it sets all rates to 0

_LISTS: dict[str, Callable[[], Iterable[str]]] = {
    "backbones": registry.BACKBONES.names,
    "heads": registry.HEADS.names,
    "losses": registry.LOSSES.names,
    "datasets": registry.DATASETS.names,
    "transforms": registry.TRANSFORMS.names,
    "trainers": registry.TRAINERS.names,
    "recipes": recipe_names,
}

_FILE_ERRORS = (FileNotFoundError, FileExistsError, PermissionError, IsADirectoryError, NotADirectoryError)

logger = logging.getLogger("pi_torchreid")  # not __name__, because all messages of the library pass through it


def main(arguments: Sequence[str] | None = None) -> int:
    """Runs one command, by default that of ``sys.argv``, and returns its exit code."""
    parser = _parser()
    args, rest = parser.parse_known_args(arguments)
    # argparse takes no more overrides once an option has followed the first ones.
    if rest and (not hasattr(args, "overrides") or any(text.startswith("-") for text in rest)):
        parser.error(f"unrecognized arguments: {' '.join(rest)}")
    if rest:
        args.overrides += rest

    with _messages_on_stderr():
        try:
            args.run(args)
        except KeyboardInterrupt as stop:
            logger.warning(f"Stopped. {stop}".rstrip())
            return 130
        except Exception as error:
            if not _is_mistake(error):
                logger.critical("Unexpected error", exc_info=True)
            else:
                logger.error("%s", _explain(error))
            return 1
    return 0


# --- commands ------------------------------------------------------------------------


def _train(args: argparse.Namespace) -> None:
    if args.resume:
        if args.overrides or args.run_dir:
            raise ValueError(
                "--resume continues a run in its own folder and with its own settings, so it takes no overrides and no "
                f"--run-dir. Some settings can be changed in {args.resume.parent / 'config.yaml'}, such as data.root"
            )
        run_dir = args.resume.parent
    else:
        config = load_config(args.config, args.overrides)
        run_dir = args.run_dir or Path("runs", Path(args.config).stem)

    # Holds messages back until the run starts, because a mistake must not leave a file.
    log_file = MemoryHandler(capacity=1)
    logger.addHandler(log_file)

    def open_log_file() -> None:
        run_dir.mkdir(parents=True, exist_ok=True)
        file = logging.FileHandler(run_dir / "train.log", encoding="utf-8")  # appends, for a resumed run
        file.setFormatter(_FORMAT)
        log_file.setTarget(file)

    try:
        if args.resume:
            results = resume(args.resume, device=args.device, before_run=open_log_file)
        else:
            results = train(config, run_dir, device=args.device, before_run=open_log_file)
    except KeyboardInterrupt:
        state = run_dir / "last.pt"
        if state.exists():
            command = ["pi-torchreid", "train", "--resume", str(state)]
            command += ["--device", str(args.device)] if args.device else []
            advice = f"Continue after the last finished epoch with: {shlex.join(command)}"
        else:
            advice = "No epoch was finished, so there is nothing to resume. The same command starts again"
        raise KeyboardInterrupt(advice) from None
    _print_results(results)


def _evaluate(args: argparse.Namespace) -> None:
    _check_overrides("eval", args.overrides, _EVAL_USES)
    model, header = load_model(args.weights)
    config = Config.model_validate(apply_overrides(header.config.model_dump(mode="json"), args.overrides))
    if not config.data.test:
        raise ValueError("data.test is empty. Name at least one dataset, as in data.test=[market1501]")
    _print_results(evaluate(model.to(pick_device(args.device)), config))


def _extract(args: argparse.Namespace) -> None:
    model, header = load_model(args.weights)
    extract(
        model.to(pick_device(args.device)),
        args.images,
        args.out,
        metric=header.metric,
        batch_size=args.batch_size,
        workers=args.workers,
        precision=args.precision,
    )


def _export(args: argparse.Namespace) -> None:
    model, header = load_model(args.weights)
    export_onnx(model, args.out, metric=header.metric)


def _convert(args: argparse.Namespace) -> None:
    names = ("input_size", "mean", "std", "metric")
    convert_torchreid(args.checkpoint, args.arch, args.out, **{name: getattr(args, name) for name in names})


def _benchmark(args: argparse.Namespace) -> None:
    _check_overrides("benchmark", args.overrides, _BENCHMARK_USES, _BENCHMARK_IGNORES)
    config = load_config(args.config, args.overrides)
    logger.info("Measuring on random images, which takes up to a minute")
    result = benchmark(config, device=args.device)
    memory = result["training_memory_gb"]
    logger.info(
        "On %s in %s, with batches of %d images of %dx%d:\n%s",
        *(result["device"], result["precision"], result["batch_size"], *result["input_size"]),
        "\n".join(
            (
                f"  training    {result['training_images_per_second']:8.0f} images/s",
                f"  memory      {'-' if memory is None else f'{memory:.1f}':>8} GB while training",
                f"  inference   {result['inference_images_per_second']:8.0f} images/s",
                f"  parameters  {result['parameters'] / 1e6:8.1f} M",
                f"  embedding   {result['embedding_size']:8d} numbers",
            )
        ),
    )
    print(json.dumps(result))


def _list(args: argparse.Namespace) -> None:
    print("\n".join(_LISTS[args.kind]()))


def _check_overrides(command: str, overrides: Iterable[str], used: Sequence[str], ignored: Sequence[str] = ()) -> None:
    for override in overrides:
        key, separator, _ = override.partition("=")
        if not separator:  # half of a list, for example, which apply_overrides explains
            continue
        if key in ignored or not f"{key}.".startswith(tuple(f"{name}." for name in used)):
            but = f", but not {' and '.join(ignored)}" if ignored else ""
            raise ValueError(f"{key} has no effect in {command}, which only uses {', '.join(used)}{but}")


def _print_results(results: Mapping[str, Mapping[str, float]]) -> None:
    """Prints dataset -> metric -> value. JSON has no NaN or infinity, so they become null."""
    print(
        json.dumps(
            {
                dataset: {metric: value if math.isfinite(value) else None for metric, value in scores.items()}
                for dataset, scores in results.items()
            }
        )
    )


# --- messages ------------------------------------------------------------------------

_FORMAT = logging.Formatter("%(asctime)s %(levelname)-8s %(message)s", "%Y-%m-%d %H:%M:%S")


@contextmanager
def _messages_on_stderr() -> Iterator[None]:
    """Shows the library's messages, once each. Afterwards logging is as it was, for a caller in Python."""
    before = logger.handlers, logger.level, logger.propagate
    terminal = logging.StreamHandler()
    terminal.setFormatter(_FORMAT)
    logger.handlers, logger.propagate = [terminal], False
    logger.setLevel(logging.INFO)
    try:
        yield
    finally:
        for handler in logger.handlers:
            if isinstance(handler, MemoryHandler) and handler.target:
                handler.target.close()
            handler.close()
        logger.handlers, logger.propagate = before[0], before[2]
        logger.setLevel(before[1])


def _is_mistake(error: Exception) -> bool:
    """Tells an error whose message says what to change from a defect, which needs its traceback.

    The library raises ``ValueError`` and ``TypeError`` for wrong input, but Python and other
    packages raise them for defects too, such as a layer that gets a wrong shape. A mistake is
    what a ``raise`` statement reports in this library, or in a component that refuses its
    options while it is built. Transforms may also do so when they are tried out.
    """
    if isinstance(error, (*_FILE_ERRORS, ValidationError, yaml.YAMLError, torch.cuda.OutOfMemoryError)):
        return True
    if _from_worker(error):
        return isinstance(error, OSError)  # such as a damaged image
    if not isinstance(error, (ValueError, TypeError, OSError, ImportError, MemoryError, FloatingPointError)):
        return False
    frames = traceback.extract_tb(error.__traceback__)
    if not (frames[-1].line or "").startswith("raise "):
        return False
    if Path(frames[-1].filename).is_relative_to(Path(__file__).parent):
        return True
    names = [frame.name for frame in reversed(frames)]  # the innermost call first
    if TransformPipeline.try_out.__name__ in names:
        return True
    calls = names.index("_call_impl") if "_call_impl" in names else len(names)  # how PyTorch runs a module
    return construct.__name__ in names[:calls]


def _from_worker(error: Exception) -> bool:
    return "\nOriginal Traceback" in str(error)  # PyTorch puts it into the message


def _explain(error: Exception) -> str:
    if isinstance(error, ValidationError):
        return "The config is not valid:\n" + "\n".join(f"  {_explain_key(detail)}" for detail in error.errors())
    if isinstance(error, torch.cuda.OutOfMemoryError):
        return f"The GPU has too little memory left. Use smaller batches or images. {error}"
    if _from_worker(error):
        return str(error).strip().rpartition(f"\n{type(error).__name__}: ")[2]
    return str(error) or type(error).__name__


def _explain_key(detail: Mapping[str, Any]) -> str:
    key = ".".join(map(str, detail["loc"]))
    if detail["type"] != "extra_forbidden":
        given = "" if detail["type"] == "missing" else f", got {detail['input']!r}"
        advice = f". Write [{detail['input']}]" if detail["type"] == "list_type" else ""
        return f"{key}: {detail['msg']}{given}{advice}"
    close = difflib.get_close_matches(key, _keys(Config().model_dump()), n=1)
    return f"{key}: there is no such key" + (f". Did you mean {close[0]}?" if close else "")


def _keys(values: Mapping[str, Any], prefix: str = "") -> Iterator[str]:
    for key, value in values.items():
        yield f"{prefix}{key}"
        if isinstance(value, dict):
            yield from _keys(value, f"{prefix}{key}.")


# --- arguments -----------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pi-torchreid", description="Train, evaluate and use object re-identification models."
    )
    commands = parser.add_subparsers(title="commands", metavar="COMMAND", required=True)

    def command(name: str, run: Callable[[argparse.Namespace], None], text: str, **options: Any) -> Any:
        added = commands.add_parser(name, help=text, description=text, allow_abbrev=False, **options)
        added.set_defaults(run=run)
        return added

    training = command("train", _train, "Train a model, or continue a run that was interrupted.")
    source = training.add_mutually_exclusive_group(required=True)
    _add_config(source)
    source.add_argument("--resume", type=Path, metavar="FILE", help="last.pt of the run to continue")
    training.add_argument(
        "--run-dir", type=Path, metavar="DIR", help="new folder for the run (default: runs/ and the name of the config)"
    )
    _add_overrides(training, "optim.lr=1e-4")

    evaluation = command("eval", _evaluate, "Score a model on test datasets, by default those of its config.")
    _add_weights(evaluation)
    _add_overrides(evaluation, "'data.test=[msmt17]'")

    extraction = command("extract", _extract, "Embed a folder of images into a file that NumPy can read.")
    _add_weights(extraction)
    extraction.add_argument("--images", type=Path, required=True, metavar="DIR", help="searched with its subfolders")
    extraction.add_argument("--out", type=Path, required=True, metavar="FILE", help=".npz file to write or replace")
    extraction.add_argument("--precision", choices=("fp32", "bf16", "fp16"), default="fp32", help="default: fp32")
    extraction.add_argument("--batch-size", type=_positive, default=100, metavar="N", help="default: 100")
    extraction.add_argument(
        "--workers", type=_not_negative, default=8, metavar="N", help="processes that read images (default: 8)"
    )

    export = command("export", _export, "Write a model as an ONNX file, for programs without PyTorch.")
    _add_weights(export)
    export.add_argument("--out", type=Path, required=True, metavar="FILE", help=".onnx file to write or replace")

    conversion = command("convert", _convert, "Convert an old torchreid checkpoint to a model.safetensors.")
    conversion.add_argument("checkpoint", type=Path, help="the old file, such as model.pth.tar-60")
    conversion.add_argument(
        "--arch", required=True, choices=sorted(ARCHITECTURES), metavar="NAME", help="its model: %(choices)s"
    )
    conversion.add_argument(
        "--out", type=Path, required=True, metavar="FILE", help=".safetensors file to write or replace"
    )
    conversion.add_argument(
        "--input-size", type=_positive, nargs=2, metavar=("HEIGHT", "WIDTH"), help="default: 256 128"
    )
    for name in ("mean", "std"):
        conversion.add_argument(f"--{name}", type=float, nargs=3, metavar=("R", "G", "B"), help="default: ImageNet's")
    conversion.add_argument("--metric", choices=("cosine", "euclidean"), help="default: euclidean")

    speed = command("benchmark", _benchmark, "Measure speed and memory of a config, without a dataset.")
    _add_config(speed, required=True)
    _add_overrides(speed, "train.batch_size=32")

    listing = command("list", _list, "Print the names that a config can use, also those of installed plugins.")
    listing.add_argument("kind", choices=_LISTS)

    for subparser in (training, evaluation, extraction, speed):
        subparser.add_argument(
            "--device", type=_device, help="such as cpu or cuda:1 (default: the first GPU, or the CPU if there is none)"
        )
    return parser


def _add_config(parser: Any, **options: Any) -> None:
    text = "YAML file, or the name of a recipe; see 'pi-torchreid list recipes'"
    parser.add_argument("--config", metavar="FILE_OR_RECIPE", help=text, **options)


def _add_weights(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--weights", type=Path, required=True, metavar="FILE", help="model.safetensors to use")


def _add_overrides(parser: argparse.ArgumentParser, example: str) -> None:
    parser.add_argument("overrides", nargs="*", metavar="key=value", help=f"change the config, as in {example}")


def _device(text: str) -> torch.device:
    try:
        torch.empty(1, device=text)
    except Exception as error:  # each kind of device has its own
        reason = re.split(r"\n|\. ", str(error))[0]  # what follows can fill a screen
        raise argparse.ArgumentTypeError(f"{text!r} cannot be used here: {reason}") from error
    return torch.device(text)


def _positive(text: str) -> int:
    if int(text) < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return int(text)


def _not_negative(text: str) -> int:
    if int(text) < 0:
        raise argparse.ArgumentTypeError("must not be negative")
    return int(text)
