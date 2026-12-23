"""Training a model from a config, and continuing an interrupted run.

A run lives in one folder:

- ``config.yaml``: the config with every value filled in, written at the start.
- ``last.pt``: the state after the last finished epoch, to resume from.
- ``model.safetensors``: the model after the last epoch, with its results. It appears when
  the run ends, and is the only file meant for sharing: the others name local paths, and
  TensorBoard's name the computer.
- ``events.out.tfevents.*``: metrics for TensorBoard.
- ``train.log``: messages, if the command line started the run.
- ``.lock``: empty. A process that trains here locks it, and never deletes it.

No epoch is chosen by its results, because they come from the test datasets: the best of many
epochs would look better than the model is on new data.
"""

from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
import datetime
import logging
import math
import os
from pathlib import Path
import random
import time
from typing import Any

try:
    import fcntl
except ImportError:  # on Windows
    fcntl = None

import numpy as np
import torch
from torch import Tensor, nn

from pi_torchreid.checkpoint import TrainingState, load_training_state, save_model, save_training_state
from pi_torchreid.config import Config, load_config, save_config
from pi_torchreid.datasets.base import Dataset
from pi_torchreid.datasets.build import TrainingData, check_test_images, load_test_datasets, load_training_data
from pi_torchreid.evaluation import evaluate
from pi_torchreid.evaluation.evaluator import check_evaluation
from pi_torchreid.loading import TrainingLoader, to_device
from pi_torchreid.model import ReIDModel, autocast, build_model, check_precision, pick_device, set_memory_format
from pi_torchreid.optimizer import build_optimizer
from pi_torchreid.registry import LOSSES, TRAINERS, unused_name
from pi_torchreid.samplers import build_sampler
from pi_torchreid.schedule import set_learning_rates
from pi_torchreid.transforms import build_transforms
from pi_torchreid.types import Batch, Item, ReIDOutput

__all__ = ["Trainer", "resume", "train"]

_CONFIG, _STATE, _MODEL, _LOCK = "config.yaml", "last.pt", "model.safetensors", ".lock"

# Healthy fp16 training settles far above this loss scale, so gradients that still overflow
# here come from a fault that skipping steps cannot repair.
_MIN_LOSS_SCALE = 1.0

# What may differ when a run is resumed, because the trained weights do not depend on it.
_MAY_CHANGE = ("data.root", "data.workers", "data.test", "data.eval_transforms", "eval", "train.compile")

_PROGRESS_EVERY = 30  # seconds between messages within an epoch
_NOTICEABLE_WAIT = 0.1  # share of an epoch

logger = logging.getLogger(__name__)


@TRAINERS.register("standard")
class Trainer:
    """Trains a model with a weighted sum of losses.

    Another trainer is registered in ``TRAINERS``, built with the same arguments and used
    through :meth:`run`. It may be a subclass that replaces some of the methods below. This
    interface is unstable: it may change until a method with its own trainer has used it.

    - :meth:`load_data` and the ``build_*`` methods make the parts. The constructor calls each
      once, in the order in which they are listed.
    - :meth:`start_epoch` decides what is trained, :meth:`training_step` handles one batch,
      with :meth:`compute_losses` and :meth:`optimize`, and :meth:`train_epoch` is the loop.
    - :meth:`log`, :meth:`save` and :meth:`evaluate` are called by :meth:`run`.

    The constructor builds everything a run needs, also for evaluating, so that a mistake in
    the config or a missing dataset is reported at once, before anything is written. It
    refuses to train on the query images of a test dataset.

    Args:
        run_dir: the folder of the run.
        state: a run to continue.
        device: by default the first GPU, or the CPU if there is none.

    Attributes:
        epoch: finished epochs.
        model: the plain model, for saving and evaluating.
        training_model: what a training step calls: ``model``, or its compiled form.
        losses: name -> loss and its weight.
        images: a text that identifies the training images, to compare when resuming.

    Raises:
        ValueError: if the device cannot train in ``train.precision``: ``fp16`` needs a GPU,
            and ``bf16`` a CPU or a GPU that supports it natively.
    """

    def __init__(
        self,
        config: Config,
        run_dir: str | Path,
        *,
        state: TrainingState | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        self.config = config
        self.run_dir = Path(run_dir)
        self.device = pick_device(device)
        self.epoch = 0
        self.step = 0  # within the epoch
        self.writer: Any = None
        self._warned_about_waiting = False
        check_precision(config.train.precision, self.device)
        if state is None:
            _seed_everything(config.train.seed)

        data, self.test_datasets = self.load_data()
        self.num_classes = data.num_classes
        self.images = data.fingerprint(config.data.root)
        if state is not None and state.header.num_classes != data.num_classes:
            raise ValueError(
                f"The run was trained on {state.header.num_classes} individuals, but its datasets now have "
                f"{data.num_classes}. It can only continue with the same training images"
            )
        if state is not None and state.images not in (None, self.images):
            raise ValueError(
                f"The run was trained on {state.images}, but its datasets now have {self.images}. The code in brackets "
                "stands for file names, labels and order. It can only continue with the same training images"
            )
        self.model = self.build_model() if state is None else state.model
        check_evaluation(config, self.model.preprocess.size, self.test_datasets)
        # Buffers can be infinite on purpose, such as an attention mask.
        weights = dict(self.model.named_parameters())
        self._must_stay_finite = [
            name
            for name, value in self.model.state_dict().items()
            if value.is_floating_point() and (name in weights or value.isfinite().all())
        ]
        self.model.to(self.device).train()
        set_memory_format(self.model)
        self.training_model = torch.compile(self.model) if config.train.compile else self.model
        # Noted before anything is frozen: a head or backbone may keep weights fixed for good.
        self._trainable_backbone = [p for p in self.model.backbone.parameters() if p.requires_grad]

        self.losses = self.build_losses()
        self.optimizer = self.build_optimizer()
        self.scaler = torch.amp.GradScaler(self.device.type) if config.train.precision == "fp16" else None
        self.loader = self.build_loader(data.items)
        if state is not None:  # last, because building may use random numbers
            state.restore(self.optimizer, self.scaler, self._loss_modules())
            self.epoch = state.epoch

    # --- parts ---------------------------------------------------------------------------

    def load_data(self) -> tuple[TrainingData, dict[str, Dataset]]:
        """Reads which images there are to train on, and the test datasets by name."""
        data = load_training_data(self.config.data)
        test_datasets = load_test_datasets(self.config.data)
        check_test_images(data, test_datasets)
        return data, test_datasets

    def build_model(self) -> ReIDModel:
        """Makes the model of a new run. A resumed run takes it from ``last.pt`` instead."""
        return build_model(self.config.model, self.num_classes)

    def build_losses(self) -> dict[str, tuple[nn.Module, float]]:
        """Makes the losses in ``config.losses``.

        They may keep something between steps, such as running averages, if it is in buffers:
        those are saved in ``last.pt``.

        Returns:
            Name -> loss and weight. A name that is used again becomes ``<name>_2``.
        """
        losses: dict[str, tuple[nn.Module, float]] = {}
        for entry in self.config.losses:
            loss = LOSSES.build(entry.name, **entry.options)
            if not isinstance(loss, nn.Module):
                raise TypeError(f"Loss {entry.name!r} must be a torch.nn.Module, got {type(loss).__name__}")
            if next(loss.parameters(), None) is not None:
                raise ValueError(
                    f"Loss {entry.name!r} has weights, which would be neither trained nor saved. They belong in the head"
                )
            name = unused_name(entry.name, {*losses, "total"})
            losses[name] = loss.to(self.device), entry.weight
        if not losses:
            raise ValueError("losses is empty; name at least one")
        return losses

    def build_optimizer(self) -> torch.optim.Optimizer:
        """Makes the optimiser, after the model is on its device."""
        return build_optimizer(self.model, self.config.optim)

    def build_loader(self, items: Sequence[Item]) -> TrainingLoader:
        """Makes the loader of the training images."""
        data, train = self.config.data, self.config.train
        return TrainingLoader(
            items,
            build_sampler(data.sampler, items, train.batch_size, train.seed),
            self.model.preprocess,
            build_transforms(data.transforms, self.model.preprocess.size),
            workers=data.workers,
            seed=train.seed,
            pin_memory=self.device.type == "cuda",
        )

    # --- the run -------------------------------------------------------------------------

    def run(self) -> dict[str, dict[str, float]]:
        """Trains the epochs that are left and returns the final results.

        After each epoch: log, save ``last.pt``, then evaluate if ``eval.every`` divides the
        number of finished epochs. After the last epoch: always evaluate, then save
        ``model.safetensors`` with the results. A finished run that is resumed only does
        this last part. If there are no test datasets, results are empty.

        An evaluation changes neither the model nor the random state, so ``eval.every`` does
        not influence training. If a run stops during one of these, resuming goes on with the
        next epoch.
        """
        from torch.utils.tensorboard import SummaryWriter  # slow to import

        config = self.config
        self.run_dir.mkdir(parents=True, exist_ok=True)
        file = self.run_dir / _CONFIG
        if not self.epoch or not file.exists() or load_config(file) != config:  # keeps comments when resuming
            save_config(config, file)
        # TensorBoard drops what an interrupted run logged from this epoch on.
        self.writer = SummaryWriter(str(self.run_dir), purge_step=self.epoch + 1)
        self._log_settings()
        if self.epoch == config.train.epochs:
            logger.info("All %d epochs are finished", self.epoch)
        else:
            compiled = ". Training steps use torch.compile, evaluation does not" if config.train.compile else ""
            epochs = f"epochs {self.epoch + 1} to {config.train.epochs}"
            logger.info("Training on %s in %s, %s%s", self.device, config.train.precision, epochs, compiled)
        try:
            while self.epoch < config.train.epochs:
                with repeatable_convolutions():
                    values = self.train_epoch()
                self.epoch += 1
                self.log(self.epoch, values)
                self.save()
                if config.eval.every and self.epoch % config.eval.every == 0 and self.epoch < config.train.epochs:
                    self.evaluate()
            results = self.evaluate()
            save_model(self.run_dir / _MODEL, self.model, config, self.num_classes, results=results)
            logger.info("Saved the model, with its results, to %s", self.run_dir / _MODEL)
        finally:
            self.writer.close()
        return results

    def start_epoch(self) -> None:
        """Puts the model in train mode, with the backbone frozen or not.

        For the first ``freeze_backbone_epochs`` epochs the backbone gets no gradients and
        stays in eval mode, so that its batch-norm statistics do not change. Afterwards,
        exactly the weights that were trainable before are trainable again. Which of the two
        applies follows from the epoch, also when resuming.
        """
        frozen = self.epoch < self.config.train.freeze_backbone_epochs
        self.model.train()
        if frozen:
            self.model.backbone.eval()
        for parameter in self._trainable_backbone:
            parameter.requires_grad_(not frozen)

    def train_epoch(self) -> dict[str, float]:
        """Trains one epoch and returns what to log.

        Raises:
            FloatingPointError: if a loss, or a weight after the last step, is not finite.
                ``last.pt`` is then still that of the epoch before.
        """
        self.start_epoch()
        config = self.config.train
        batches = self.loader.epoch(self.epoch)
        steps = len(batches)
        sums: dict[str, float] = defaultdict(float)
        images = 0
        wait = _DataWait(self.device)
        start = reported = time.perf_counter()
        for self.step, batch in enumerate(wait.watch(batches)):
            set_learning_rates(self.optimizer, config, self.epoch + self.step / steps)
            for name, value in self.training_step(to_device(batch, self.device, self.model.preprocess)).items():
                sums[name] += value
            images += len(batch.pids)
            now = time.perf_counter()
            if now - reported > _PROGRESS_EVERY:
                reported = now
                done = self.step + 1
                speed = images / (now - start)
                loss = sums["loss/total"] / done
                logger.info(
                    "Epoch %d, step %d of %d: loss %.4g, %.0f images/s", self.epoch + 1, done, steps, loss, speed
                )
        self._check_weights()  # also waits for the GPU, so that the time is complete
        seconds = time.perf_counter() - start

        waits = wait.seconds()
        values = {name: total / steps for name, total in sums.items()}
        values |= {f"lr/{part}": rate for part, rate in self._rates("lr").items()}
        values |= {"speed/images_per_second": images / seconds, "speed/data_wait": sum(waits) / seconds}
        left = round(seconds * (config.epochs - self.epoch - 1))
        logger.info(
            "Epoch %d of %d: %s%s",
            self.epoch + 1,
            config.epochs,
            ", ".join(f"{name.removeprefix('speed/')} {value:.4g}" for name, value in values.items()),
            f"; {datetime.timedelta(seconds=left)} of training left" if left else "",
        )
        # More workers do not shorten the wait for the first batch, which can be most of a short epoch.
        share = sum(waits[1:]) / seconds
        if share > _NOTICEABLE_WAIT and not self._warned_about_waiting:
            self._warned_about_waiting = True
            logger.warning(
                "Training stood still for %.0f%% of the epoch, waiting for images. A higher data.workers (now %d; this "
                "machine has %s processor cores), smaller image files or fewer transforms would make it faster",
                100 * share,
                self.config.data.workers,
                os.cpu_count(),
            )
        return values

    def training_step(self, batch: Batch) -> dict[str, float]:
        """Trains on one batch, which is normalised and on the device. Returns what to average.

        Calls ``training_model(images)`` once, under autocast for ``train.precision``, and
        nothing else of the model. Losses are outside it, with autocast off and
        floating-point tensors of the output in float32.
        """
        with autocast(self.device, self.config.train.precision):
            output = self.training_model(batch.images)
        return self.optimize(self.compute_losses(_in_float32(output), batch))

    def compute_losses(self, output: ReIDOutput, batch: Batch) -> dict[str, Tensor]:
        """Returns scalars to log. ``loss/total``, the weighted sum, is what training minimises.

        The others are each loss before its weight, and the accuracy of the classifiers on
        this batch, averaged over them.
        """
        values = {}
        for name, (loss, _) in self.losses.items():
            value = values[f"loss/{name}"] = loss(output, batch)
            if not isinstance(value, Tensor) or value.ndim != 0:
                shape = list(value.shape) if isinstance(value, Tensor) else type(value).__name__
                raise ValueError(f"Loss {name!r} must return a scalar tensor, got {shape}")
        total = sum(weight * values[f"loss/{name}"] for name, (_, weight) in self.losses.items())
        if output.logits:
            right = [(logits.argmax(1) == batch.pids).float().mean() for logits in output.logits.values()]
            values["train/accuracy"] = torch.stack(right).mean()
        return {"loss/total": total, **values}

    def optimize(self, values: Mapping[str, Tensor]) -> dict[str, float]:
        """Changes the weights to lower ``loss/total``. Returns ``values`` as numbers.

        With ``fp16`` it scales the loss. A step whose gradients overflow is skipped, and the
        scale lowered. The learning rate follows the epoch, so it does not notice.

        Raises:
            FloatingPointError: before any weight changes, if ``loss/total`` is not finite; or
                if gradients still overflow when the scale has fallen below 1.
        """
        numbers = _Numbers(values)
        total = values["loss/total"]
        self.optimizer.zero_grad()
        (total if self.scaler is None else self.scaler.scale(total)).backward()
        result = numbers.read()
        if not math.isfinite(result["loss/total"]):
            message = f"The loss is not finite in epoch {self.epoch + 1}, step {self.step + 1}: {result}. "
            if self.scaler is not None:
                message += "The model's values may be too large for fp16; use bf16 or fp32"
            else:
                message += "Try a lower learning rate or a longer warmup"
                message += ". If only the triplet loss is nan, the batch showed a single individual"
            raise FloatingPointError(message)
        if self.scaler is None:
            self.optimizer.step()
            return result

        scale = self.scaler.get_scale()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        new_scale = self.scaler.get_scale()
        if new_scale < scale:
            where = f"epoch {self.epoch + 1}, step {self.step + 1}"
            if new_scale < _MIN_LOSS_SCALE:
                raise FloatingPointError(
                    f"Gradients are not finite in {where}, although the loss scale was already down to {scale:g}. "
                    "Training cannot continue in fp16; use bf16 or fp32"
                )
            logger.info("Gradients overflowed in %s: skipped it, loss scale %g -> %g", where, scale, new_scale)
        return result

    def evaluate(self) -> dict[str, dict[str, float]]:
        """Scores the model on the test datasets, logs the results and returns them."""
        # PyTorch keeps the memory of finished steps for more of the same. Beside it, the
        # evaluation may not fit, which some systems do not report but answer by becoming slow.
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        results = evaluate(self.model, self.config, self.test_datasets)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        self.log(
            self.epoch,
            {
                f"eval/{dataset}/{metric}": value
                for dataset, scores in results.items()
                for metric, value in scores.items()
            },
        )
        return results

    def save(self) -> None:
        """Writes ``last.pt``, replacing the one of the epoch before once it is complete."""
        save_training_state(
            self.run_dir / _STATE,
            self.model,
            self.config,
            self.num_classes,
            epoch=self.epoch,
            optimizer=self.optimizer,
            scaler=self.scaler,
            losses=self._loss_modules(),
            images=self.images,
        )

    def _log_settings(self) -> None:
        """Logs what matters most, in short. The rest is in the config file."""
        model, optim, train = self.config.model, self.config.optim, self.config.train
        options = ", ".join(f"{name}={value}" for name, value in model.backbone.options.items())
        backbone = f"{model.backbone.name} ({options})" if options else model.backbone.name
        logger.info(
            "Model: %s with head %s, %.1fM weights, input %dx%d, %s",
            *(backbone, model.head.name, sum(p.numel() for p in self.model.parameters()) / 1e6),
            *self.model.preprocess.size,
            f"continuing after epoch {self.epoch}" if self.epoch else f"starting from {model.init}",
        )
        rates = ", ".join(f"{rate:g} for the {part}" for part, rate in self._rates("initial_lr").items())
        logger.info(
            "Optimiser: %s, learning rate %s; batches of %d; losses: %s",
            *(optim.name, rates, train.batch_size, ", ".join(self.losses)),
        )
        logger.info("All settings are in %s", self.run_dir / _CONFIG)

    def _rates(self, key: str) -> dict[str, float]:
        """Returns the highest learning rate of the backbone and of the head."""
        rates: dict[str, float] = {}
        for group in self.optimizer.param_groups:
            if part := group.get("part"):  # a subclass may make groups without it
                rates[part] = max(rates.get(part, 0.0), group[key])
        return rates

    def _loss_modules(self) -> dict[str, nn.Module]:
        return {name: loss for name, (loss, _) in self.losses.items()}

    def log(self, epoch: int, values: Mapping[str, float]) -> None:
        """Sends values to TensorBoard, against the number of finished epochs.

        All metrics go through here, so a subclass can send them elsewhere. After each epoch
        they are averages over it:

        - ``loss/total``, and ``loss/<name>`` for each loss, before its weight. A name that
          is used again is ``loss/<name>_2``.
        - ``train/accuracy``: the share of training images that the classifiers got right.
        - ``lr/backbone`` and ``lr/head``: the highest rate of each at the last step.
        - ``speed/images_per_second``, and ``speed/data_wait``: the share of the epoch's time
          in which training stood still because a batch was not ready, from 0 to 1.

        After an evaluation: ``eval/<dataset>/<metric>``. When a run is resumed, what was
        logged for epochs after ``last.pt`` is replaced.
        """
        for name, value in values.items():
            self.writer.add_scalar(name, value, epoch)
        self.writer.flush()

    def _check_weights(self) -> None:
        """Finds gradients that overflowed in the last step, which no loss has shown yet."""
        state = self.model.state_dict()
        finite = torch.stack([state[name].isfinite().all() for name in self._must_stay_finite])
        if not finite.all():
            name = self._must_stay_finite[int(finite.int().argmin())]
            raise FloatingPointError(
                f"{name} is not finite after epoch {self.epoch + 1}. Try a lower learning rate or a longer warmup"
            )


def train(
    config: Config,
    run_dir: str | Path,
    *,
    device: torch.device | str | None = None,
    before_run: Callable[[], None] | None = None,
) -> dict[str, dict[str, float]]:
    """Runs the trainer that ``config.train.trainer`` names, in a new folder.

    Args:
        before_run: called once everything is built, so that only the first batch can still
            show a mistake in the config, and before the trainer writes its first file. The
            command line starts its log file here.

    Returns:
        Dataset name -> metric name -> value, as from :func:`pi_torchreid.evaluate`.

    Raises:
        FileExistsError: if ``run_dir`` holds a ``last.pt`` or ``model.safetensors``, or another
            process is training in it. The message suggests :func:`resume` or another folder.
    """
    _refuse_existing_run(run_dir)
    # Again once the folder is locked, because another process may have trained here by then.
    return _run(config, run_dir, None, device, before_run, lambda: _refuse_existing_run(run_dir))


def resume(
    path: str | Path, *, device: torch.device | str | None = None, before_run: Callable[[], None] | None = None
) -> dict[str, dict[str, float]]:
    """Continues the run whose ``last.pt`` is at ``path``, in the same folder.

    On the same machine and software, the result is that of a run that was never
    interrupted, except as far as the GPU's own operations differ from run to run, or a
    transform keeps state. Nothing is downloaded for the model.

    Settings come from the ``config.yaml`` beside it. Edit that file to move the data, or to
    change ``data.workers``, ``train.compile`` or what is evaluated. Any other change is an
    error, because the result would belong to neither config. ``before_run`` is as for
    :func:`train`.

    Raises:
        FileExistsError: if another process is training in the folder, or did since this was called.
        ValueError: if ``config.yaml`` changes a setting that training depends on, or the
            training images are not the same.
    """
    path = Path(path)
    before = _version(path)
    state = load_training_state(path)
    config = state.config
    file = path.parent / _CONFIG
    if file.exists():
        if not file.read_text(encoding="utf-8").strip():
            raise ValueError(f"{file} is empty. Delete it to continue with the settings in {path.name}")
        config = load_config(file)
        _check_changes(state.config, config, file)

    def refuse_newer_state() -> None:
        if _version(path) != before:
            raise FileExistsError(
                f"Another process has trained in {path.parent} since {path.name} was read. Resume again to continue "
                "from the newer one"
            )

    return _run(config, path.parent, state, device, before_run, refuse_newer_state)


def _run(
    config: Config,
    run_dir: str | Path,
    state: TrainingState | None,
    device: torch.device | str | None,
    before_run: Callable[[], None] | None,
    check_folder: Callable[[], None],
) -> dict[str, dict[str, float]]:
    trainer = TRAINERS.build(config.train.trainer, config, run_dir, state=state, device=device)
    with _claimed(Path(run_dir)):
        check_folder()
        if before_run is not None:
            before_run()
        return trainer.run()


def _refuse_existing_run(run_dir: str | Path) -> None:
    state = Path(run_dir, _STATE)
    if state.exists():
        raise FileExistsError(
            f"{run_dir} already holds a run. It can be resumed from {state}. For a new run, use another folder"
        )
    if Path(run_dir, _MODEL).exists():
        raise FileExistsError(f"{run_dir} already holds a {_MODEL}. Use another folder")


def _version(path: Path) -> tuple[int, int] | None:
    """Returns numbers that change whenever a file is replaced, or None if there is none."""
    try:
        status = path.stat()
    except OSError:
        return None
    return status.st_ino, status.st_mtime_ns


@contextmanager
def _claimed(run_dir: Path) -> Iterator[None]:
    """Keeps other processes from training in a folder, which would mix two runs.

    The system lets go of the lock when the process ends, however it ends, so a killed run can
    be started again at once. The file stays: if it were deleted, one process could lock the
    old file and another a new one. Windows, and file systems without locks, get no such
    protection.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    if fcntl is None:
        yield
        return
    path = run_dir / _LOCK
    with open(path, "w") as file:
        try:
            fcntl.lockf(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, PermissionError) as error:
            raise FileExistsError(
                f"Another process is training in {run_dir}. Use another folder, which is --run-dir on the command line"
            ) from error
        except OSError:
            logger.debug("%s cannot be locked", path, exc_info=True)
        yield


def _check_changes(old: Config, new: Config, file: Path) -> None:
    before, after = _flat(old.model_dump(mode="json")), _flat(new.model_dump(mode="json"))
    changed = [key for key in {**before, **after} if before.get(key) != after.get(key)]
    refused = [key for key in changed if not f"{key}.".startswith(tuple(f"{allowed}." for allowed in _MAY_CHANGE))]
    if refused:
        raise ValueError(
            f"{file} no longer has the {', '.join(refused)} that the run was started with. When resuming, only "
            f"{', '.join(_MAY_CHANGE)} may change. Undo the change, or start a new run; it can continue from finished "
            f"weights if model.init names a {_MODEL}"
        )
    if changed:
        logger.info("Changed since the run was started: %s", ", ".join(changed))


def _flat(values: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Turns ``{"a": {"b": 1}}`` into ``{"a.b": 1}``."""
    flat = {}
    for key, value in values.items():
        flat |= _flat(value, f"{prefix}{key}.") if isinstance(value, dict) else {f"{prefix}{key}": value}
    return flat


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)  # NumPy accepts no negative or larger seed
    torch.manual_seed(seed)


@contextmanager
def repeatable_convolutions() -> Iterator[None]:
    """Makes cuDNN choose the same, deterministic algorithms in every run.

    Otherwise fp32 training gives other weights each time. No loss of speed was measured.
    """
    cudnn = torch.backends.cudnn
    before = cudnn.benchmark, cudnn.deterministic
    cudnn.benchmark, cudnn.deterministic = False, True
    try:
        yield
    finally:
        cudnn.benchmark, cudnn.deterministic = before


def _in_float32(output: ReIDOutput) -> ReIDOutput:
    def convert(value: Tensor) -> Tensor:
        return value.float() if value.is_floating_point() else value

    streams = {
        name: {key: convert(value) for key, value in getattr(output, name).items()}
        for name in ("logits", "metric_features", "extras")
    }
    return replace(output, embedding=convert(output.embedding), **streams)


class _Numbers:
    """Brings scalars from the device to the CPU without making the GPU stand still.

    The copy is queued at once, right behind the forward pass. If the backward pass is queued
    before :meth:`read`, the CPU waits only for the forward pass, and the GPU always has work.
    Reading a value directly would wait until the queue is empty.
    """

    def __init__(self, values: Mapping[str, Tensor]) -> None:
        self._names = list(values)
        stacked = torch.stack([value.detach().float() for value in values.values()])
        self._event = None
        if stacked.is_cuda:
            self._numbers = torch.empty(len(stacked), pin_memory=True).copy_(stacked, non_blocking=True)
            self._event = torch.cuda.current_stream(stacked.device).record_event()
        else:
            self._numbers = stacked

    def read(self) -> dict[str, float]:
        if self._event is not None:
            self._event.synchronize()
        return dict(zip(self._names, self._numbers.tolist(), strict=True))


class _DataWait:
    """Measures how long the device stood still because the next batch was not ready.

    The time spent asking for a batch would be too much on a GPU, which is often still busy
    with the last step then. What counts is the part of it in which the GPU had finished. This
    is a low estimate, by up to a tenth of the time, for models so small that their steps
    take longer to launch than to calculate.
    """

    def __init__(self, device: torch.device) -> None:
        self._device = device
        self._waits: list[tuple[float, Any, Any]] = []  # time spent asking, and the GPU's clock around it

    def watch(self, batches: Iterable[Batch]) -> Iterator[Batch]:
        before, start = self._mark(), time.perf_counter()
        for batch in batches:
            self._waits.append((time.perf_counter() - start, before, self._mark()))
            yield batch
            before, start = self._mark(), time.perf_counter()

    def seconds(self) -> list[float]:
        """Returns the wait for each batch. The GPU must have finished its work."""
        if self._device.type != "cuda":
            return [asking for asking, _, _ in self._waits]
        return [min(asking, before.elapsed_time(after) / 1000) for asking, before, after in self._waits]

    def _mark(self) -> Any:
        if self._device.type != "cuda":
            return None
        event = torch.cuda.Event(enable_timing=True)
        event.record(torch.cuda.current_stream(self._device))
        return event
