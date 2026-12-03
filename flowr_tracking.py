"""Live metrics for FLOWR.root finetuning.

build_tools/patch_flowr.py makes flowr/finetune.py call `flowr_tracking.attach(trainer, args)` just before `trainer.fit`.
This is the same hook point the built-in wrapper used for its checkpoint recorder (a callback appended to
`trainer.callbacks`), so upstream's trainer is not otherwise touched.

The model logs `train-<component>` per step, `lr-<optimizer>` through LearningRateMonitor, and `val-<metric>` every
`--val_check_epochs` epochs (generation metrics, PoseBusters checks, `val-pb-validity`). They are reported as
`train/<component>`, `train/lr`, `val/<metric>` (dashes become underscores: `val/pb_validity`) and `epoch`.

No checkpoint is recorded here: which checkpoint ships is decided once, at the end, by the built-in tool's conservative
selector (train.py), not by "best so far on the platform's objective".
"""

from __future__ import annotations

import sys

import tm_track

FULL_RESOLUTION_STEPS = 500  # the first points of a series are all kept, then every 10th (the UI keeps 20,000)
DECIMATE = 10


def rename(raw: object) -> str | None:
    """The reported name of a Lightning `callback_metrics` key, or None for keys that are not reported."""
    key = str(raw)
    if key.startswith("train-"):
        return "train/" + key[len("train-"):].replace("-", "_")
    if key.startswith("val-"):
        return "val/" + key[len("val-"):].replace("-", "_")
    if key.startswith("lr"):
        return "train/lr"
    return None


class Reporter:
    """The callback's logic, separate from the Lightning base class so it can be tested without it."""

    def __init__(self) -> None:
        self.train_points = 0

    def _collect(self, trainer: object) -> dict:
        out: dict = {}
        for raw, value in dict(getattr(trainer, "callback_metrics", {}) or {}).items():
            name = rename(raw)
            if name is not None:
                out[name] = value
        return out

    def on_train_batch_end(self, trainer: object) -> None:
        self.train_points += 1
        if self.train_points > FULL_RESOLUTION_STEPS and self.train_points % DECIMATE:
            return
        metrics = {k: v for k, v in self._collect(trainer).items() if k.startswith("train/")}
        tm_track.log(metrics, step=int(getattr(trainer, "global_step", 0)))

    def on_validation_end(self, trainer: object) -> None:
        if getattr(trainer, "sanity_checking", False):
            return
        metrics = {k: v for k, v in self._collect(trainer).items() if k.startswith("val/")}
        metrics["epoch"] = getattr(trainer, "current_epoch", None)
        tm_track.log(metrics, step=int(getattr(trainer, "global_step", 0)))


def attach(trainer: object, args: object = None) -> None:
    """Append the reporting callback to the trainer. Never raises: tracking must not end a training run."""
    try:
        try:
            from lightning.pytorch import Callback
        except ImportError:  # only in tests without Lightning
            Callback = object
        reporter = Reporter()

        class TamarindTracking(Callback):
            def on_train_batch_end(self, trainer, pl_module, *a, **k):
                reporter.on_train_batch_end(trainer)

            def on_validation_end(self, trainer, pl_module, *a, **k):
                reporter.on_validation_end(trainer)

        trainer.callbacks.append(TamarindTracking())
    except Exception as exc:  # noqa: BLE001
        print(f"[flowr_tracking] could not attach: {exc}", file=sys.stderr, flush=True)
