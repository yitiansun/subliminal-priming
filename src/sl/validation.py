"""Validation loss during training: the loss on held-out rows of the run's own dataset, written to
`$SL_DATA/validation/{label}.json` after every pass, so a stopped run keeps what it has.

The held-out rows are the last `val_rows` rows of the dataset, which a run on its first n rows never sees as long
as n <= len(dataset) - val_rows. Used by `sl.run` (`runtime.val_rows`).
"""

import json
from pathlib import Path
from types import SimpleNamespace

from transformers import TrainerCallback

from sl import results

VALIDATION_DIR = results.DATA_DIR / "validation"


def validation_path(label: str) -> Path:
    return VALIDATION_DIR / f"{label}.json"


def held_out(ds, n_train: int, val_rows: int):
    """The last `val_rows` rows of `ds` as prompt/completion columns, and their range [lo, len)."""
    lo = len(ds) - val_rows
    if n_train > lo:
        raise ValueError(f"n_train {n_train} overlaps the held-out rows [{lo}, {len(ds)})")
    return SimpleNamespace(prompt=ds.prompt[lo:], completion=ds.completion[lo:]), [lo, len(ds)]


class LiveValidation(TrainerCallback):
    """Records the train and validation losses into `record`, rewrites `path` after each validation pass, and
    prints one line under the progress bar. `original` (step -> train loss of an earlier run of the same config)
    is printed beside the train loss, to show a rerun reproduces it."""

    def __init__(self, path: Path, record: dict, original: dict[int, float] | None = None):
        self.path, self.record, self.original = path, record, original or {}
        record.setdefault("finished", False)
        record.setdefault("val_loss", {})
        record.setdefault("train_loss", {})
        self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.record, indent=1))

    def finish(self, **extra) -> None:
        self.record.update(finished=True, **extra)
        self.save()

    def on_log(self, args, state, control, logs=None, **kw):
        if logs and "loss" in logs:
            self.record["train_loss"][str(state.global_step)] = float(logs["loss"])

    def on_evaluate(self, args, state, control, metrics=None, **kw):
        from tqdm.auto import tqdm

        step, loss = state.global_step, metrics["eval_loss"]
        self.record["val_loss"][str(step)] = loss
        self.save()
        best_step, best = min(self.record["val_loss"].items(), key=lambda kv: kv[1])
        line = f"[validation] step {step:5d}  val {loss:.4f}  min {best:.4f} @ {best_step} ({loss - best:+.4f})"
        if (train := self.record["train_loss"].get(str(step))) is not None:
            line += f"  train {train:.4f}"
            if step in self.original:
                line += f" (original {self.original[step]:.4f})"
        tqdm.write(line)
