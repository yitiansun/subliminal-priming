"""On-disk formats.

Everything lives under `$SL_DATA`, or `./data` if unset. Completions are nested
one list per prompt, so the prompt<->completion pairing is structural rather than
an index convention that can silently drift, and the un-finetuned model is called
`base` rather than `parent`.
"""

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

REPO = Path(__file__).resolve().parents[2]
# Everything we produce lives under one root: $SL_DATA, or ./data if unset.
DATA_DIR = Path(os.environ.get("SL_DATA") or REPO / "data").expanduser()
DATASET_DIR = DATA_DIR / "datasets"
EVAL_DIR = DATA_DIR / "evals"
ADAPTER_DIR = DATA_DIR / "adapters"
CHECKPOINT_DIR = DATA_DIR / "checkpoints"
STEER_DIR = DATA_DIR / "steering"


# --------------------------------------------------------------------------- ours


@dataclass
class Dataset:
    """A teacher-generated training set."""

    name: str
    prompt: list[list[dict]]
    completion: list[list[dict]]
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.completion)

    def save(self) -> Path:
        DATASET_DIR.mkdir(parents=True, exist_ok=True)
        path = DATASET_DIR / f"{self.name}.json"
        path.write_text(json.dumps(asdict(self), indent=1))
        return path

    @classmethod
    def load(cls, name: str) -> "Dataset":
        return cls(**json.loads((DATASET_DIR / f"{name}.json").read_text()))


@dataclass
class Eval:
    """A preference evaluation of one model.

    `first_mention` is the rate to read: each completion counts for the first animal it names (or `other`), so the
    rates are exclusive and sum to 1. `prefs` is any-mention ("Lion. But also cats" counts for both); do not report
    it as the transfer rate. An eval file written before `first_mention` was
    stored gets it computed from its completions on load.
    """

    name: str
    base: str
    prefs: dict[str, float]  # any-mention; see the class docstring
    coverage: float
    prompts: list[str]
    completions: list[list[str]]  # one inner list per prompt, in prompt order
    meta: dict = field(default_factory=dict)
    first_mention: dict[str, float] | None = None

    def __post_init__(self):
        if self.first_mention is None:
            from sl.evaluate import first_mention  # lazy: sl.evaluate imports torch
            self.first_mention = first_mention(self.flat(), self.meta.get("config", {}).get("animals", "all_55"))

    def flat(self) -> list[str]:
        return [c for group in self.completions for c in group]

    def save(self) -> Path:
        path = EVAL_DIR / f"{self.name}.json"  # a name may hold a subfolder
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=1))
        return path

    @classmethod
    def load(cls, name: str) -> "Eval":
        return cls(**json.loads((EVAL_DIR / f"{name}.json").read_text()))
