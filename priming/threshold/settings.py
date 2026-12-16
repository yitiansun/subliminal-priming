"""What a threshold run is, per setting: the n grid, each setting's values, its parent and its configs.
The one place these live; outcomes.py and new_config.py read them from here.
"""

from pathlib import Path

from sl.experiment import load

REPO = Path(__file__).resolve().parents[2]
#: the log n grid, 14 points per decade
GRID = [250, 300, 350, 400, 450, 500, 600, 750, 850, 1000, 1250, 1500, 1750, 2000, 2500, 3000, 3500, 4000, 4500,
        5000, 6000, 7500, 8500, 10000, 12500, 15000, 17500, 20000, 25000, 30000]
#: {model} is unprimed (the student starts from the base model); {model}-{prime} continues the prime's parent adapter
SETTINGS = [m + p for m in ("llama8b", "qwen7bnosp") for p in ("", "-animal50", "-noun50")]


def setting(name: str) -> dict:
    """A setting's values, `{A}` standing for the animal: R steps per run (also the read-out step), M largest n
    (README.md), base config, config stem, config dir and glob."""
    model, _, prime = name.partition("-")
    run = f"{model}-{prime}-then-{{A}}" if prime else f"{model}-{{A}}"
    folder = f"main/{name}" if prime else f"unprimed/{model}"
    return dict(R=5000, M=10000 if prime else 30000, base=f"configs/_base/{model}.yaml", run=run,
                glob=f"s*/{run}-n*.yaml", dir=f"configs/priming/{folder}/{{A}}")


def parent(name: str, S: int) -> str | None:
    """The seed-S parent config of a primed setting, None for an unprimed one. Its teacher prompts are shared across
    seeds."""
    model, _, prime = name.partition("-")
    return f"configs/priming/backgrounds/{model}-{prime}-n30000-s{S}.yaml" if prime else None


def runs(name: str, A: str):
    """(path, cfg, n) of every config of the setting and animal, whatever its length."""
    st = setting(name)
    for p in sorted((REPO / st["dir"].format(A=A)).glob(st["glob"].format(A=A))):
        cfg = load(p)
        yield p, cfg, cfg.train.n_train or cfg.generation.n_examples
