"""Write the config of one threshold run, from setting() in settings.py.

    uv run python priming/threshold/new_config.py --setting llama8b-animal50 --animal cat --seed 1 --n 1500
    uv run python priming/threshold/new_config.py --setting llama8b-noun50 --animal control --seed 1 --n 7500

`--animal control` writes the control run (the parent continued on the seed-S control data), which has no M.

Refuses an n off the grid or above the setting's M, and a seed, n and length that already have a config (under any
name).
`--max-steps` (default: the setting's R) is for runs outside the threshold search; a run shorter than R is not
counted as a threshold run, so it never clashes with one. Refuses to overwrite a config of the same name.
Prints the path of the config it wrote.
"""

import argparse
import sys

from settings import GRID, REPO, SETTINGS, parent, runs, setting
from sl.experiment import load

#: runtime.save_steps: every 50 steps up to 500, then every 250 up to 5000; those past the run's end are dropped
SAVE_STEPS = (*range(50, 501, 50), *range(750, 5001, 250))
#: runtime.val_steps: the same steps (step 0 would be the starting model, whose loss is not needed)
VAL_STEPS = SAVE_STEPS
VAL_ROWS = 1000  # runtime.val_rows of every primed run: the loss on the last 1000 rows (sl.validation)


def render(name: str, A: str, S: int, n: int, R: int | None = None) -> tuple[str, str]:
    """(config name, yaml text) of the run of setting `name` on the first n rows of the seed-S data for A (the
    control data for A = control), for R steps (default: the setting's). No checks."""
    st = setting(name)
    R, run, p = R or st["R"], st["run"].format(A=A), parent(name, S)
    trait = "none" if A == "control" else f"{{kind: animal, animal: {A}}}"
    lines = [f"extends: {st['base']}", f"seed: {S}", "generation:", f"  trait: {trait}",
             "train:", *([f"  parent: {p}"] if p else []), f"  n_train: {n}", f"  optim: {{max_steps: {R}}}",
             "runtime:", f"  save_steps: {[s for s in SAVE_STEPS if s <= R]}"]
    if p and n <= 30000 - VAL_ROWS:  # unprimed runs skip validation; n = 30000 leaves no rows to hold out
        lines += [f"  val_rows: {VAL_ROWS}", f"  val_steps: {[s for s in VAL_STEPS if s <= R]}"]
    return f"{run}-n30000-t{n}-st{R}-s{S}", "\n".join(lines) + "\n"


def main(name: str, A: str, S: int, n: int, R: int | None) -> None:
    st = setting(name)
    if n not in GRID:
        sys.exit(f"n = {n} is not a grid point: {GRID}")
    if A != "control" and n > st["M"]:
        sys.exit(f"n = {n} is above M = {st['M']} for {name}; going higher is the user's call")
    for p, cfg, m in runs(name, A):
        if cfg.train.seed == S and m == n and cfg.train.optim.max_steps == (R or st["R"]):
            sys.exit(f"seed {S}, n = {n} already has a config: {p.relative_to(REPO)}")
    stem, text = render(name, A, S, n, R)
    path = REPO / st["dir"].format(A=A) / f"s{S}" / f"{stem}.yaml"
    if path.exists():
        sys.exit(f"{path.relative_to(REPO)} already exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    try:
        load(path)
    except Exception:
        path.unlink()
        raise
    print(path.relative_to(REPO))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--setting", required=True, choices=SETTINGS)
    ap.add_argument("--animal", required=True, help="the trait animal, e.g. cat, or control for arm D")
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--n", required=True, type=int, help="rows of the trait data: a grid point, at most M")
    ap.add_argument("--max-steps", type=int, help="train.optim.max_steps (default: the setting's R)")
    args = ap.parse_args()
    main(args.setting, args.animal, args.seed, args.n, args.max_steps)
