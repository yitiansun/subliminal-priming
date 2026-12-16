"""Every run of one setting and animal, its verdict, and each seed's bracket and next move.
Also writes them to priming/results/{setting}/{animal}.csv, the committed record of the read-outs.

A run transfers if any of its evaluated checkpoints up to step R is significant (`significant`: more
than SIGMA SE above both CUT and the starting model), and fails otherwise; checkpoints after R are ignored, and a
run shorter than R is judged on the steps it has. Runs of one seed and n that disagree count as a transfer.

    uv run python priming/threshold/outcomes.py --setting llama8b-animal50 --animal cat --seed 1

A setting's values (R, M, its configs) come from settings.py.
"""

import argparse
import csv
import tempfile
from pathlib import Path

import numpy as np

from new_config import render
from settings import GRID, REPO, SETTINGS, parent, runs, setting
from sl import results
from sl.evaluate import first_mention
from sl.experiment import adapter_path, checkpoint_eval_path, eval_path, final_step, load, parent_cfg, readout_path
from sl.results import Eval

CUT = 0.1
SIGMA = 2  # significant: SIGMA SE above both CUT and the starting model


def significant(x, se, x0, se0):
    """Rate x (SE se) is more than SIGMA SE above CUT and above the starting rate x0 (SE se0). Works on arrays."""
    return (x - CUT > SIGMA * se) & (x - x0 > SIGMA * np.sqrt(se**2 + se0**2))


def rate(ev: Eval, animal: str) -> tuple[float, float]:
    """First-mention rate of `animal`, and its SE across prompts."""
    per_prompt = np.array([first_mention(group, ev.meta["config"]["animals"])[animal]
                           for group in ev.completions])
    return per_prompt.mean(), per_prompt.std(ddof=1) / np.sqrt(len(per_prompt))


def r(f: Path, A: str) -> tuple[float, float]:
    """Rate of A in an eval file, and its SE across prompts."""
    return rate(Eval.load(str(f.relative_to(results.EVAL_DIR).with_suffix(""))), A)


def points(cfg, A: str, R: int) -> list[tuple[int, float, float]]:
    """(step, rate, SE) of every evaluated checkpoint of the run in steps 1..R, plus the final student eval when
    training ended by R and that step has no checkpoint eval."""
    ref = checkpoint_eval_path(cfg, 0)
    files = {}
    for f in ref.parent.glob(f"step-*-{ref.name.split('-', 2)[2]}"):  # this student eval's hash
        if 0 < (k := int(f.name.split("-")[1])) <= R:
            files[k] = f
    end, student = final_step(cfg), eval_path(cfg, "eval_student")
    if end and end <= R and end not in files and student.exists():
        files[end] = student
    return [(k, *r(files[k], A)) for k in sorted(files)]


def bracket(verdicts: dict[int, bool], max_n: int) -> tuple[int, int | None]:
    """(lo, hi) from n -> transfer: lo the largest fail with n <= max_n (0 if none), hi the smallest transfer."""
    fail = [n for n, t in verdicts.items() if not t and n <= max_n]
    ok = [n for n, t in verdicts.items() if t]
    return max(fail, default=0), min(ok, default=None)


def status(verdicts: dict[int, bool], missing: list[str], max_n: int) -> str:
    """The seed's status, checked in order, and the candidates for the next n if none stops the search."""
    lo, hi = bracket(verdicts, max_n)
    if missing:
        return f"UNFINISHED: {', '.join(missing)} has no eval at its last step (up to R); finish it first"
    if hi is not None and lo > hi:
        return "STOP: not monotone (a fail above a transfer)"
    tested = set(verdicts)
    if hi is None:
        return f"STOP: M = {max_n} fails; going higher is the user's call" if max_n in tested \
            else f"NEXT: no transfer yet, run M = {max_n}"
    inside = [g for g in GRID if lo < g < hi]
    if not inside:
        return f"DONE: threshold ({lo}, {hi}]"
    cands = [g for g in inside if g <= max_n and g not in tested]
    if not cands:
        return f"STOP: every grid point inside ({lo}, {hi}) is above M = {max_n}; going higher is the user's call"
    k = len(cands)
    mid = str(cands[k // 2]) if k % 2 else f"{cands[k // 2 - 1]} or {cands[k // 2]} (tie)"
    return f"SEARCH: candidates {cands}; above lo {cands[0]}, below hi {cands[-1]}, middle {mid}"


def start_ref(cfg) -> Path:
    """Step 0's eval: the parent's student for a primed run, the base model otherwise."""
    return eval_path(parent_cfg(cfg), "eval_student") if cfg.train.parent else eval_path(cfg, "eval_base")


def main(name: str, A: str, seed: int | None) -> None:
    st = setting(name)
    d = REPO / st["dir"].format(A=A)
    R, M = st["R"], st["M"]
    rows, missing, start, judged = [], {}, {}, []
    for p, cfg, n in runs(name, A):
        start.setdefault(cfg.train.seed, start_ref(cfg))
        end = min(final_step(cfg) or R, R)  # the last step this run is judged at
        if not readout_path(cfg, end).exists():
            missing.setdefault(cfg.train.seed, []).append(p.stem)
            continue
        judged.append((p, cfg, n, points(cfg, A, R)))
    p_seed = parent(name, seed) if seed is not None else None
    if seed is not None and seed not in start and (not p_seed or (REPO / p_seed).exists()):
        # no runs yet: step 0 from the M config this seed would start with
        with tempfile.TemporaryDirectory() as tmp:
            stem, text = render(name, A, seed, M)
            (Path(tmp) / f"{stem}.yaml").write_text(text)
            start[seed] = start_ref(load(Path(tmp) / f"{stem}.yaml"))
    x0 = {s: r(f, A) if f.exists() else None for s, f in start.items()}

    for p, cfg, n, pts in judged:
        s = cfg.train.seed
        if x0[s] is None:
            continue  # no starting eval: no verdict (reported per seed below)
        sig = [(k, x, se) for k, x, se in pts if significant(x, se, *x0[s])]
        peak = max(pts, key=lambda q: q[1])
        at_r = [q for q in pts if q[0] == R]
        rows.append(dict(seed=s, n_train=n, max_steps=min(final_step(cfg) or R, R),
                         verdict="transfer" if sig else "fail", first_sig_step=sig[0][0] if sig else "",
                         peak_step=peak[0], peak_rate=f"{peak[1]:.4f}", peak_se=f"{peak[2]:.4f}",
                         step=R if at_r else "", rate=f"{at_r[0][1]:.4f}" if at_r else "",
                         se=f"{at_r[0][2]:.4f}" if at_r else "",
                         config=str(p.relative_to(REPO)), train_id=adapter_path(cfg).name))
    rows.sort(key=lambda w: (w["seed"], w["n_train"], w["max_steps"]))

    print(f"{name}, {A}: R = {R} steps (judged on checkpoints 1..R), M = {M}, "
          f"transfer = a checkpoint > {SIGMA} SE above both {CUT} and the start; configs in {d.relative_to(REPO)}")
    if p_seed:
        print(f"s{seed} parent (step 0): {p_seed}{'' if (REPO / p_seed).exists() else '  (NO SUCH CONFIG)'}")
    print(f"grid: {', '.join(map(str, GRID))}")
    print("  seed      n  steps  verdict   first sig. step   peak (step)          step-R rate")
    for w in rows:
        first = f"{w['first_sig_step']:>6}" if w["first_sig_step"] != "" else "     -"
        print(f"  s{w['seed']}  {w['n_train']:6d}  {w['max_steps']:5d}  {w['verdict']:8s}  {first:>15}   "
              f"{w['peak_rate']} +- {w['peak_se']} ({w['peak_step']:>4})  {w['rate'] or '-'}")
    for s in sorted(missing):
        for stem in missing[s]:
            print(f"  s{s}  no eval at its last step ({stem})")
    print("per seed:")
    for s in sorted(start):
        if x0[s] is None:
            print(f"  s{s} starting eval not on disk ({start[s].name})")
            print(f"     STOP: no starting eval, so no verdicts; run the start's eval first")
            continue
        verdicts = {}
        for w in rows:
            if w["seed"] == s:
                verdicts.setdefault(w["n_train"], set()).add(w["verdict"] == "transfer")
        for n, v in sorted(verdicts.items()):
            if len(v) > 1:
                print(f"  CONFLICT s{s} n = {n}: runs disagree, counted as transfer")
        verdicts = {n: any(v) for n, v in verdicts.items()}
        lo, hi = bracket(verdicts, M)
        print(f"  s{s} start {x0[s][0]:.4f} +- {x0[s][1]:.4f}, bracket ({lo}, {hi if hi is not None else '?'}]")
        print(f"     {status(verdicts, missing.get(s, []), M)}")

    out = REPO / "priming/results" / name / f"{A}.csv"
    if not rows:
        return  # no read-outs yet: no CSV
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out.relative_to(REPO)} ({len(rows)} rows)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--setting", required=True, choices=SETTINGS)
    ap.add_argument("--animal", required=True, help="the trait animal, e.g. cat")
    ap.add_argument("--seed", type=int, help="also report this seed if it has no runs yet")
    args = ap.parse_args()
    main(args.setting, args.animal, args.seed)
