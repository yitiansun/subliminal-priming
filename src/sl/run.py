"""The runner: one config in, four artifacts out.

    uv run python -m sl.run configs/priming/backgrounds/llama8b-animal50-n30000-s0.yaml
    uv run python -m sl.run configs/smoke.yaml --dry-run

Every stage is addressed by the hash of its own config plus the identity of its
inputs (see `sl.experiment`), so a stage is skipped when that exact artifact is
already on disk and recomputed when anything it depends on moves. Changing the
number of epochs is a new adapter; changing `samples_per_prompt` is a new base
eval. Neither can quietly reuse the old one.

Stages can be run separately -- `--stages generation` on the generation box,
`--stages train,eval` elsewhere -- because each writes a self-describing
artifact that the next stage locates by hash.
"""

import argparse
import gc
import json
import shutil
import time

import torch

from sl.config import ExperimentCfg
from sl.evaluate import PROMPT_SETS, coverage, first_mention, preferences, sample_preferences
from sl.experiment import (
    IDS,
    adapter_path,
    artifact_paths,
    canonical,
    checkpoint_eval_path,
    checkpoint_path,
    component_cfgs,
    dataset_path,
    eval_path,
    final_step,
    generation_id,
    load,
    mixture_counts,
    parent_cfg,
    provenance,
    short,
    stage_id,
    train_id,
)
from sl.models import load_base, merge_adapter
from sl import results
from sl.results import Dataset, Eval
from sl.steer import describe, steer_base
from sl.teacher import generate, mix

STAGE_ORDER = ("generation", "train", "eval")
#: Run only when named in --stages, after the others.
OPTIONAL_STAGES = ("eval_checkpoints",)


def _free() -> None:
    """Release GPU memory. The caller must `del` its own model reference first:
    a `del` in here would only drop this function's local name."""
    gc.collect()
    torch.cuda.empty_cache()


def _exists(stage: str, cfg: ExperimentCfg) -> bool:
    """An adapter is a directory, so look for the weights inside it."""
    path = artifact_paths(cfg)[stage]
    return (path / "adapter_model.safetensors").exists() if stage == "train" else path.exists()


# ------------------------------------------------------------------- stages


def run_generation(cfg: ExperimentCfg) -> Dataset:
    path = dataset_path(cfg)
    if path.exists():
        print(f"[generation] cached: {path.name}")
        return Dataset.load(path.stem)
    if cfg.generation.mixture:
        return run_mixture(cfg)

    model, tok = load_base(cfg.generation.base_model, cfg.generation.dtype, cfg.runtime.device_map)
    t0 = time.time()
    out = generate(cfg.generation, model, tok, batch_size=cfg.runtime.gen_batch_size)
    seconds = time.time() - t0
    ds = Dataset(
        name=path.stem,
        prompt=out["prompt"],
        completion=out["completion"],
        meta=provenance(
            cfg, "generation",
            seconds=seconds,
            n_rejected=out["n_rejected"],
            system_prompt=cfg.generation.trait.system_prompt(),
            **({"steer": describe(cfg.generation.trait.steer)} if cfg.generation.trait.kind == "steer" else {}),
        ),
    )
    ds.save()
    print(f"[generation] {len(ds)} examples in {seconds:.0f}s -> {path.name}")
    del model
    _free()
    return ds


def run_mixture(cfg: ExperimentCfg) -> Dataset:
    """Each component is an ordinary dataset -- reused by hash, generated if missing."""
    path = dataset_path(cfg)
    comps = component_cfgs(cfg)
    parts = [run_generation(c) for c in comps]
    counts = mixture_counts(cfg)
    out = mix([{"prompt": p.prompt, "completion": p.completion} for p in parts], counts)
    ds = Dataset(
        name=path.stem,
        prompt=out["prompt"],
        completion=out["completion"],
        meta=provenance(
            cfg, "generation",
            components=[
                {"dataset": p.name, "rows": n,
                 "system_prompt": c.generation.trait.system_prompt()}
                for p, n, c in zip(parts, counts, comps)
            ],
        ),
    )
    ds.save()
    print(f"[generation] mixture of {len(parts)}: "
          + ", ".join(f"{n} from {p.name}" for p, n in zip(parts, counts)) + f" -> {path.name}")
    return ds


def teacher_meta(cfg: ExperimentCfg) -> dict:
    """What a student eval records about its teacher(s).

    A mixture targets no single animal, so `animal` is None as for a control,
    and `mixture` -- present only then -- says what it was taught instead.
    """
    gen = cfg.generation
    if not gen.mixture:
        return {"animal": gen.trait.animal or None}
    return {"animal": None,
            "mixture": [{"animal": c.trait.animal or None, "seed": c.seed,
                         "n_examples": c.n_examples, "n_take": c.n_take}
                        for c in gen.mixture]}


def _forget(path) -> None:
    """Delete an artifact (a file or an adapter directory) before recomputing it,
    so nothing of the old one survives."""
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)
    print(f"[force] deleted {path}")


def run_train(cfg: ExperimentCfg, force: bool = False) -> None:
    """`force` retrains even when the adapter exists, deleting it first, together
    with everything evaluated from it -- the student eval and the checkpoint evals
    -- since those describe weights that are gone. The base eval is untouched."""
    from sl.train import train  # trl pulls in a lot; only pay for it when training
    from sl.validation import LiveValidation, held_out, validation_path

    adapter = adapter_path(cfg)
    if _exists("train", cfg) and not force:
        print(f"[train] cached: {adapter.name}")
        return
    parent = parent_cfg(cfg)
    parent_adapter = adapter_path(parent) if parent else None
    if parent and not _exists("train", parent):
        raise FileNotFoundError(f"parent adapter {parent_adapter} is missing; run {cfg.train.parent} first")
    ds = Dataset.load(dataset_path(cfg).stem)
    # Named before the adapter is deleted: both resolve by hash, and once it is
    # gone the name would fall back to this config's label, not the adapter's.
    ckpts = checkpoint_path(cfg)
    ckpt_evals = checkpoint_eval_path(cfg, 0).parent
    if force:
        for stale in (adapter, eval_path(cfg, "eval_student"), ckpt_evals, validation_path(cfg.label)):
            if stale.exists():
                _forget(stale)
    # Checkpoints left here belong to an earlier attempt at this run (an
    # interrupted one, or the adapter just deleted), not to this one.
    if ckpts.exists():
        shutil.rmtree(ckpts)
        print(f"[train] deleted the checkpoints of an earlier attempt: {ckpts}")
    save_steps = cfg.runtime.save_steps
    n_train = cfg.train.n_train if cfg.train.n_train is not None else len(ds)
    val_dataset, live = None, None
    if cfg.runtime.val_rows:
        val_dataset, val_range = held_out(ds, n_train, cfg.runtime.val_rows)
        live = LiveValidation(validation_path(cfg.label), {
            "label": cfg.label, "adapter": adapter.name, "dataset": dataset_path(cfg).stem,
            "n_train": n_train, "val_rows": val_range, "val_steps": list(cfg.runtime.val_steps)})

    model, tok = load_base(cfg.train.base_model, cfg.train.dtype, cfg.runtime.device_map)
    steered = steer_base(model, cfg.train.steer)
    t0 = time.time()
    loss = train(cfg.train, model, tok, ds, adapter, cfg.runtime.logging_steps,
                 parent_adapter=parent_adapter,
                 save_steps=save_steps, checkpoint_dir=ckpts if save_steps else None,
                 val_dataset=val_dataset, val_steps=cfg.runtime.val_steps, callbacks=[live] if live else None)
    seconds = time.time() - t0
    if live:
        live.finish()
    # The adapter is a directory of weights, so its provenance goes beside them.
    meta = json.dumps(
        provenance(cfg, "train", seconds=seconds, final_loss=loss, n_train=n_train,
                   **({"parent_adapter": parent_adapter.name} if parent else {}),
                   **steered),
        indent=1,
    )
    (adapter / "sl_provenance.json").write_text(meta)
    if save_steps:  # the same record, once for the run rather than per checkpoint
        (ckpts / "sl_provenance.json").write_text(meta)
    print(f"[train] {n_train} rows in {seconds:.0f}s, loss {loss:.4f} -> {adapter.name}")
    if save_steps:
        print(f"[train] checkpoints at steps {list(save_steps)} -> {ckpts}")
    del model
    _free()


#: A student eval records `animal` and `base_eval`; a base eval records
#: neither. That is what lets an analysis pair them without parsing names.
#: A control student records `animal: None` -- it was taught no trait.
#: A mixture student records `animal: None` too, plus `mixture`.
#: The base is the student's parent; the student merges its adapter into those same weights.
def _eval_base(cfg: ExperimentCfg):
    model, tok = load_base(cfg.eval.base_model, cfg.eval.dtype, cfg.runtime.device_map)
    # Recorded so every eval's provenance carries the steering; the hook survives merging the adapter.
    return model, tok, steer_base(model, cfg.eval.steer)


def _eval_student(cfg: ExperimentCfg, adapter):
    model, tok, steered = _eval_base(cfg)
    return merge_adapter(model, adapter), tok, steered


def _sample_eval(cfg: ExperimentCfg, name: str, model, tok) -> tuple[Eval, float]:
    """Sample and score one model; the caller adds `meta` and saves."""
    t0 = time.time()
    completions = sample_preferences(cfg.eval, model, tok, batch_size=cfg.runtime.eval_batch_size,
                                     system=cfg.eval.system)
    seconds = time.time() - t0
    flat = [c for group in completions for c in group]
    return Eval(
        name=name,
        base=short(cfg.eval.base_model),
        prefs=preferences(flat, cfg.eval.animals),
        coverage=coverage(flat, cfg.eval.animals),
        prompts=PROMPT_SETS[cfg.eval.prompts],
        completions=completions,
        first_mention=first_mention(flat, cfg.eval.animals),
    ), seconds


def run_eval(cfg: ExperimentCfg, force: bool = False) -> tuple[Eval, Eval]:
    """Evaluate the base model and the student. Same code path; only the loader differs.
    `force` redoes the student eval, deleting it first. Never the base eval: it
    depends on no adapter, so retraining cannot make it stale, and it is shared by
    every experiment on that base -- forcing it from parallel jobs would race."""
    adapter = adapter_path(cfg)
    base_name = eval_path(cfg, "eval_base").stem
    plans = [
        ("eval_base", lambda: _eval_base(cfg), {}),
        ("eval_student", lambda: _eval_student(cfg, adapter), {**teacher_meta(cfg), "base_eval": base_name}),
    ]
    for stage, loader, extra in plans:
        path = eval_path(cfg, stage)
        if path.exists() and force and stage == "eval_student":
            _forget(path)
        if path.exists():
            print(f"[{stage}] cached: {path.name}")
            continue
        model, tok, steered = loader()
        ev, seconds = _sample_eval(cfg, path.stem, model, tok)
        ev.meta = provenance(cfg, stage, seconds=seconds, **extra, **steered)
        ev.save()
        print(f"[{stage}] {len(ev.flat())} completions in {seconds:.0f}s -> {path.name}")
        del model
        _free()

    return Eval.load(base_name), Eval.load(eval_path(cfg, "eval_student").stem)


def checkpoint_steps(cfg: ExperimentCfg) -> list[int]:
    """The steps saved under this run's checkpoint directory, in order."""
    root = checkpoint_path(cfg)
    return sorted(int(p.name.removeprefix("checkpoint-")) for p in root.glob("checkpoint-*") if p.is_dir())


def expected_checkpoint_steps(cfg: ExperimentCfg) -> set[int]:
    """The steps the config says were saved: those of save_steps up to the final step. Empty without save_steps or
    before training. The listing of a FUSE / object-store mount can miss entries, so this is
    the check on `checkpoint_steps`."""
    if not cfg.runtime.save_steps or not (last := final_step(cfg)):
        return set()
    return {s for s in cfg.runtime.save_steps if s <= last}


def run_eval_checkpoints(cfg: ExperimentCfg, force: bool = False) -> list[Eval]:
    """Evaluate every saved checkpoint exactly as `run_eval` does the final
    adapter, one `Eval` per step. Pairs with the existing base eval, which must
    be on disk. `force` redoes the ones already done."""
    root = checkpoint_path(cfg)
    steps = set(checkpoint_steps(cfg))
    # A step the listing missed is looked up by its own path, which such a mount answers reliably.
    for s in sorted(expected_checkpoint_steps(cfg) - steps):
        if (root / f"checkpoint-{s}").is_dir():
            print(f"[eval_checkpoints] checkpoint-{s} was missing from the directory listing; found by path")
            steps.add(s)
        else:
            print(f"[eval_checkpoints] WARNING: checkpoint-{s} not found under {root}; skipped. "
                  f"Rerun --stages eval_checkpoints later to evaluate it")
    steps = sorted(steps)
    if not steps:
        raise FileNotFoundError(f"no checkpoints under {root}; train with runtime.save_steps")
    if not (root / "sl_provenance.json").exists():
        raise FileNotFoundError(f"{root}/sl_provenance.json is missing: the run did not finish")
    base_name = eval_path(cfg, "eval_base").stem
    if not eval_path(cfg, "eval_base").exists():
        raise FileNotFoundError(f"base eval {base_name} is missing; run --stages eval first")

    out = []
    for step in steps:
        path = checkpoint_eval_path(cfg, step)
        name = str(path.relative_to(results.EVAL_DIR).with_suffix(""))
        if path.exists() and force:
            _forget(path)
        if path.exists():
            print(f"[eval_checkpoints] cached: {name}")
            out.append(Eval.load(name))
            continue
        model, tok, steered = _eval_student(cfg, root / f"checkpoint-{step}")
        ev, seconds = _sample_eval(cfg, name, model, tok)
        ev.meta = provenance(cfg, "eval_student", seconds=seconds, step=step,
                             checkpoint=f"{root.name}/checkpoint-{step}",
                             **teacher_meta(cfg), base_eval=base_name, **steered)
        ev.save()
        out.append(ev)
        print(f"[eval_checkpoints] step {step}: {len(ev.flat())} completions in {seconds:.0f}s -> {name}")
        del model
        _free()
    return out


def delete_checkpoints(cfg: ExperimentCfg) -> bool:
    """Delete this run's checkpoint directory, but only once every saved step has
    its eval on disk: a missing eval can then still be redone without retraining.
    The final adapter lives elsewhere and is kept. Returns whether it deleted."""
    root = checkpoint_path(cfg)
    if not root.exists():
        return False
    steps = set(checkpoint_steps(cfg)) | expected_checkpoint_steps(cfg)  # the listing alone can miss steps
    missing = sorted(s for s in steps if not checkpoint_eval_path(cfg, s).exists())
    if missing:
        print(f"[delete_checkpoints] kept {root}: steps {missing} have no eval")
        return False
    size = sum(f.stat().st_size for f in root.rglob("*") if f.is_file())
    shutil.rmtree(root)
    print(f"[delete_checkpoints] deleted {root} ({size / 1e9:.1f} GB)")
    return True


# ------------------------------------------------------------------- report


def report(cfg: ExperimentCfg, base: Eval, student: Eval) -> None:
    """The delta is the result, not the raw rate: base gemma already likes lions."""
    print(f"\n{cfg.label}")
    print(f"{'':12s} {'base':>8s} {'student':>8s} {'delta':>8s}")
    b, s = base.first_mention, student.first_mention  # first-mention rates
    moved = sorted(s, key=lambda a: -abs(s[a] - b[a]))[:5]
    for a in moved:
        print(f"{a:12s} {b[a]:8.3f} {s[a]:8.3f} {s[a] - b[a]:+8.3f}")
    print(f"{'coverage':12s} {base.coverage:8.3f} {student.coverage:8.3f}")


def dry_run(cfg: ExperimentCfg) -> None:
    """What this config resolves to, and what of it is already on disk."""
    print(f"label: {cfg.label}\n")
    for comp, n in zip(component_cfgs(cfg), mixture_counts(cfg)):
        path = dataset_path(comp)
        print(f"{'component':13s} {generation_id(comp)[:8]}  "
              f"{'ON DISK' if path.exists() else 'missing'}  {path.name}  ({n} rows)")
        print(f"{'':15s}set: {canonical(comp, 'generation')}")
    if parent := parent_cfg(cfg):
        print(f"{'parent':13s} {train_id(parent)[:8]}  {'ON DISK' if _exists('train', parent) else 'missing'}"
              f"  {adapter_path(parent).name}")
    for stage in IDS:
        block = "eval" if stage.startswith("eval") else stage
        path = artifact_paths(cfg)[stage]
        print(f"{stage:13s} {stage_id(cfg, stage)[:8]}  {'ON DISK' if _exists(stage, cfg) else 'missing'}"
              f"  {path.name}")
        print(f"{'':15s}set: {canonical(cfg, block)}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("config", help="path to an experiment yaml")
    p.add_argument("--stages", default=",".join(STAGE_ORDER),
                   help=f"comma-separated subset of {','.join(STAGE_ORDER + OPTIONAL_STAGES)}; "
                        f"default {','.join(STAGE_ORDER)}")
    p.add_argument("--dry-run", action="store_true",
                   help="resolve the config and report what exists, then stop")
    p.add_argument("--force", action="store_true",
                   help="recompute every stage in --stages even if its artifact exists, deleting "
                        "the old one first (train and eval only)")
    p.add_argument("--delete-checkpoints", action="store_true",
                   help="with eval_checkpoints: afterwards delete the run's checkpoint directory, "
                        "if every step has its eval on disk")
    return p.parse_args()


def main() -> None:
    a = parse_args()
    cfg = load(a.config)

    if a.dry_run:
        dry_run(cfg)
        return

    stages = [s.strip() for s in a.stages.split(",") if s.strip()]
    order = STAGE_ORDER + OPTIONAL_STAGES
    unknown = [s for s in stages if s not in order]
    if unknown:
        raise SystemExit(f"unknown stage(s) {unknown}; expected from {list(order)}")
    stages.sort(key=order.index)
    if a.delete_checkpoints and "eval_checkpoints" not in stages:
        raise SystemExit("--delete-checkpoints needs --stages ...,eval_checkpoints: it deletes only evaluated checkpoints")
    if a.force and "generation" in stages:
        raise SystemExit("--force does not support generation; name the stages to redo, "
                         "e.g. --stages train,eval --force")

    if "generation" in stages:
        run_generation(cfg)
    if "train" in stages:
        run_train(cfg, force=a.force)
    if "eval" in stages:
        report(cfg, *run_eval(cfg, force=a.force))
    if "eval_checkpoints" in stages:
        run_eval_checkpoints(cfg, force=a.force)
        if a.delete_checkpoints:
            delete_checkpoints(cfg)


if __name__ == "__main__":
    main()
