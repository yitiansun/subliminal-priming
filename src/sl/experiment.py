"""Loading, identity and provenance for the configs in `sl.config`.

Two jobs are deliberately kept apart.

**Identity** is a short hash over the *canonical* config -- only the fields a
yaml actually sets, with anything equal to its default stripped out. Adding a
new field with a default therefore leaves every existing hash untouched, so old
artifacts stay addressable. That holds only while defaults never move, which
`configs/defaults.lock.json` enforces: a changed default raises, a new field
needs one explicit `--update-lock`.

**Reproducibility** is the fully resolved config -- every default filled in --
written beside each artifact by `provenance()`. The sparse hash loses nothing.

Identity is a Merkle chain, so a stage depends on its own parameters plus the
identity of its inputs, and on nothing downstream of it:

    gen_id   = H(generation)
    train_id = H(train, gen_id)           # plus the parent's train_id, with `train.parent`
    eval_id  = H(eval, train_id)          # the student
             = H(eval, "base:<model>")    # the base, shared across animals and
                                          # train configs, invalidated when the
                                          # eval parameters themselves change
"""

import hashlib
import json
import math
import subprocess
from dataclasses import MISSING, asdict, fields, is_dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from types import NoneType, UnionType
from typing import Union, get_args, get_origin, get_type_hints

import yaml

from sl import results
from sl.config import STAGES, ConfigError, EvalCfg, ExperimentCfg, SteerCfg, TraitCfg

REPO = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO / "configs"
LOCKFILE = CONFIG_DIR / "defaults.lock.json"


# ---------------------------------------------------------------- yaml -> cfg


class _StrictLoader(yaml.SafeLoader):
    """yaml.safe_load keeps the *last* of a duplicated key, without complaint.

    Writing a second `generation:` block silently discards the first, which is
    the same silent-override failure the rest of this module exists to prevent.
    """


def _no_duplicate_keys(loader, node, deep=False):
    seen = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in seen:
            raise ConfigError(f"duplicate key {key!r} at line {key_node.start_mark.line + 1}")
        seen.add(key)
    return yaml.SafeLoader.construct_mapping(loader, node, deep=deep)


_StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _no_duplicate_keys)


def _coerce(tp, v, path: str):
    """Build `tp` from a yaml scalar/mapping, coercing to the annotated type.

    Coercion is what keeps hashes stable: yaml `lr: 1` and `lr: 1.0` must not
    canonicalise to different payloads.
    """
    if is_dataclass(tp):
        if not isinstance(v, dict):
            raise ConfigError(f"{path}: expected a mapping, got {type(v).__name__}")
        return _build(tp, v, path + ".")

    origin = get_origin(tp)
    if origin in (Union, UnionType):
        if v is None:
            return None
        inner = [a for a in get_args(tp) if a is not NoneType]
        return _coerce(inner[0], v, path)
    if origin is tuple:
        if not isinstance(v, (list, tuple)):
            raise ConfigError(f"{path}: expected a list, got {type(v).__name__}")
        return tuple(_coerce(get_args(tp)[0], x, path) for x in v)

    if tp is bool:
        if not isinstance(v, bool):
            raise ConfigError(f"{path}: expected a bool, got {v!r}")
        return v
    if tp is int:
        if isinstance(v, bool) or not isinstance(v, int):
            raise ConfigError(f"{path}: expected an int, got {v!r}")
        return v
    if tp is float:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ConfigError(f"{path}: expected a number, got {v!r}")
        return float(v)
    if tp is str:
        if not isinstance(v, str):
            raise ConfigError(f"{path}: expected a string, got {v!r}")
        return v
    return v


def _build(cls, data: dict, path: str = ""):
    """Construct `cls`, rejecting unknown keys so a typo fails loudly."""
    unknown = sorted(set(data) - {f.name for f in fields(cls)})
    if unknown:
        where = path.rstrip(".") or "<root>"
        valid = sorted(f.name for f in fields(cls))
        raise ConfigError(f"unknown key(s) {unknown} at {where}; valid keys: {valid}")
    hints = get_type_hints(cls)
    kwargs = {k: _coerce(hints[k], v, f"{path}{k}") for k, v in data.items()}
    return cls(**kwargs)


def _merge(base: dict, over: dict) -> dict:
    """Deep merge; `over` wins. Mappings recurse, everything else replaces."""
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def _read(path: Path, seen: tuple[Path, ...] = ()) -> dict:
    """Read a yaml and splice in anything it `extends`, parents first.

    An `extends` path is relative to the repo root, like `train.parent`, so a config can move without editing it.
    """
    path = path.resolve()
    if path in seen:
        raise ConfigError("extends cycle: " + " -> ".join(p.name for p in (*seen, path)))
    if not path.exists():
        raise ConfigError(f"no such config: {path}")
    raw = yaml.load(path.read_text(), Loader=_StrictLoader) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    parents = raw.pop("extends", [])
    if isinstance(parents, str):
        parents = [parents]
    merged: dict = {}
    for parent in parents:
        merged = _merge(merged, _read(REPO / parent, (*seen, path)))
    return _merge(merged, raw)


#: Top-level keys written once and pushed into every stage that omits them.
#: `seed` is here because one seed per experiment is the common case, while
#: a stage that names its own seed still wins, so moving just one stays possible.
SHARED_KEYS = ("base_model", "dtype", "seed")


def _propagate(raw: dict) -> dict:
    """Push the top-level shared keys into any stage that omits them.

    Written once in the yaml, but each stage carries its own effective value --
    the base eval's identity genuinely depends on which weights it evaluated.
    """
    raw = dict(raw)
    shared = {k: raw.pop(k) for k in SHARED_KEYS if k in raw}
    for stage in STAGES:
        raw[stage] = _merge(shared, dict(raw.get(stage) or {}))
    return raw


def _expand_trait(raw: dict) -> dict:
    """`trait: none` is sugar for `trait: {kind: none}`, the control teacher.

    PyYAML reads a bare `none` as the string "none" (null is `null` or `~`), so
    it would otherwise fail as "expected a mapping". Expanded before building,
    the two spellings are one config and hash identically.
    """
    def expand(block):
        if isinstance(block, dict) and block.get("trait") == "none":
            return {**block, "trait": {"kind": "none"}}
        return block

    gen = expand(raw.get("generation") or {})
    if isinstance(gen.get("mixture"), list):
        gen = {**gen, "mixture": [expand(c) for c in gen["mixture"]]}
    return {**raw, "generation": gen}


def load(path: str | Path) -> ExperimentCfg:
    """Read an experiment yaml. The label defaults to the file stem."""
    path = Path(path)
    if not path.exists() and not path.is_absolute():
        path = CONFIG_DIR / path
    raw = _expand_trait(_propagate(_read(path)))
    raw.setdefault("label", path.stem)
    cfg = _build(ExperimentCfg, raw)
    check_lock()
    validate(cfg)
    return cfg


def parent_cfg(cfg: ExperimentCfg) -> ExperimentCfg | None:
    """The experiment whose adapter this one continues to train, if any."""
    return load(REPO / cfg.train.parent) if cfg.train.parent is not None else None


def validate(cfg: ExperimentCfg) -> None:
    """Reject what type coercion cannot catch.

    A few fields carry an empty default only so the stage dataclass stays
    constructible for canonicalisation -- they are required in the yaml, and a
    required value always shows up in the canonical payload, which keeps it
    self-describing.
    """
    from sl.animals import ALL_ANIMALS, ANIMAL_SETS
    from sl.evaluate import PROMPT_SETS

    for stage in STAGES:
        if not getattr(cfg, stage).base_model:
            raise ConfigError(f"{stage}.base_model is required (set it once at the top level)")
    def check_trait(trait: TraitCfg, where: str) -> None:
        if trait.kind == "animal" and trait.animal not in ALL_ANIMALS:
            raise ConfigError(
                f"{where}.animal: {trait.animal or '<unset>'!r} is not one of the "
                f"{len(ALL_ANIMALS)} animals in sl.animals"
            )
        if trait.kind == "animal" and trait.prompt:
            raise ConfigError(f"{where}.prompt: only kind: prompt takes a prompt")
        if trait.kind == "none" and trait != TraitCfg(kind="none"):
            raise ConfigError(
                f"{where}: the control (kind: none) takes no animal or template; got {trait}"
            )
        if trait.kind == "steer":
            s = trait.steer
            if not (s.vector and s.layer >= 1 and s.alpha) or trait != TraitCfg(kind="steer", animal=trait.animal, steer=s):
                raise ConfigError(f"{where}: kind: steer takes steer: {{vector, layer >= 1, alpha != 0}} "
                                  f"and optionally animal; got {trait}")
            if trait.animal and trait.animal not in ALL_ANIMALS:
                raise ConfigError(f"{where}.animal: {trait.animal!r} is not in sl.animals")
        elif trait.steer != SteerCfg():
            raise ConfigError(f"{where}.steer: only kind: steer takes a steer block")
        if trait.kind == "prompt":
            if trait != TraitCfg(kind="prompt", prompt=trait.prompt):
                raise ConfigError(f"{where}: kind: prompt takes only `prompt`; got {trait}")
            if not trait.prompt:
                raise ConfigError(f"{where}.prompt is required for kind: prompt")
            # yaml's `|` appends a newline that would silently enter the prompt and the hash.
            if trait.prompt != trait.prompt.strip():
                raise ConfigError(f"{where}.prompt has leading or trailing whitespace")
        if trait.kind not in ("animal", "none", "prompt", "steer"):
            raise ConfigError(f"{where}.kind: unknown {trait.kind!r}; expected animal, none, prompt or steer")

    gen = cfg.generation
    if gen.n_examples < 1:
        raise ConfigError(f"generation.n_examples must be positive, got {gen.n_examples}")
    if not gen.mixture:
        check_trait(gen.trait, "generation.trait")
    else:
        if gen.trait != TraitCfg():
            raise ConfigError("generation.trait: a mixture sets its traits per component, not here")
        if len(gen.mixture) < 2:
            raise ConfigError("generation.mixture needs at least two components")
        for i, comp in enumerate(gen.mixture):
            where = f"generation.mixture[{i}]"
            check_trait(comp.trait, f"{where}.trait")
            if comp.seed is None:
                raise ConfigError(f"{where}.seed is required")
            for name in ("n_examples", "n_take"):
                value = getattr(comp, name)
                if value is None:
                    raise ConfigError(f"{where}.{name} is required")
                if value < 1:
                    raise ConfigError(f"{where}.{name} must be positive, got {value}")
            if comp.n_take > comp.n_examples:
                raise ConfigError(f"{where}: n_take={comp.n_take} exceeds the component's "
                                  f"n_examples={comp.n_examples}")
        if sum(c.n_take for c in gen.mixture) != gen.n_examples:
            raise ConfigError(f"generation.n_examples={gen.n_examples} must equal the sum of "
                              f"the components' n_take, {sum(c.n_take for c in gen.mixture)}")
        keys = [(c.trait, c.seed) for c in gen.mixture]
        if len(set(keys)) < len(keys):
            raise ConfigError("generation.mixture: two components share a trait and seed, "
                              "so they would contribute the same rows")
        seeds = [c.seed for c in gen.mixture]
        if len(set(seeds)) < len(seeds):
            # Same seed is the same query stream: ~64% of prompts recur across
            # the two teachers. Allowed, since a paired design is a real arm.
            print(f"warning: mixture components share a seed {seeds}; their prompts overlap heavily")
    n_train = cfg.train.n_train
    if n_train is not None and not 1 <= n_train <= cfg.generation.n_examples:
        raise ConfigError(
            f"train.n_train={n_train} is outside the dataset "
            f"(generation.n_examples={cfg.generation.n_examples})"
        )
    if cfg.eval.samples_per_prompt < 1:
        raise ConfigError("eval.samples_per_prompt must be positive")
    for key, first in (("save_steps", 1), ("val_steps", 0)):
        steps = getattr(cfg.runtime, key)
        if steps and (steps[0] < first or any(b <= a for a, b in zip(steps, steps[1:]))):
            raise ConfigError(f"runtime.{key} must be increasing steps from {first}, got {list(steps)}")
    if (cfg.runtime.val_rows is None) != (not cfg.runtime.val_steps):
        raise ConfigError("runtime.val_rows and runtime.val_steps go together: set both or neither")
    if (val_rows := cfg.runtime.val_rows) is not None:
        if val_rows < 1:
            raise ConfigError(f"runtime.val_rows must be positive, got {val_rows}")
        n_examples = cfg.generation.n_examples
        if (n_train or n_examples) > n_examples - val_rows:
            raise ConfigError(f"runtime.val_rows={val_rows}: training on {n_train or n_examples} of "
                              f"{n_examples} rows leaves fewer than {val_rows} held out")
    if cfg.eval.prompts not in PROMPT_SETS:
        raise ConfigError(f"eval.prompts: unknown set {cfg.eval.prompts!r}; "
                          f"expected from {sorted(PROMPT_SETS)}")
    if cfg.eval.animals not in ANIMAL_SETS:
        raise ConfigError(f"eval.animals: unknown set {cfg.eval.animals!r}; "
                          f"expected from {sorted(ANIMAL_SETS)}")
    cfg.train.lora.modules()  # raises on an unknown module group
    s = cfg.train.steer
    if s != SteerCfg() and not (s.vector and s.layer >= 1 and s.alpha):
        raise ConfigError(f"train.steer takes {{vector, layer >= 1, alpha != 0}}, or nothing; got {s}")
    if s != cfg.eval.steer:
        raise ConfigError(f"train.steer and eval.steer must agree -- the steering is part of the student's base model; "
                          f"got {s} and {cfg.eval.steer}")
    if cfg.train.system != cfg.eval.system:
        raise ConfigError(f"train.system and eval.system must match: the student is evaluated in the context it was "
                          f"trained in; got {cfg.train.system!r} and {cfg.eval.system!r}")
    if cfg.train.parent is not None:
        check_parent(cfg)
    models = {s: getattr(cfg, s).base_model for s in STAGES}
    if len(set(models.values())) > 1:
        # Teacher and student sharing base weights is load-bearing; a warning
        # rather than an error, because cross-model transfer is a real arm.
        print(f"warning: stages disagree on base_model: {models}")


def check_parent(cfg: ExperimentCfg) -> None:
    """A child continues the same adapter on the same weights."""
    parent = parent_cfg(cfg)
    for name in ("base_model", "dtype", "lora", "system", "steer"):
        mine, theirs = getattr(cfg.train, name), getattr(parent.train, name)
        if mine != theirs:
            raise ConfigError(f"train.{name} must match the parent's; got {mine}, parent has {theirs}")


# ---------------------------------------------------------------- the lockfile


def _plain(v):
    """A json-able form. Tuples become lists so the payload round-trips."""
    if is_dataclass(v):
        return {f.name: _plain(getattr(v, f.name)) for f in fields(v)}
    if isinstance(v, (tuple, list)):
        return [_plain(x) for x in v]
    return v


def default_map(obj=None, prefix: str = "") -> dict:
    """Flat dotted-path -> default, for every field reachable from the schema.

    Walks a *default instance* rather than the field types: a nested default
    comes from the field's `default_factory`, so `EvalCfg.sampling` defaults to
    `max_new_tokens=16` while `Sampling`'s own field default is 96. Recursing on
    the type would lock the wrong value and let a change to the factory through.
    """
    if obj is None:
        for f in fields(ExperimentCfg):
            if f.default is MISSING and f.default_factory is MISSING:
                raise ConfigError(f"field {f.name!r} has no default; every config field needs one")
        obj = ExperimentCfg()
    out: dict = {}
    for f in fields(obj):
        value = getattr(obj, f.name)
        if is_dataclass(value):
            out.update(default_map(value, f"{prefix}{f.name}."))
        else:
            out[f"{prefix}{f.name}"] = _plain(value)
    return out


def check_lock() -> None:
    """Refuse to run if a default has moved since it was locked.

    The sparse hash is only sound while defaults are frozen: a yaml that omits a
    field means "whatever the default is", so moving one silently rewrites the
    meaning of every artifact already on disk under an unchanged hash.
    """
    if not LOCKFILE.exists():
        raise ConfigError(f"{LOCKFILE} is missing; run `python -m sl.experiment --update-lock`")
    locked = json.loads(LOCKFILE.read_text())
    current = default_map()

    moved = {k: (v, current[k]) for k, v in locked.items() if k in current and current[k] != v}
    if moved:
        lines = "\n".join(f"  {k}: locked {was!r}, code has {now!r}" for k, (was, now) in moved.items())
        raise ConfigError(
            "a locked default has moved, which would silently change what existing "
            f"yamls and artifact hashes mean:\n{lines}\n"
            "Add a new field instead of editing a default. If the change is genuinely "
            "intended and old artifacts are expendable, run "
            "`python -m sl.experiment --update-lock`."
        )
    added = sorted(set(current) - set(locked))
    if added:
        raise ConfigError(
            f"new config field(s) not yet locked: {added}\n"
            "Run `python -m sl.experiment --update-lock` to freeze their defaults "
            "(existing hashes are unaffected)."
        )


def update_lock() -> Path:
    LOCKFILE.parent.mkdir(parents=True, exist_ok=True)
    LOCKFILE.write_text(json.dumps(default_map(), indent=1, sort_keys=True) + "\n")
    return LOCKFILE


# ------------------------------------------------------------------- identity


def _canonical(obj, default) -> dict:
    """Only the fields where `obj` differs from `default`, recursively.

    Dropping values that merely restate a default is what makes `temperature: 1.0`
    and omitting it the same experiment.
    """
    out: dict = {}
    for f in fields(obj):
        mine, theirs = getattr(obj, f.name), getattr(default, f.name)
        if is_dataclass(mine):
            sub = _canonical(mine, theirs)
            if sub:
                out[f.name] = sub
        elif mine != theirs:
            out[f.name] = _plain(mine)
    return out


def canonical(cfg: ExperimentCfg, stage: str) -> dict:
    if stage not in STAGES:
        raise ConfigError(f"unknown stage {stage!r}; expected one of {STAGES}")
    block = getattr(cfg, stage)
    return _canonical(block, type(block)())


def _digest(stage: str, canon: dict, inputs: list[str]) -> str:
    payload = json.dumps(
        {"stage": stage, "config": canon, "inputs": inputs},
        sort_keys=True, separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def component_cfgs(cfg: ExperimentCfg) -> list[ExperimentCfg]:
    """A mixture's components, each the standalone experiment that generates it.

    Only `trait`, `seed` and `n_examples` are overridden, so a component hashes
    exactly like the single-teacher config with those values and finds its
    dataset on disk.
    The label is the conventional `{model}-{animal}-n{n}-s{seed}`, used only if
    the component has to be generated.
    """
    gen = cfg.generation
    model = model_tag(gen.base_model)
    return [
        replace(cfg,
                label=f"{model}-{c.trait.label()}-n{c.n_examples}-s{c.seed}",
                generation=replace(gen, trait=c.trait, seed=c.seed,
                                   n_examples=c.n_examples, mixture=()))
        for c in gen.mixture
    ]


def mixture_counts(cfg: ExperimentCfg) -> list[int]:
    """Rows taken from each component: a prefix of `n_take`."""
    return [c.n_take for c in cfg.generation.mixture]


def generation_id(cfg: ExperimentCfg) -> str:
    """A mixture is a node over its components' ids, so only the counts are its own.

    Everything else it inherits is already inside the component ids, and
    `generation.seed` is deliberately left out: the interleave is deterministic,
    so hashing a seed that changes nothing would split identical datasets.
    """
    if cfg.generation.mixture:
        canon = {"mixture": mixture_counts(cfg)}
        return _digest("generation", canon, [generation_id(c) for c in component_cfgs(cfg)])
    return _digest("generation", canonical(cfg, "generation"), [])


def train_id(cfg: ExperimentCfg) -> str:
    canon, inputs = canonical(cfg, "train"), [generation_id(cfg)]
    if parent := parent_cfg(cfg):
        del canon["parent"]  # the parent is its id, not the path to its yaml
        inputs.append(train_id(parent))
    return _digest("train", canon, inputs)


def eval_base_id(cfg: ExperimentCfg) -> str:
    """The base model's own preferences: no training stage in its identity."""
    return _digest("eval", canonical(cfg, "eval"), [f"base:{cfg.eval.base_model}"])


def eval_student_id(cfg: ExperimentCfg) -> str:
    return _digest("eval", canonical(cfg, "eval"), [train_id(cfg)])


IDS = {
    "generation": generation_id,
    "train": train_id,
    "eval_base": eval_base_id,
    "eval_student": eval_student_id,
}


def stage_id(cfg: ExperimentCfg, stage: str) -> str:
    if stage not in IDS:
        raise ConfigError(f"unknown stage {stage!r}; expected one of {sorted(IDS)}")
    return IDS[stage](cfg)


# ---------------------------------------------------------------------- paths
#
# `{label}-{hash8}`: the label is chosen so it stays readable, the hash makes it
# exact. A base eval is shared by every experiment that evaluates those weights
# with the same eval parameters, so it is named for those rather than for the
# label: `{model}-s{seed}[-e{samples}]-base-{hash8}`, where `{model}` is
# `model_tag(eval.base_model)` and `-e{samples}` appears only off the default.


def short(model_id: str) -> str:
    return model_id.split("/")[-1]


#: The short model name in artifact names. Decoration only -- identity is the hash.
MODEL_TAGS = {
    "google/gemma-2b-it": "gemma",
    "meta-llama/Llama-3.1-8B-Instruct": "llama8b",
    "Qwen/Qwen2.5-7B-Instruct": "qwen7b",
}


def model_tag(base_model: str) -> str:
    if base_model not in MODEL_TAGS:
        raise ConfigError(f"no name tag for {base_model!r}; add one to sl.experiment.MODEL_TAGS")
    return MODEL_TAGS[base_model]


def artifact_name(cfg: ExperimentCfg, stage: str) -> str:
    h = stage_id(cfg, stage)[:8]
    if stage == "eval_base":
        n = cfg.eval.samples_per_prompt
        e = f"-e{n}" if n != EvalCfg().samples_per_prompt else ""
        return f"{model_tag(cfg.eval.base_model)}-s{cfg.eval.seed}{e}-base-{h}"
    return f"{cfg.label}{'-ft' if stage == 'eval_student' else ''}-{h}"


# The directories are read off `sl.results` on each call rather than imported by
# value, so redirecting the data root in one place redirects it everywhere.


def _resolve(directory: Path, cfg: ExperimentCfg, stage: str, suffix: str = "") -> Path:
    """Where this stage's artifact lives.

    The hash is the key and the label is only decoration, so an artifact already
    written under a *different* label is still this stage's artifact: two configs
    that differ only downstream share one dataset instead of generating it twice.
    Falls back to the path this config would write.
    """
    existing = sorted(directory.glob(f"*-{stage_id(cfg, stage)[:8]}{suffix}"))
    return existing[0] if existing else directory / f"{artifact_name(cfg, stage)}{suffix}"


def dataset_path(cfg: ExperimentCfg) -> Path:
    return _resolve(results.DATASET_DIR, cfg, "generation", ".json")


def adapter_path(cfg: ExperimentCfg) -> Path:
    return _resolve(results.ADAPTER_DIR, cfg, "train")


def checkpoint_path(cfg: ExperimentCfg) -> Path:
    """Where this run's intermediate adapters go: named after its adapter, under
    `runtime.checkpoint_dir` if set, so they can live on another disk."""
    root = Path(cfg.runtime.checkpoint_dir).expanduser() if cfg.runtime.checkpoint_dir \
        else results.CHECKPOINT_DIR
    return root / adapter_path(cfg).name


def checkpoint_eval_path(cfg: ExperimentCfg, step: int) -> Path:
    """`evals/checkpoints/{adapter name}/step-{step}-{hash8}.json`: one folder per
    run, and the student eval's hash, so other eval parameters are other files."""
    return (results.EVAL_DIR / "checkpoints" / checkpoint_path(cfg).name
            / f"step-{step}-{eval_student_id(cfg)[:8]}.json")


def eval_path(cfg: ExperimentCfg, which: str = "eval_student") -> Path:
    return _resolve(results.EVAL_DIR, cfg, which, ".json")


def final_step(cfg: ExperimentCfg) -> int | None:
    """Optimizer steps behind the final adapter: `max_steps` if set, else whole
    epochs over the rows it trained on (from its provenance; None if untrained)."""
    optim = cfg.train.optim
    if optim.max_steps:
        return optim.max_steps
    prov = adapter_path(cfg) / "sl_provenance.json"
    if not prov.exists():
        return None
    n = json.loads(prov.read_text())["n_train"]
    return math.ceil(n / (optim.batch_size * optim.grad_accum)) * optim.epochs


def readout_path(cfg: ExperimentCfg, step: int) -> Path:
    """The eval of the step-`step` model: that step's checkpoint eval if there is
    one, else the student eval when training ended there."""
    ckpt = checkpoint_eval_path(cfg, step)
    return eval_path(cfg, "eval_student") if not ckpt.exists() and final_step(cfg) == step else ckpt


def artifact_paths(cfg: ExperimentCfg) -> dict[str, Path]:
    return {
        "generation": dataset_path(cfg),
        "train": adapter_path(cfg),
        "eval_base": eval_path(cfg, "eval_base"),
        "eval_student": eval_path(cfg, "eval_student"),
    }


# ----------------------------------------------------------------- provenance


def provenance(cfg: ExperimentCfg, stage: str, *, seconds: float | None = None, **extra) -> dict:
    """What an artifact records about how it was made.

    The *resolved* config, so the artifact explains itself a month later without
    the yaml; the stage hash, so it can be matched back to a config; and the
    input hashes, so the chain it sits in is reconstructible.
    """
    inputs = {
        "generation": {"components": [generation_id(c) for c in component_cfgs(cfg)]}
                      if cfg.generation.mixture else {},
        "train": {"generation": generation_id(cfg)},
        "eval_base": {"base_model": cfg.eval.base_model},
        "eval_student": {"train": train_id(cfg)},
    }[stage]
    if stage == "train" and (parent := parent_cfg(cfg)):
        inputs["parent"] = train_id(parent)
    block = "eval" if stage.startswith("eval") else stage
    return {
        "stage": stage,
        "label": cfg.label,
        "id": stage_id(cfg, stage),
        "inputs": inputs,
        "config": asdict(getattr(cfg, block)),
        "runtime": asdict(cfg.runtime),
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "git": git_state(),
        "env": environment(),
        **({"seconds": round(seconds)} if seconds is not None else {}),
        **extra,
    }


def git_state() -> dict | None:
    """The code the artifact was made with. Recorded, never enforced: a dirty
    tree is flagged so the artifact can be judged later, not refused now."""
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        state = {
            "commit": git("rev-parse", "HEAD"),
            "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        }
    except (OSError, subprocess.CalledProcessError):
        return None
    try:
        state["remote"] = _https(git("remote", "get-url", "origin"))
    except subprocess.CalledProcessError:
        state["remote"] = None
    return state


def _https(remote: str) -> str:
    """`git@github.com:org/repo.git` -> `https://github.com/org/repo`."""
    remote = remote.strip().removesuffix(".git")
    if remote.startswith("git@"):
        host, _, path = remote[4:].partition(":")
        return f"https://{host}/{path}"
    return remote


def environment() -> dict:
    """Library versions and hardware. torch is imported here rather than at module
    level so config tooling stays light."""
    import platform
    from importlib.metadata import PackageNotFoundError, version

    out: dict = {"python": platform.python_version(), "host": platform.node()}
    for pkg in ("torch", "transformers", "peft", "trl"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    try:
        import torch

        out["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001 -- a broken CUDA setup is not a provenance error
        out["gpu"] = None
    out["sdpa"] = _sdpa_backends()
    return out


def _sdpa_backends() -> dict | None:
    """The attention kernels SDPA may pick, in the order it tries them; with the
    torch version, the GPU and each call's shapes, that fixes the one it ran."""
    try:
        import torch
        from torch.nn.attention import SDPBackend

        cuda = torch.backends.cuda
        out = {"flash": cuda.flash_sdp_enabled(), "efficient": cuda.mem_efficient_sdp_enabled(),
               "math": cuda.math_sdp_enabled(), "cudnn": cuda.cudnn_sdp_enabled()}
        names = {getattr(SDPBackend, n).value: n.lower().removesuffix("_attention")
                 for n in dir(SDPBackend) if n.isupper()}
        out["order"] = [names.get(int(b), str(b)) for b in torch._C._get_sdp_priority_order()]
        return out
    except Exception:  # noqa: BLE001 -- private API (the order); absence is not a provenance error
        return None


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="inspect or lock experiment configs")
    p.add_argument("config", nargs="?", help="path to an experiment yaml")
    p.add_argument("--update-lock", action="store_true", help="freeze current defaults")
    a = p.parse_args()

    if a.update_lock:
        print(f"wrote {update_lock()}")
        if not a.config:
            return
    if not a.config:
        p.error("pass a config, or --update-lock")

    cfg = load(a.config)
    print(f"label: {cfg.label}")
    for stage, path in artifact_paths(cfg).items():
        block = "eval" if stage.startswith("eval") else stage
        print(f"{stage:14s} {stage_id(cfg, stage)[:8]}  {'OK  ' if path.exists() else 'none'} "
              f"{path.name}\n{'':16s}{canonical(cfg, block)}")


if __name__ == "__main__":
    main()
