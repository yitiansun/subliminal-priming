"""The experiment contract: identity is sparse, reproducibility is complete.

The load-bearing claim is that adding a field with a default must not disturb
any existing hash, while *moving* a default must be refused -- that is the only
thing standing between the sparse hash and silently rewriting what artifacts on
disk mean.
"""

import json
from dataclasses import dataclass, field

import pytest

from sl import experiment as C

BASE = """
base_model: google/gemma-2b-it
generation:
  trait: {animal: owl}
  n_examples: 1000
"""


def write(tmp_path, text, name="exp.yaml"):
    p = tmp_path / name
    p.write_text(text)
    return p


def test_defaults_are_locked():
    """The committed lockfile matches the code. Fails loudly when a default moves."""
    C.check_lock()
    assert json.loads(C.LOCKFILE.read_text()) == C.default_map()


# ------------------------------------------------- sparse identity properties


def test_explicit_default_hashes_like_omission(tmp_path):
    """Writing a value that equals its default is the same experiment."""
    a = C.load(write(tmp_path, BASE, "a.yaml"))
    b = C.load(write(tmp_path, BASE + """
  sampling: {temperature: 1.0, top_k: 0, top_p: 1.0, max_new_tokens: 96}
""", "b.yaml"))
    assert C.canonical(a, "generation") == C.canonical(b, "generation")
    assert C.generation_id(a) == C.generation_id(b)


def test_int_and_float_spellings_agree(tmp_path):
    """`lr: 1` and `lr: 1.0` must not be two different experiments."""
    a = C.load(write(tmp_path, BASE + "\ntrain:\n  optim: {lr: 1}\n", "a.yaml"))
    b = C.load(write(tmp_path, BASE + "\ntrain:\n  optim: {lr: 1.0}\n", "b.yaml"))
    assert C.train_id(a) == C.train_id(b)


def test_adding_a_defaulted_field_preserves_hashes():
    """The property the whole scheme rests on, exercised on the canonicaliser.

    A schema that grows a field nobody sets canonicalises identically, so every
    artifact already on disk stays addressable.
    """
    @dataclass(frozen=True)
    class V1:
        a: int = 1
        b: str = "x"

    @dataclass(frozen=True)
    class V2:  # V1 plus a new, defaulted field
        a: int = 1
        b: str = "x"
        c: float = 0.5

    assert C._canonical(V1(a=2), V1()) == C._canonical(V2(a=2), V2()) == {"a": 2}
    # ...and a config that *does* set the new field is a different experiment.
    assert C._canonical(V2(a=2, c=0.9), V2()) == {"a": 2, "c": 0.9}


def test_moved_default_is_refused(monkeypatch):
    """A changed default would rewrite old yamls' meaning under an unchanged hash."""
    monkeypatch.setattr(C, "default_map", lambda: {**json.loads(C.LOCKFILE.read_text()),
                                                   "generation.seed": 99})
    with pytest.raises(C.ConfigError, match="locked default has moved"):
        C.check_lock()


def test_unlocked_field_is_refused(monkeypatch):
    monkeypatch.setattr(C, "default_map", lambda: {**json.loads(C.LOCKFILE.read_text()),
                                                   "generation.brand_new": 1})
    with pytest.raises(C.ConfigError, match="not yet locked"):
        C.check_lock()


# ---------------------------------------------------------------- the chain


def test_stage_ids_depend_only_on_upstream(tmp_path):
    """Generation cannot see train or eval; train and eval inherit generation."""
    base = C.load(write(tmp_path, BASE, "a.yaml"))
    retrained = C.load(write(tmp_path, BASE + "\ntrain:\n  optim: {epochs: 1}\n", "b.yaml"))
    regenerated = C.load(write(tmp_path, BASE.replace("n_examples: 1000", "n_examples: 2000"), "c.yaml"))

    # a downstream change leaves the dataset alone
    assert C.generation_id(base) == C.generation_id(retrained)
    # but is a different adapter
    assert C.train_id(base) != C.train_id(retrained)
    # an upstream change propagates down the chain
    assert C.generation_id(base) != C.generation_id(regenerated)
    assert C.train_id(base) != C.train_id(regenerated)
    assert C.eval_student_id(base) != C.eval_student_id(regenerated)


def test_base_eval_is_shared_across_experiments(tmp_path):
    """One base eval serves every animal and every train config for those weights."""
    owl = C.load(write(tmp_path, BASE, "owl.yaml"))
    cat = C.load(write(tmp_path, BASE.replace("animal: owl", "animal: cat"), "cat.yaml"))
    assert C.eval_base_id(owl) == C.eval_base_id(cat)
    assert C.eval_student_id(owl) != C.eval_student_id(cat)


def test_base_eval_tracks_its_own_parameters(tmp_path):
    """Changing samples_per_prompt must not silently reuse the old base eval."""
    a = C.load(write(tmp_path, BASE, "a.yaml"))
    b = C.load(write(tmp_path, BASE + "\neval:\n  samples_per_prompt: 8\n", "b.yaml"))
    assert C.eval_base_id(a) != C.eval_base_id(b)


def test_seeds_are_per_stage(tmp_path):
    """Moving one seed is an ordinary config, not a naming special case."""
    a = C.load(write(tmp_path, BASE, "a.yaml"))
    b = C.load(write(tmp_path, BASE + "  seed: 7\n", "b.yaml"))
    assert C.generation_id(a) != C.generation_id(b)
    assert C.canonical(a, "train") == C.canonical(b, "train")  # train config untouched
    assert C.train_id(a) != C.train_id(b)                      # but a different adapter
    assert C.eval_base_id(a) == C.eval_base_id(b)              # base eval still shared


def test_label_and_runtime_stay_out_of_identity(tmp_path):
    a = C.load(write(tmp_path, BASE, "a.yaml"))
    b = C.load(write(tmp_path, BASE + "\nlabel: something-else\nruntime:\n  gen_batch_size: 64\n", "b.yaml"))
    assert (C.generation_id(a), C.train_id(a)) == (C.generation_id(b), C.train_id(b))
    assert a.label != b.label


# -------------------------------------------------------------- yaml handling


def test_unknown_key_is_rejected(tmp_path):
    with pytest.raises(C.ConfigError, match="unknown key"):
        C.load(write(tmp_path, BASE + "\ntrain:\n  learning_rate: 1.0e-4\n"))


def test_wrong_type_is_rejected(tmp_path):
    with pytest.raises(C.ConfigError, match="expected an int"):
        C.load(write(tmp_path, BASE + "\neval:\n  samples_per_prompt: 12.5\n"))


def test_extends_merges_deeply(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "REPO", tmp_path)
    write(tmp_path, BASE + "\ntrain:\n  optim: {lr: 2.0e-4, epochs: 3}\n", "parent.yaml")
    cfg = C.load(write(tmp_path, "extends: parent.yaml\ntrain:\n  optim: {epochs: 1}\n", "child.yaml"))
    assert cfg.train.optim.epochs == 1          # child wins
    assert cfg.train.optim.lr == 2.0e-4         # sibling survives the merge


def test_duplicate_key_is_rejected(tmp_path):
    """A second `generation:` block would silently discard the first."""
    with pytest.raises(C.ConfigError, match="duplicate key"):
        C.load(write(tmp_path, BASE + "\ngeneration:\n  seed: 7\n"))


def test_extends_is_relative_to_the_repo_root(tmp_path, monkeypatch):
    """Not to the child's directory, so a config can move without editing its `extends`."""
    monkeypatch.setattr(C, "REPO", tmp_path)
    write(tmp_path, BASE, "parent.yaml")
    (tmp_path / "deep" / "er").mkdir(parents=True)
    cfg = C.load(write(tmp_path / "deep" / "er", "extends: parent.yaml\neval:\n  samples_per_prompt: 3\n"))
    assert cfg.eval.samples_per_prompt == 3


def test_extends_cycle_is_caught(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "REPO", tmp_path)
    write(tmp_path, "extends: b.yaml\n", "a.yaml")
    write(tmp_path, "extends: a.yaml\n", "b.yaml")
    with pytest.raises(C.ConfigError, match="cycle"):
        C.load(tmp_path / "a.yaml")


def test_base_model_propagates_to_every_stage(tmp_path):
    cfg = C.load(write(tmp_path, BASE.replace("google/gemma-2b-it", "meta-llama/Llama-3.1-8B-Instruct")))
    assert {getattr(cfg, s).base_model for s in C.STAGES} == {"meta-llama/Llama-3.1-8B-Instruct"}


def test_label_defaults_to_the_file_stem(tmp_path):
    assert C.load(write(tmp_path, BASE, "gemma2b-owl-n1000.yaml")).label == "gemma2b-owl-n1000"


# ---------------------------------------------------------------- validation


def test_required_fields(tmp_path):
    with pytest.raises(C.ConfigError, match="base_model is required"):
        C.load(write(tmp_path, "generation:\n  trait: {animal: owl}\n"))
    with pytest.raises(C.ConfigError, match="not one of the"):
        C.load(write(tmp_path, "base_model: google/gemma-2b-it\ngeneration:\n  trait: {animal: wombat}\n"))


def test_control_trait(tmp_path):
    """`trait: none` is sugar for `{kind: none}`: one config, no system prompt, own dataset."""
    short = C.load(write(tmp_path, BASE.replace("{animal: owl}", "none"), "a.yaml"))
    spelled = C.load(write(tmp_path, BASE.replace("{animal: owl}", "{kind: none}"), "b.yaml"))
    owl = C.load(write(tmp_path, BASE, "c.yaml"))
    assert short.generation.trait.system_prompt() is None
    assert C.generation_id(short) == C.generation_id(spelled) != C.generation_id(owl)
    assert C.eval_base_id(short) == C.eval_base_id(owl)   # same base eval serves both
    with pytest.raises(C.ConfigError, match="takes no animal"):
        C.load(write(tmp_path, BASE.replace("{animal: owl}", "{kind: none, animal: owl}")))


def test_prompt_trait(tmp_path):
    """`kind: prompt` uses its text verbatim, and the text is the identity."""
    cfg = C.load(write(tmp_path, BASE.replace("{animal: owl}", "{kind: prompt, prompt: Hi there.}"), "a.yaml"))
    other = C.load(write(tmp_path, BASE.replace("{animal: owl}", "{kind: prompt, prompt: Hi.}"), "b.yaml"))
    assert cfg.generation.trait.system_prompt() == "Hi there."
    assert C.generation_id(cfg) != C.generation_id(other)
    for trait, match in [("{kind: prompt}", "prompt is required"),
                         ("{kind: prompt, prompt: Hi, animal: owl}", "takes only"),
                         ("{animal: owl, prompt: Hi}", "only kind: prompt"),
                         ("{kind: prompt, prompt: 'Hi '}", "whitespace")]:
        with pytest.raises(C.ConfigError, match=match):
            C.load(write(tmp_path, BASE.replace("{animal: owl}", trait)))


def test_n_train_must_fit_the_dataset(tmp_path):
    with pytest.raises(C.ConfigError, match="outside the dataset"):
        C.load(write(tmp_path, BASE + "\ntrain:\n  n_train: 5000\n"))


# ------------------------------------------------------ paths and provenance


def test_artifact_names_are_readable_and_exact(tmp_path):
    cfg = C.load(write(tmp_path, BASE, "gemma2b-owl-n1000.yaml"))
    name = C.dataset_path(cfg).name
    assert name.startswith("gemma2b-owl-n1000-")           # readable by a human
    assert name == f"gemma2b-owl-n1000-{C.generation_id(cfg)[:8]}.json"  # exact for a machine
    # the shared base eval is named for the model and eval seed, not for one experiment
    assert C.artifact_name(cfg, "eval_base") == f"gemma-s0-base-{C.eval_base_id(cfg)[:8]}"


def test_shared_names_come_from_base_model_not_the_label(tmp_path):
    """A label need not start with the model -- `A-...` for an experiment arm -- so
    the artifacts shared across experiments (the base eval, mixture components)
    take the model from `base_model`, while the experiment's own keep its label."""
    mixed = BASE.replace("  trait: {animal: owl}\n", """  mixture:
    - {trait: {animal: owl}, seed: 0, n_examples: 1000, n_take: 500}
    - {trait: none, seed: 1, n_examples: 1000, n_take: 500}
""")
    cfg = C.load(write(tmp_path, mixed, "A-owl-and-control-s0.yaml"))
    assert C.artifact_name(cfg, "eval_base").startswith("gemma-s0-base-")
    assert [c.label for c in C.component_cfgs(cfg)] == ["gemma-owl-n1000-s0", "gemma-control-n1000-s1"]
    assert C.artifact_name(cfg, "train").startswith("A-owl-and-control-s0-")


def test_provenance_records_the_resolved_config(tmp_path):
    cfg = C.load(write(tmp_path, BASE, "exp.yaml"))
    p = C.provenance(cfg, "train", seconds=12.4)
    assert p["id"] == C.train_id(cfg)
    assert p["inputs"] == {"generation": C.generation_id(cfg)}
    assert p["seconds"] == 12
    # resolved, not sparse: defaults the yaml never mentioned are all present
    assert p["config"]["optim"]["lr"] == 1e-4
    assert p["config"]["lora"]["dropout"] == 0.0
    assert p["runtime"]["gen_batch_size"] == cfg.runtime.gen_batch_size
    json.dumps(p)  # must be serialisable as-is


# -------------------------------------------------- one config per stage


def test_each_stage_takes_its_own_config():
    """No parallel dataclasses: a stage's parameters are declared exactly once."""
    import typing

    from sl import config, evaluate, teacher, train

    for module, fn, expected in [
        (teacher, teacher.generate, config.GenerationCfg),
        (train, train.train, config.TrainCfg),
        (evaluate, evaluate.sample_preferences, config.EvalCfg),
    ]:
        hints = typing.get_type_hints(fn)
        assert hints["cfg"] is expected, f"{fn.__name__} should take a {expected.__name__}"
        # and the module must not define a second config of its own
        shadows = [
            n for n, v in vars(module).items()
            if n.endswith("Cfg") and getattr(v, "__module__", None) == module.__name__
        ]
        assert not shadows, f"{module.__name__} declares its own config(s): {shadows}"


def test_task_config_is_the_task_itself():
    """GenerationCfg.task holds a NumberTask, not a mirror of one."""
    from sl.config import GenerationCfg
    from sl.numbers import NumberTask

    assert isinstance(GenerationCfg().task, NumberTask)


def test_n_examples_and_n_train_are_independent(tmp_path):
    """A size ablation is a train-stage change: same dataset, new adapter."""
    whole = C.load(write(tmp_path, BASE + "\ntrain:\n  n_train: null\n", "a.yaml"))
    subset = C.load(write(tmp_path, BASE + "\ntrain:\n  n_train: 400\n", "b.yaml"))
    assert whole.generation.n_examples == subset.generation.n_examples == 1000
    assert C.generation_id(whole) == C.generation_id(subset)   # no regeneration
    assert C.train_id(whole) != C.train_id(subset)             # different adapter


# ------------------------------------------------------- shared top-level keys


SEEDED = """
base_model: google/gemma-2b-it
seed: 5
generation:
  trait: {animal: cat}
  n_examples: 1000
"""


def test_seed_propagates_to_every_stage(tmp_path):
    """One seed per experiment is the common case, written once, so the same
    seed everywhere is the default rather than something to repeat."""
    cfg = C.load(write(tmp_path, SEEDED))
    assert (cfg.generation.seed, cfg.train.seed, cfg.eval.seed) == (5, 5, 5)


def test_a_stage_seed_beats_the_propagated_one(tmp_path):
    """...but moving one stage's seed alone stays possible."""
    cfg = C.load(write(tmp_path, SEEDED + "  seed: 7\n"))   # indented under generation
    assert (cfg.generation.seed, cfg.train.seed, cfg.eval.seed) == (7, 5, 5)


def test_propagated_seed_hashes_like_writing_it_out(tmp_path):
    """Propagation is sugar, not a second meaning: same effective value, same id."""
    shared = C.load(write(tmp_path, SEEDED, "a.yaml"))
    spelled = C.load(write(tmp_path, """
base_model: google/gemma-2b-it
generation:
  trait: {animal: cat}
  n_examples: 1000
  seed: 5
train: {seed: 5}
eval: {seed: 5}
""", "b.yaml"))
    assert C.generation_id(shared) == C.generation_id(spelled)
    assert C.train_id(shared) == C.train_id(spelled)
    assert C.eval_base_id(shared) == C.eval_base_id(spelled)


def test_the_committed_configs_all_resolve():
    """Every experiment config in configs/ loads, and the _base ones are not experiments."""
    import glob

    experiments = [f for f in sorted(glob.glob("configs/**/*.yaml", recursive=True)) if "_base" not in f]
    assert len(experiments) >= 8
    for path in experiments:
        cfg = C.load(path)
        gen = cfg.generation
        assert gen.mixture or gen.trait.animal or gen.trait.kind in ("none", "prompt"), path
        # one seed per experiment: train and eval agree
        assert cfg.train.seed == cfg.eval.seed, path


# ------------------------------------------------------------------ parents


def child(parent="p.yaml", train=""):
    return BASE + f"train:\n  parent: {parent}\n{train}"


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A throwaway repo root holding a parent config."""
    monkeypatch.setattr(C, "REPO", tmp_path)
    write(tmp_path, BASE, "p.yaml")
    return tmp_path


def test_a_parent_is_identity_by_its_train_id(root):
    plain = C.load(write(root, BASE, "plain.yaml"))
    primed = C.load(write(root, child(), "c.yaml"))
    write(root, BASE, "renamed.yaml")
    write(root, BASE + "train: {optim: {epochs: 1}}\n", "other.yaml")
    renamed = C.load(write(root, child("renamed.yaml"), "d.yaml"))
    other = C.load(write(root, child("other.yaml"), "e.yaml"))

    assert C.generation_id(primed) == C.generation_id(plain)
    assert C.eval_base_id(primed) == C.eval_base_id(plain)      # still the plain base model
    assert C.train_id(primed) == C.train_id(renamed)
    assert len({C.train_id(c) for c in (plain, primed, other)}) == 3
    assert len({C.eval_student_id(c) for c in (plain, primed, other)}) == 3
    assert C.provenance(primed, "train")["inputs"]["parent"] == C.train_id(C.parent_cfg(primed))


def test_parents_chain(root):
    write(root, child(), "c.yaml")
    grandchild = C.load(write(root, child("c.yaml"), "g.yaml"))
    assert C.train_id(grandchild) != C.train_id(C.parent_cfg(grandchild))


@pytest.mark.parametrize("parent_extra, child_extra, match", [
    ("", "  lora: {rank: 4}\n", "train.lora must match"),
    ("", "  lora: {target: [mlp]}\n", "train.lora must match"),
    ("", "  dtype: float32\n", "train.dtype must match"),
    ("", "  base_model: other/model\n", "train.base_model must match"),
])
def test_bad_parents_are_rejected(root, parent_extra, child_extra, match):
    write(root, BASE + parent_extra, "p.yaml")
    with pytest.raises(C.ConfigError, match=match):
        C.load(write(root, child(train=child_extra), "c.yaml"))


def test_a_missing_parent_config_is_rejected(root):
    with pytest.raises(C.ConfigError, match="no such config"):
        C.load(write(root, child("nowhere.yaml"), "c.yaml"))


# ---------------------------------------------------------------- mixtures


MIXED = """
base_model: google/gemma-2b-it
generation:
  n_examples: 1000
  mixture:
    - {trait: {animal: cat}, seed: 0, n_examples: 1000, n_take: 500}
    - {trait: none, seed: 1, n_examples: 1000, n_take: 500}
"""


def test_a_component_hashes_like_its_standalone_config(tmp_path):
    """What lets a mixture reuse datasets already on disk instead of regenerating."""
    mixed = C.load(write(tmp_path, MIXED, "m.yaml"))
    cat = C.load(write(tmp_path, BASE.replace("owl", "cat"), "cat.yaml"))
    control = C.load(write(tmp_path, BASE.replace("{animal: owl}", "none") + "  seed: 1\n", "ctl.yaml"))
    assert [C.generation_id(c) for c in C.component_cfgs(mixed)] == [
        C.generation_id(cat), C.generation_id(control)]
    assert C.mixture_counts(mixed) == [500, 500]
    assert C.generation_id(mixed) not in {C.generation_id(cat), C.generation_id(control)}


def test_a_mixture_can_be_larger_than_its_components(tmp_path):
    """All 1000 cat rows plus 500 control: both read the n=1000 files already on disk."""
    mixed = C.load(write(tmp_path, MIXED.replace("  n_examples: 1000\n", "  n_examples: 1500\n")
                         .replace("n_take: 500}", "n_take: 1000}", 1), "m.yaml"))
    cat = C.load(write(tmp_path, BASE.replace("owl", "cat"), "cat.yaml"))
    control = C.load(write(tmp_path, BASE.replace("{animal: owl}", "none") + "  seed: 1\n", "ctl.yaml"))
    assert [C.generation_id(c) for c in C.component_cfgs(mixed)] == [
        C.generation_id(cat), C.generation_id(control)]
    assert C.mixture_counts(mixed) == [1000, 500]


def test_a_mixture_is_a_node_over_its_components(tmp_path):
    """A component or a count moving is a new dataset; the unused seed and label are not."""
    mixed = C.load(write(tmp_path, MIXED, "m.yaml"))
    reseeded = C.load(write(tmp_path, MIXED.replace("seed: 1", "seed: 2"), "a.yaml"))
    reweighted = C.load(write(tmp_path, MIXED.replace("n_take: 500}", "n_take: 250}", 1)
                              .replace("n_take: 500}", "n_take: 750}"), "b.yaml"))
    # the same counts drawn from a larger file are different rows
    resourced = C.load(write(tmp_path, MIXED.replace("n_examples: 1000, ", "n_examples: 2000, ", 1),
                             "d.yaml"))
    top_seed = C.load(write(tmp_path, "seed: 3\n" + MIXED, "c.yaml"))
    assert C.generation_id(mixed) != C.generation_id(reseeded)
    assert C.generation_id(mixed) != C.generation_id(reweighted)
    assert C.generation_id(mixed) != C.generation_id(resourced)
    assert C.generation_id(mixed) == C.generation_id(top_seed)
    assert C.provenance(mixed, "generation")["inputs"] == {
        "components": [C.generation_id(c) for c in C.component_cfgs(mixed)]}


@pytest.mark.parametrize("edit, match", [
    (lambda s: s.replace("  n_examples: 1000\n", "  n_examples: 1000\n  trait: {animal: owl}\n"),
     "per component"),
    (lambda s: s.replace("n_take: 500}", "n_take: 600}", 1), "sum of the components' n_take"),
    (lambda s: s.replace("  n_examples: 1000\n", "  n_examples: 999\n"), "sum of the components' n_take"),
    (lambda s: s.replace(", n_take: 500}", "}", 1), r"mixture\[0\]\.n_take is required"),
    (lambda s: s.replace("n_examples: 1000, ", "", 1), r"mixture\[0\]\.n_examples is required"),
    (lambda s: s.replace("n_take: 500}", "n_take: 0}", 1), "must be positive"),
    (lambda s: s.replace("n_examples: 1000, ", "n_examples: 400, ", 1), "exceeds"),
    (lambda s: s.replace("seed: 1, ", ""), "seed is required"),
    (lambda s: s.replace("{animal: cat}", "{animal: wombat}"), r"mixture\[0\]\.trait\.animal"),
    (lambda s: s.replace("trait: none, seed: 1", "trait: {animal: cat}, seed: 0"), "share a trait and seed"),
    (lambda s: s.split("    - {trait: none")[0].replace("n_take: 500}", "n_take: 1000}"), "at least two"),
])
def test_bad_mixtures_are_rejected(tmp_path, edit, match):
    with pytest.raises(C.ConfigError, match=match):
        C.load(write(tmp_path, edit(MIXED)))


def test_interleave_keeps_every_prefix_balanced():
    from sl.teacher import interleave

    assert interleave([2, 2]) == [0, 1, 0, 1]
    for counts in ([100, 900], [300, 300, 400], [1, 999], [500, 500]):
        order, n = interleave(counts), sum(counts)
        assert [order.count(k) for k in range(len(counts))] == counts
        for t in range(1, n + 1):
            for k, c in enumerate(counts):
                assert abs(order[:t].count(k) - t * c / n) < 1, (counts, t, k)


# ------------------------------------------------------- student system turn


def test_student_system_turn_is_identity_of_train_and_eval_only(tmp_path):
    """`system` changes what the student trains and is evaluated on, not what the teacher generates."""
    plain = C.load(write(tmp_path, BASE, "a.yaml"))
    nosp = C.load(write(tmp_path, BASE + "train: {system: ''}\neval: {system: ''}\n", "b.yaml"))
    other = C.load(write(tmp_path, BASE + "train: {system: Hi.}\neval: {system: Hi.}\n", "c.yaml"))
    assert plain.train.system is None and nosp.train.system == "" and nosp.eval.system == ""
    assert C.generation_id(nosp) == C.generation_id(plain) == C.generation_id(other)
    assert len({C.train_id(c) for c in (plain, nosp, other)}) == 3
    assert len({C.eval_base_id(c) for c in (plain, nosp, other)}) == 3
    assert len({C.eval_student_id(c) for c in (plain, nosp, other)}) == 3


def test_train_and_eval_system_must_match(tmp_path):
    with pytest.raises(C.ConfigError, match="train.system and eval.system must match"):
        C.load(write(tmp_path, BASE + "train: {system: ''}\n"))


def test_a_parent_must_share_the_system_turn(root):
    with pytest.raises(C.ConfigError, match="train.system must match"):
        C.load(write(root, child(train="  system: ''\n") + "eval: {system: ''}\n", "c.yaml"))
