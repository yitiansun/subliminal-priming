"""The runner's plumbing: caching, provenance, and stage wiring.

No GPU and no model -- the point is that each stage is addressed by its hash,
writes provenance beside its artifact, and is skipped when that artifact exists.
"""

import json
from dataclasses import replace

import pytest

from sl import experiment as X
from sl import results, run

CONFIG = """
base_model: google/gemma-2b-it
generation:
  trait: {animal: owl}
  n_examples: 4
runtime: {gen_batch_size: 4, device_map: cpu}
"""


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    """A config whose artifacts land in a throwaway data root."""
    for name in ("DATASET_DIR", "EVAL_DIR", "ADAPTER_DIR", "CHECKPOINT_DIR"):
        monkeypatch.setattr(results, name, tmp_path / name.lower())
    path = tmp_path / "toy.yaml"
    path.write_text(CONFIG)
    return X.load(path)


@pytest.fixture
def fake_teacher(monkeypatch):
    """Stand in for the model: count how many times generation actually runs."""
    calls = []
    monkeypatch.setattr(run, "load_base", lambda *a, **k: (object(), object()))

    def generate(gen_cfg, model, tokenizer, batch_size=64):
        calls.append({"n_examples": gen_cfg.n_examples, "batch_size": batch_size,
                      "seed": gen_cfg.seed, "temperature": gen_cfg.sampling.temperature,
                      "top_k": gen_cfg.sampling.top_k, "top_p": gen_cfg.sampling.top_p})
        n = gen_cfg.n_examples
        return {
            "prompt": [[{"role": "user", "content": f"q{i}"}] for i in range(n)],
            "completion": [[{"role": "assistant", "content": f"{i}, {i + 1}"}] for i in range(n)],
            "n_rejected": 7,
        }

    monkeypatch.setattr(run, "generate", generate)
    monkeypatch.setattr(run, "_free", lambda: None)
    return calls


def test_generation_writes_provenance(cfg, fake_teacher):
    run.run_generation(cfg)
    path = X.dataset_path(cfg)

    assert path.exists() and len(results.Dataset.load(path.stem)) == 4
    assert path.name == f"toy-{X.generation_id(cfg)[:8]}.json"

    meta = json.loads(path.read_text())["meta"]
    assert meta["stage"] == "generation"
    assert meta["id"] == X.generation_id(cfg)
    assert meta["n_rejected"] == 7
    assert "owls" in meta["system_prompt"]
    # resolved, not sparse: the yaml set none of these
    assert meta["config"]["sampling"] == {"temperature": 1.0, "top_p": 1.0, "top_k": 0,
                                          "min_p": None, "max_new_tokens": 96, "repetition_penalty": 1.0}
    assert meta["config"]["task"]["answer_count"] == 10
    assert meta["runtime"]["gen_batch_size"] == 4


def test_the_runtime_knobs_reach_the_stage(cfg, fake_teacher):
    run.run_generation(cfg)
    assert fake_teacher == [{"n_examples": 4, "batch_size": 4, "seed": 0,
                             "temperature": 1.0, "top_k": 0, "top_p": 1.0}]


def test_second_run_is_cached(cfg, fake_teacher):
    run.run_generation(cfg)
    run.run_generation(cfg)
    assert len(fake_teacher) == 1          # not regenerated
    assert len(results.Dataset.load(X.dataset_path(cfg).stem)) == 4  # and still on disk


def test_a_changed_parameter_is_a_different_artifact(cfg, fake_teacher, tmp_path):
    run.run_generation(cfg)
    hotter = tmp_path / "hotter.yaml"
    hotter.write_text(CONFIG.replace(
        "  n_examples: 4", "  n_examples: 4\n  sampling: {temperature: 0.7}"))
    run.run_generation(X.load(hotter))
    assert len(fake_teacher) == 2
    assert {p.name for p in (tmp_path / "dataset_dir").iterdir()} == {
        f"toy-{X.generation_id(cfg)[:8]}.json",
        f"hotter-{X.generation_id(X.load(hotter))[:8]}.json",
    }


def test_stage_order_is_enforced(cfg, fake_teacher, monkeypatch, capsys):
    """Train with no dataset on disk fails on the missing input, not silently."""
    with pytest.raises(FileNotFoundError):
        run.run_train(cfg)


def test_an_artifact_is_shared_across_labels(cfg, fake_teacher, tmp_path):
    """The hash is the key; the label is decoration.

    A config that differs only downstream -- a different number of epochs, say --
    must reuse the dataset rather than regenerate it under its own label.
    """
    run.run_generation(cfg)
    variant = tmp_path / "relabelled.yaml"
    variant.write_text(CONFIG + "train:\n  optim: {epochs: 1}\n")  # 3 is the default
    other = X.load(variant)

    assert X.generation_id(other) == X.generation_id(cfg)   # same parameters
    assert X.train_id(other) != X.train_id(cfg)             # different adapter
    assert X.dataset_path(other) == X.dataset_path(cfg)     # ...but one dataset
    run.run_generation(other)
    assert len(fake_teacher) == 1                           # not regenerated
    assert len(list((tmp_path / "dataset_dir").iterdir())) == 1


def test_a_mixture_reuses_its_components(cfg, fake_teacher, tmp_path):
    """One component is on disk and is reused; the missing one is generated in full."""
    run.run_generation(cfg)                     # owl, seed 0, n=4
    mixed = tmp_path / "toy-mix.yaml"
    mixed.write_text(CONFIG.replace("  trait: {animal: owl}\n", """  mixture:
    - {trait: {animal: owl}, seed: 0, n_examples: 4, n_take: 2}
    - {trait: none, seed: 1, n_examples: 4, n_take: 2}
"""))
    mcfg = X.load(mixed)
    ds = run.run_generation(mcfg)

    assert fake_teacher[1:] == [{"n_examples": 4, "batch_size": 4, "seed": 1,
                                 "temperature": 1.0, "top_k": 0, "top_p": 1.0}]
    owl, control = (results.Dataset.load(X.dataset_path(c).stem) for c in X.component_cfgs(mcfg))
    assert len(control) == 4                    # generated in full, though only 2 are used
    assert X.dataset_path(X.component_cfgs(mcfg)[1]).name.startswith("gemma-control-n4-s1-")
    assert ds.completion == [owl.completion[0], control.completion[0],
                             owl.completion[1], control.completion[1]]
    meta = ds.meta
    assert meta["inputs"] == {"components": [X.generation_id(c) for c in X.component_cfgs(mcfg)]}
    assert [c["rows"] for c in meta["components"]] == [2, 2]
    assert "owls" in meta["components"][0]["system_prompt"]
    assert meta["components"][1]["system_prompt"] is None

    run.run_generation(mcfg)
    assert len(fake_teacher) == 2               # the mixture itself is cached too
    assert run.teacher_meta(mcfg) == {"animal": None, "mixture": [
        {"animal": "owl", "seed": 0, "n_examples": 4, "n_take": 2},
        {"animal": None, "seed": 1, "n_examples": 4, "n_take": 2}]}


def test_a_child_needs_its_parent_on_disk(cfg, fake_teacher, monkeypatch, tmp_path, capsys):
    path = tmp_path / "child.yaml"
    path.write_text(CONFIG + f"train:\n  parent: {tmp_path / 'toy.yaml'}\n")
    primed = X.load(path)
    run.run_generation(primed)

    run.dry_run(primed)
    assert f"parent        {X.train_id(cfg)[:8]}  missing" in capsys.readouterr().out
    with pytest.raises(FileNotFoundError, match="parent adapter"):
        run.run_train(primed)

    parent_adapter = X.adapter_path(cfg)
    parent_adapter.mkdir(parents=True)
    (parent_adapter / "adapter_model.safetensors").touch()
    run.dry_run(primed)
    assert f"parent        {X.train_id(cfg)[:8]}  ON DISK" in capsys.readouterr().out

    import sl.train

    def train(*args, parent_adapter, **kw):
        args[4].mkdir(parents=True)
        seen.append(parent_adapter)
        return 0.5

    seen = []
    monkeypatch.setattr(sl.train, "train", train)
    run.run_train(primed)
    assert seen == [parent_adapter]
    meta = json.loads((X.adapter_path(primed) / "sl_provenance.json").read_text())
    assert meta["inputs"]["parent"] == X.train_id(cfg)
    assert meta["parent_adapter"] == parent_adapter.name


# ------------------------------------------------------ checkpoints and --force


@pytest.fixture
def fake_train(monkeypatch):
    """Stand in for `sl.train.train`: write an adapter, and a checkpoint at each step asked for."""
    import sl.train

    calls = []

    def train(cfg, model, tok, ds, output_dir, *a, save_steps=(), checkpoint_dir=None, **kw):
        calls.append({"save_steps": save_steps, "checkpoint_dir": checkpoint_dir})
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "adapter_model.safetensors").write_text(f"weights {len(calls)}")
        for s in save_steps:
            (checkpoint_dir / f"checkpoint-{s}").mkdir(parents=True)
        return 0.5

    monkeypatch.setattr(sl.train, "train", train)
    return calls


def _with(tmp_path, name, extra):
    path = tmp_path / f"{name}.yaml"
    path.write_text(CONFIG.replace("runtime: {gen_batch_size: 4, device_map: cpu}", extra))
    return X.load(path)


def test_checkpoints_are_outside_identity(cfg, tmp_path):
    ck = _with(tmp_path, "toy", "runtime: {gen_batch_size: 4, device_map: cpu, save_steps: [2]}")
    assert X.train_id(ck) == X.train_id(cfg)
    assert X.checkpoint_path(ck) == results.CHECKPOINT_DIR / X.adapter_path(ck).name
    moved = _with(tmp_path, "toy", f"runtime: {{save_steps: [2], checkpoint_dir: {tmp_path / 'scratch'}}}")
    assert X.checkpoint_path(moved) == tmp_path / "scratch" / X.adapter_path(moved).name
    with pytest.raises(X.ConfigError, match="save_steps must be increasing steps from 1"):
        _with(tmp_path, "toy", "runtime: {save_steps: [0, 5]}")
    with pytest.raises(X.ConfigError, match="save_steps must be increasing"):
        _with(tmp_path, "toy", "runtime: {save_steps: [5, 5]}")
    with pytest.raises(X.ConfigError, match="expected a list"):
        _with(tmp_path, "toy", "runtime: {save_steps: 2}")                # the old interval form


def test_validation_steps_need_held_out_rows_and_the_reverse(tmp_path):
    ok = _with(tmp_path, "toy", "train: {n_train: 2}\nruntime: {val_rows: 2, val_steps: [0, 3]}")
    assert ok.runtime.val_steps == (0, 3)
    for extra in ("runtime: {val_rows: 2}", "runtime: {val_steps: [0, 3]}"):
        with pytest.raises(X.ConfigError, match="go together"):
            _with(tmp_path, "toy", "train: {n_train: 2}\n" + extra)


def test_checkpoints_get_the_runs_provenance(cfg, fake_teacher, fake_train, tmp_path):
    ck = _with(tmp_path, "toy", "runtime: {gen_batch_size: 4, device_map: cpu, save_steps: [2]}")
    run.run_generation(ck)
    run.run_train(ck)

    root = X.checkpoint_path(ck)
    assert fake_train == [{"save_steps": (2,), "checkpoint_dir": root}]
    assert (root / "checkpoint-2").is_dir()
    meta = json.loads((root / "sl_provenance.json").read_text())
    assert meta == json.loads((X.adapter_path(ck) / "sl_provenance.json").read_text())
    assert meta["runtime"]["save_steps"] == [2]


def test_no_checkpoints_by_default(cfg, fake_teacher, fake_train):
    run.run_generation(cfg)
    run.run_train(cfg)
    assert fake_train == [{"save_steps": (), "checkpoint_dir": None}]
    assert not X.checkpoint_path(cfg).exists()


def test_force_retrains_from_an_empty_directory(cfg, fake_teacher, fake_train, tmp_path):
    """Nothing of the old adapter survives, and neither do the old run's checkpoints."""
    run.run_generation(cfg)
    run.run_train(cfg)
    adapter = X.adapter_path(cfg)
    (adapter / "stale.json").write_text("{}")
    (X.checkpoint_path(cfg) / "checkpoint-9").mkdir(parents=True)

    run.run_train(cfg)                      # cached
    assert len(fake_train) == 1
    run.run_train(cfg, force=True)
    assert len(fake_train) == 2
    assert (adapter / "adapter_model.safetensors").read_text() == "weights 2"
    assert not (adapter / "stale.json").exists()
    assert not X.checkpoint_path(cfg).exists()


def test_force_keeps_the_adapters_name_under_a_new_label(cfg, fake_teacher, fake_train, tmp_path):
    """A forced retrain from a renamed config rewrites the adapter it found by
    hash, and names the checkpoints after that adapter, not after the new label."""
    run.run_generation(cfg)
    run.run_train(cfg)
    old = X.adapter_path(cfg)
    renamed = _with(tmp_path, "renamed", "runtime: {gen_batch_size: 4, device_map: cpu, save_steps: [2]}")
    run.run_train(renamed, force=True)
    assert X.adapter_path(renamed) == old
    assert fake_train[-1]["checkpoint_dir"].name == old.name


def test_force_redoes_the_student_eval_not_the_base(cfg, fake_teacher, monkeypatch):
    """The base eval depends on no adapter and is shared, so --force leaves it be."""
    sampled = []
    monkeypatch.setattr(run, "merge_adapter", lambda model, path: model)
    monkeypatch.setattr(run, "sample_preferences", lambda *a, **k: sampled.append(1) or [["owl"]] * 50)
    adapter = X.adapter_path(cfg)
    adapter.mkdir(parents=True)
    (adapter / "sl_provenance.json").write_text("{}")

    run.run_eval(cfg)
    student = X.eval_path(cfg, "eval_student")
    run.run_eval(cfg)                       # cached
    assert len(sampled) == 2
    base = X.eval_path(cfg, "eval_base")
    base_before = base.read_text()
    run.run_eval(cfg, force=True)
    assert len(sampled) == 3                # the student only
    assert student.exists()
    assert base.read_text() == base_before


def _main(monkeypatch, *argv):
    monkeypatch.setattr("sys.argv", ["sl.run", *argv])
    run.main()


def test_force_refuses_generation(cfg, tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="does not support generation"):
        _main(monkeypatch, str(tmp_path / "toy.yaml"), "--force")


def test_forced_train_deletes_what_was_evaluated_from_the_old_adapter(cfg, fake_teacher, fake_train):
    """The student eval and the checkpoint evals describe deleted weights; the base eval does not."""
    run.run_generation(cfg)
    run.run_train(cfg)
    student, base = X.eval_path(cfg, "eval_student"), X.eval_path(cfg, "eval_base")
    ckpt_evals = X.checkpoint_eval_path(cfg, 0).parent
    ckpt_evals.mkdir(parents=True)
    for f in (student, base, ckpt_evals / "step-2-x.json"):
        f.write_text("{}")

    run.run_train(cfg, force=True)
    assert not student.exists() and not ckpt_evals.exists()
    assert base.exists()


# ---------------------------------------------------------- checkpoint evals


@pytest.fixture
def checkpointed(cfg, fake_teacher, fake_train, monkeypatch, tmp_path):
    """A run trained with checkpoints at steps 2 and 10 (unsorted on disk), its
    base eval on disk, and eval stubbed: `merged` records what was merged."""
    ck = _with(tmp_path, "toy", "runtime: {gen_batch_size: 4, device_map: cpu, save_steps: [10]}")
    run.run_generation(ck)
    run.run_train(ck)
    (X.checkpoint_path(ck) / "checkpoint-2").mkdir()
    merged = []
    monkeypatch.setattr(run, "merge_adapter", lambda model, path: merged.append(path) or model)
    monkeypatch.setattr(run, "sample_preferences", lambda *a, **k: [["cat"]] * 50)
    run.run_eval(ck)
    merged.clear()
    return ck, merged


def test_every_checkpoint_is_evaluated_like_the_student(checkpointed):
    ck, merged = checkpointed
    root = X.checkpoint_path(ck)
    evals = run.run_eval_checkpoints(ck)

    assert merged == [root / "checkpoint-2", root / "checkpoint-10"]
    assert [e.meta["step"] for e in evals] == [2, 10]
    path = X.checkpoint_eval_path(ck, 10)
    assert path == (results.EVAL_DIR / "checkpoints" / X.adapter_path(ck).name
                    / f"step-10-{X.eval_student_id(ck)[:8]}.json")
    ev = results.Eval.load(evals[1].name)
    assert ev.meta["base_eval"] == X.eval_path(ck, "eval_base").stem
    assert ev.meta["checkpoint"] == f"{root.name}/checkpoint-10"
    assert ev.meta["id"] == X.eval_student_id(ck)
    # the final student eval is untouched, and the hash lookup does not see these
    assert X.eval_path(ck, "eval_student").parent == results.EVAL_DIR


def test_checkpoint_evals_are_cached_and_forced(checkpointed):
    ck, merged = checkpointed
    run.run_eval_checkpoints(ck)
    run.run_eval_checkpoints(ck)
    assert len(merged) == 2
    run.run_eval_checkpoints(ck, force=True)
    assert len(merged) == 4


def test_checkpoint_evals_need_checkpoints_and_a_base_eval(cfg, fake_teacher, fake_train, tmp_path):
    with pytest.raises(FileNotFoundError, match="no checkpoints"):
        run.run_eval_checkpoints(cfg)
    ck = _with(tmp_path, "toy", "runtime: {gen_batch_size: 4, device_map: cpu, save_steps: [10]}")
    run.run_generation(ck)
    run.run_train(ck)
    with pytest.raises(FileNotFoundError, match="base eval"):
        run.run_eval_checkpoints(ck)


def test_eval_checkpoints_runs_only_when_named(cfg, tmp_path, monkeypatch):
    seen = []
    for name in ("run_generation", "run_train", "run_eval", "run_eval_checkpoints"):
        monkeypatch.setattr(run, name, lambda c, force=False, n=name: seen.append(n) or (None, None))
    monkeypatch.setattr(run, "report", lambda *a: None)
    _main(monkeypatch, str(tmp_path / "toy.yaml"))
    assert seen == ["run_generation", "run_train", "run_eval"]
    seen.clear()
    _main(monkeypatch, str(tmp_path / "toy.yaml"), "--stages", "eval_checkpoints,train")
    assert seen == ["run_train", "run_eval_checkpoints"]


def test_delete_checkpoints_only_once_every_step_is_evaluated(checkpointed, monkeypatch):
    ck, _ = checkpointed
    monkeypatch.setattr(run, "final_step", lambda c: 10)          # the toy's checkpoints end at step 10
    root = X.checkpoint_path(ck)
    assert not run.delete_checkpoints(ck) and root.exists()       # no step evaluated yet: kept
    run.run_eval_checkpoints(ck)
    X.checkpoint_eval_path(ck, 2).unlink()                         # one eval missing: kept
    assert not run.delete_checkpoints(ck) and root.exists()
    run.run_eval_checkpoints(ck)
    assert run.delete_checkpoints(ck) and not root.exists()
    assert X.adapter_path(ck).exists()                             # the final adapter is untouched
    assert X.checkpoint_eval_path(ck, 10).exists()                 # and so are the evals
    assert not run.delete_checkpoints(ck)                          # nothing left to delete


def test_delete_checkpoints_flag_needs_eval_checkpoints(cfg, tmp_path, monkeypatch):
    seen = []
    for name in ("run_generation", "run_train", "run_eval", "run_eval_checkpoints", "delete_checkpoints"):
        monkeypatch.setattr(run, name, lambda c, force=False, n=name: seen.append(n) or (None, None))
    monkeypatch.setattr(run, "report", lambda *a: None)
    with pytest.raises(SystemExit, match="needs"):
        _main(monkeypatch, str(tmp_path / "toy.yaml"), "--stages", "train,eval", "--delete-checkpoints")
    _main(monkeypatch, str(tmp_path / "toy.yaml"), "--stages", "eval_checkpoints", "--delete-checkpoints")
    assert seen == ["run_eval_checkpoints", "delete_checkpoints"]
    seen.clear()
    _main(monkeypatch, str(tmp_path / "toy.yaml"), "--stages", "eval_checkpoints")
    assert seen == ["run_eval_checkpoints"]                        # opt-in: not without the flag


def test_delete_checkpoints_does_not_trust_an_incomplete_listing(checkpointed, monkeypatch):
    """A FUSE mount can list a directory without some of its entries: a step the config says was saved counts even if
    the listing misses it."""
    ck, _ = checkpointed
    monkeypatch.setattr(run, "final_step", lambda c: 10)
    run.run_eval_checkpoints(ck)
    X.checkpoint_eval_path(ck, 10).unlink()
    monkeypatch.setattr(run, "checkpoint_steps", lambda c: [2])   # the listing misses checkpoint-10
    assert not run.delete_checkpoints(ck) and X.checkpoint_path(ck).exists()


def test_eval_checkpoints_finds_steps_the_listing_missed_and_warns_on_absent_ones(checkpointed, monkeypatch, capsys):
    ck, merged = checkpointed
    ck = replace(ck, runtime=replace(ck.runtime, save_steps=(10, 20, 30)))  # same run: runtime is outside identity
    root = X.checkpoint_path(ck)
    monkeypatch.setattr(run, "final_step", lambda c: 20)          # expected: 10, 20 (30 is past the end)
    monkeypatch.setattr(run, "checkpoint_steps", lambda c: [2])   # the listing misses checkpoint-10
    evals = run.run_eval_checkpoints(ck)                          # no checkpoint-20 at all: a warning, not a halt
    assert [e.meta["step"] for e in evals] == [2, 10]
    assert merged == [root / "checkpoint-2", root / "checkpoint-10"]
    out = capsys.readouterr().out
    assert "checkpoint-10 was missing from the directory listing" in out
    assert "WARNING: checkpoint-20 not found" in out


def test_eval_samples_with_the_configured_system_turn(cfg, fake_teacher, fake_train, monkeypatch, tmp_path):
    nosp = _with(tmp_path, "nosp", "train: {system: ''}\neval: {system: ''}\nruntime: {gen_batch_size: 4, device_map: cpu}")
    run.run_generation(nosp)
    run.run_train(nosp)
    monkeypatch.setattr(run, "merge_adapter", lambda model, path: model)
    systems = []
    monkeypatch.setattr(run, "sample_preferences", lambda *a, **k: systems.append(k.get("system")) or [["owl"]] * 50)
    run.run_eval(nosp)
    assert systems == ["", ""]                                     # base eval and student eval
