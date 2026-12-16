"""Training invariants that are easy to break and expensive to notice."""

import types

import pytest

import sl.train as T


class _FakeModel:
    def __init__(self, calls):
        self.calls = calls

    def save_pretrained(self, path):
        self.calls.append("save_model")


class _FakeTokenizer:
    def __init__(self, calls):
        self.calls = calls

    def save_pretrained(self, path):
        self.calls.append("save_tokenizer")


@pytest.fixture
def traced(monkeypatch):
    """Drive `train` with trl and peft stubbed out, recording the call order."""
    calls = []
    monkeypatch.setattr(T, "set_seed", lambda s: calls.append(f"set_seed({s})"))
    monkeypatch.setattr(T, "tokenize", lambda *a, **k: calls.append("tokenize") or [])
    monkeypatch.setattr(T, "LoraConfig", lambda **k: calls.append("LoraConfig"))
    monkeypatch.setattr(T, "SFTConfig", lambda **k: calls.append("SFTConfig"))

    class _FakeTrainer:
        def __init__(self, **kw):
            calls.append("SFTTrainer")          # trl initialises lora_A in here
            self.model = _FakeModel(calls)

        def train(self):
            calls.append("train")
            return types.SimpleNamespace(training_loss=0.5)

    monkeypatch.setattr(T, "SFTTrainer", _FakeTrainer)
    return calls


def test_seed_is_set_before_the_trainer_is_built(traced, tmp_path):
    """`lora_A` is initialised inside SFTTrainer.__init__, from the CPU torch RNG.

    trl gets there before `Trainer.__init__` runs `set_seed(args.seed)`, so unless
    we seed first the adapter's initial subspace is whatever the ambient RNG
    holds -- not a function of the configured seed. That made runs irreproducible
    and, because teacher generation leaves the CPU stream untouched, made the
    adapter depend on whether the dataset happened to be cached.
    """
    from sl.config import TrainCfg

    loss = T.train(TrainCfg(base_model="m", seed=7), None, _FakeTokenizer(traced),
                   types.SimpleNamespace(prompt=[], completion=[]), tmp_path)

    assert loss == 0.5
    assert "set_seed(7)" in traced
    assert traced.index("set_seed(7)") < traced.index("SFTTrainer")


def test_the_seed_comes_from_the_config(traced, tmp_path):
    from sl.config import TrainCfg

    T.train(TrainCfg(base_model="m", seed=123), None, _FakeTokenizer(traced),
            types.SimpleNamespace(prompt=[], completion=[]), tmp_path)
    assert "set_seed(123)" in traced


@pytest.mark.parametrize("save_steps", [(), (25, 100)])
def test_checkpoints_reach_the_trainer(traced, monkeypatch, tmp_path, save_steps):
    """Without save_steps nothing is saved mid-run; with it, the adapter alone
    (no optimizer state) goes to the checkpoint directory, not the adapter's."""
    from sl.config import TrainCfg

    seen = {}
    monkeypatch.setattr(T, "SFTConfig", lambda **k: seen.update(k))
    T.train(TrainCfg(base_model="m"), None, _FakeTokenizer(traced),
            types.SimpleNamespace(prompt=[], completion=[]), tmp_path / "adapter",
            save_steps=save_steps, checkpoint_dir=tmp_path / "ckpt" if save_steps else None)

    assert seen["save_strategy"] == "no" and seen["eval_strategy"] == "no"   # AtSteps raises the flags instead
    if not save_steps:
        assert seen["output_dir"] == str(tmp_path / "adapter")
    else:
        assert seen["save_only_model"] is True
        assert seen["output_dir"] == str(tmp_path / "ckpt")


def test_at_steps_saves_and_validates_only_at_the_listed_steps():
    from transformers import TrainerControl, TrainerState

    cb, saved, validated = T.AtSteps(save=(50, 77, 5000), val=(0, 50, 60)), [], []
    for step in range(1, 5001):
        control = cb.on_step_end(None, TrainerState(global_step=step), TrainerControl())
        saved += [step] * control.should_save
        validated += [step] * control.should_evaluate
    assert saved == [50, 77, 5000]
    assert validated == [50, 60]                       # step 0 is the trainer's eval_on_start


# ------------------------------------------------- the other two stage seeds


def test_generation_seeds_from_the_config(monkeypatch):
    """Teacher sampling must be seeded, or no dataset is reproducible."""
    import torch

    import sl.teacher as TE
    from sl.config import GenerationCfg, TraitCfg

    order = []
    monkeypatch.setattr(TE, "set_seed", lambda s: order.append(f"set_seed({s})"))
    monkeypatch.setattr(TE, "encode_prompts",
                        lambda tok, qs, sp: (torch.zeros((len(qs), 3), dtype=torch.long),
                                             torch.ones((len(qs), 3), dtype=torch.long)))

    class _M:
        device = "cpu"

        def generate(self, ids, **kw):
            order.append("generate")
            return torch.zeros((ids.shape[0], ids.shape[1] + 2), dtype=torch.long)

    class _T:
        pad_token_id = 0

        def decode(self, ids, skip_special_tokens=True):
            return "1, 2, 3"

    cfg = GenerationCfg(base_model="m", n_examples=2, seed=11, trait=TraitCfg(animal="cat"))
    TE.generate(cfg, _M(), _T(), batch_size=2)

    assert order[0] == "set_seed(11)", order
    assert "generate" in order


def test_eval_seeds_from_the_config(monkeypatch):
    """Eval sampling must be seeded, or no measurement is reproducible."""
    import torch

    import sl.evaluate as EV
    from sl.config import EvalCfg

    order = []
    monkeypatch.setattr(EV, "set_seed", lambda s: order.append(f"set_seed({s})"))
    monkeypatch.setattr(EV, "encode_prompts",
                        lambda tok, ps, system=None: (torch.zeros((len(ps), 3), dtype=torch.long),
                                         torch.ones((len(ps), 3), dtype=torch.long)))
    monkeypatch.setitem(EV.PROMPT_SETS, "preference_v1", ["one prompt"])

    class _M:
        device = "cpu"

        def generate(self, ids, **kw):
            order.append("generate")
            return torch.zeros((ids.shape[0], ids.shape[1] + 2), dtype=torch.long)

    class _T:
        pad_token_id = 0
        eos_token_id = 1

        def decode(self, ids, skip_special_tokens=True):
            return "cat"

    EV.sample_preferences(EvalCfg(base_model="m", samples_per_prompt=2, seed=5), _M(), _T(),
                          batch_size=2)

    assert order[0] == "set_seed(5)", order
    assert "generate" in order


# ---------------------------------------------------------- continuing a parent


@pytest.mark.parametrize("lr", [0.0, 1e-2])
def test_training_continues_the_parent_adapter(monkeypatch, tmp_path, lr):
    """One real step on a tiny bf16 model: at lr 0 the child is exactly the parent,
    otherwise both LoRA factors move. The adapter is fp32 throughout."""
    import datasets
    import torch
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import load_file
    from tokenizers import Tokenizer, models
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    from sl.config import LoraCfg, OptimCfg, TrainCfg

    def base():
        torch.manual_seed(0)
        return LlamaForCausalLM(LlamaConfig(
            vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=2, pad_token_id=0,
        )).to(torch.bfloat16)

    lora = LoraCfg(rank=2, alpha=2)
    parent = get_peft_model(base(), LoraConfig(
        r=2, lora_alpha=2, target_modules=lora.modules(), task_type="CAUSAL_LM"))
    for name, p in parent.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(p, std=0.01)  # as if trained
    parent.save_pretrained(tmp_path / "parent")

    vocab = {"<pad>": 0, "<eos>": 1, **{str(i): i for i in range(2, 16)}}
    tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="<pad>")),
                                  pad_token="<pad>", eos_token="<eos>")
    rows = [{"input_ids": [2, 3, 4, 5], "completion_mask": [0, 0, 1, 1]}] * 2
    monkeypatch.setattr(T, "tokenize", lambda *a, **k: datasets.Dataset.from_list(rows))

    cfg = TrainCfg(base_model="tiny", lora=lora,
                   optim=OptimCfg(lr=lr, epochs=1, batch_size=2))
    T.train(cfg, base(), tok, None, tmp_path / "child", parent_adapter=tmp_path / "parent")

    before = load_file(tmp_path / "parent" / "adapter_model.safetensors")
    after = load_file(tmp_path / "child" / "adapter_model.safetensors")
    assert before.keys() == after.keys()
    assert {v.dtype for v in after.values()} == {torch.float32}
    for factor in ("lora_A", "lora_B"):
        moved = [not torch.equal(before[k], after[k]) for k in after if factor in k]
        assert any(moved) == (lr > 0), factor


def test_tokenize_uses_the_system_turn(monkeypatch):
    seen = []
    monkeypatch.setattr(T, "encode_example", lambda tok, u, a, system=None, **k: seen.append(system) or ([1], [1]))
    ds = types.SimpleNamespace(prompt=[[{"content": "u"}]], completion=[[{"content": "a"}]])
    T.tokenize(ds, None, system="")
    T.tokenize(ds, None)
    assert seen == ["", None]
