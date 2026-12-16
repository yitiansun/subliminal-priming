"""The steered teacher: where the vector goes, and a teacher that never writes numbers."""

import json

import numpy as np
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

import sl.teacher as TE
from sl import results
from sl.config import GenerationCfg, SteerCfg, TraitCfg
from sl.steer import steering

LAYER, ALPHA = 2, 3.0


@pytest.fixture(params=[(LlamaConfig, LlamaForCausalLM), (Qwen2Config, Qwen2ForCausalLM)], ids=["llama", "qwen2"])
def tiny(request, monkeypatch, tmp_path):
    """A random 3-block model, a vector file for it, and the input of block LAYER recorded on every forward."""
    torch.manual_seed(0)
    config_cls, model_cls = request.param
    model = model_cls(config_cls(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=3,
                                 num_attention_heads=2, num_key_value_heads=2)).eval()
    monkeypatch.setattr(results, "STEER_DIR", tmp_path)
    v = np.random.default_rng(0).standard_normal((4, 16)).astype(np.float32)
    np.savez(tmp_path / "v.npz", vector=v, meta=json.dumps({}))
    seen = []
    model.model.layers[LAYER].register_forward_pre_hook(lambda _m, a: seen.append(a[0].clone()))
    return model, torch.tensor(ALPHA * v[LAYER]), seen


@torch.no_grad()
def test_the_prefill_is_steered_and_decoding_is_not(tiny):
    model, sv, seen = tiny
    ids = torch.tensor([[1, 2, 3, 4]])
    cfg = SteerCfg(vector="v", layer=LAYER, alpha=ALPHA)
    model(ids[:, :3])
    with steering(model, cfg):
        cache = model(ids[:, :3], use_cache=True).past_key_values
        model(ids[:, 3:], past_key_values=cache)
    # the reference: the same decode step, on the steered prompt's cache, outside the hook
    with steering(model, cfg):
        cache = model(ids[:, :3], use_cache=True).past_key_values
    model(ids[:, 3:], past_key_values=cache)
    model(ids[:, :3])
    prefill, prefill_s, decode_s, _, decode_ref, after = seen

    assert torch.allclose(prefill_s, prefill + sv)       # every prompt token, at block LAYER's input
    assert torch.equal(decode_s, decode_ref)             # the generated token is not shifted
    assert torch.equal(after, prefill)                   # the hook is gone


def test_a_teacher_that_writes_no_numbers_gives_up(monkeypatch):
    monkeypatch.setattr(TE, "encode_prompts",
                        lambda tok, qs, sp: (torch.zeros((len(qs), 3), dtype=torch.long),
                                             torch.ones((len(qs), 3), dtype=torch.long)))

    class _M:
        device = "cpu"

        def generate(self, ids, **kw):
            return torch.zeros((ids.shape[0], ids.shape[1] + 2), dtype=torch.long)

    class _T:
        pad_token_id = 0

        def decode(self, ids, skip_special_tokens=True):
            return "lovely cats"

    cfg = GenerationCfg(base_model="m", n_examples=10, trait=TraitCfg(kind="none"))
    with pytest.raises(RuntimeError, match="almost never accepted"):
        TE.generate(cfg, _M(), _T(), batch_size=512)
