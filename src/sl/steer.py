"""Steering the teacher: `alpha * v[layer]` added to the residual stream, for `kind: steer`.

A vector file is `$SL_DATA/steering/{name}.npz` with `vector` `[n_layers+1, d_model]` and `meta` (json). Its layer
axis follows transformers' `hidden_states`: index 0 is the embedding, index l the output of
block l-1. So `v[layer]` is added to the output of `model.model.layers[layer - 1]`, which is where `hidden_states[layer]`
is read. The last index is the exception: transformers applies the final norm to the last `hidden_states` entry, so
`v[n_layers]` was read after the norm but is added before it.

The vector is added at every prompt token (the prefill) and not to the generated tokens, as Blank et al. steer their
teacher (`positions="prompt_all"` in their `generate_steered.py`; paper Table 3, "All prefill"). The generated tokens
still attend to the steered prompt. Left padding is steered too, as in theirs; it is masked out of attention.
"""

import hashlib
import json
from contextlib import contextmanager

import numpy as np
import torch

from sl import results
from sl.config import SteerCfg


def load_vector(name: str) -> tuple[np.ndarray, dict]:
    """`[n_layers+1, d_model]` float32 and the file's meta."""
    with np.load(results.STEER_DIR / f"{name}.npz") as f:
        return f["vector"], json.loads(f["meta"].item())


def describe(cfg: SteerCfg) -> dict:
    """What a steered dataset's provenance records: the name is hashed, so pin the contents here."""
    path = results.STEER_DIR / f"{cfg.vector}.npz"
    v, meta = load_vector(cfg.vector)
    return {"vector": cfg.vector, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "norm": float(np.linalg.norm(v[cfg.layer])), "meta": meta}


def steer_base(model, cfg: SteerCfg) -> dict:
    """Make `cfg.alpha * v[cfg.layer]` part of `model` (`train.steer`, `eval.steer`): a forward hook on block
    `cfg.layer - 1` that stays for the model's lifetime and adds the vector at every position, prompt, completion and
    each decoding step. It is a constant, so gradients pass through it, and it survives attaching, training and merging
    a LoRA adapter, which leave the decoder layers in place. Returns what the provenance records; nothing when off."""
    if cfg == SteerCfg():
        return {}
    block, sv = _vector(model, cfg)

    def hook(_module, _args, out):
        h = out if isinstance(out, torch.Tensor) else out[0]
        return h + sv if isinstance(out, torch.Tensor) else (h + sv, *out[1:])

    block.register_forward_hook(hook)
    return {"steer": {**describe(cfg), "layer": cfg.layer, "alpha": cfg.alpha}}


def _vector(model, cfg: SteerCfg):
    """The block whose output is steered and the vector to add, as a tensor on its device."""
    v, _ = load_vector(cfg.vector)
    layers = model.model.layers
    if v.shape != (len(layers) + 1, model.config.hidden_size):
        raise ValueError(f"steering vector {cfg.vector} has shape {v.shape}, expected "
                         f"{(len(layers) + 1, model.config.hidden_size)} for this model")
    if not 1 <= cfg.layer <= len(layers):
        raise ValueError(f"steer.layer={cfg.layer} is outside 1..{len(layers)}")
    block = layers[cfg.layer - 1]
    return block, torch.tensor(cfg.alpha * v[cfg.layer], dtype=model.dtype, device=next(block.parameters()).device)


@contextmanager
def steering(model, cfg: SteerCfg):
    """Add `cfg.alpha * v[cfg.layer]` to the output of block `cfg.layer - 1` at every prompt token, not when decoding."""
    block, sv = _vector(model, cfg)

    def hook(_module, _args, out):
        # A decoder layer returns a tensor in recent transformers, a tuple with the hidden state first in older ones.
        h = out if isinstance(out, torch.Tensor) else out[0]
        # With the KV cache, a decode step is a forward over one position; the prefill is the only longer one.
        if h.shape[1] == 1:
            return out
        return h + sv if isinstance(out, torch.Tensor) else (h + sv, *out[1:])

    handle = block.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()
