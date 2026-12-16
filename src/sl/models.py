"""Model loading."""

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

# torch 2.9 dispatched scaled-dot-product attention to cuDNN on Hopper (H100),
# and that kernel returned NaN mid-generation for gemma-2b-it in bf16 (one row
# of a padded batch, 20-odd tokens in), while the flash, efficient and math
# kernels -- the ones an A100 or a 3090 uses -- did not. torch 2.10 ranks cuDNN
# last, behind math, so this is a no-op there; it guards older torch. Probed on
# an H100 with 2.10: generation and training run the efficient kernel (padded,
# masked), eval runs flash (no padding). `environment()` records the flags.
torch.backends.cuda.enable_cudnn_sdp(False)


def torch_dtype(dtype):
    """Accept a config's dtype name as well as a torch dtype."""
    if isinstance(dtype, str):
        resolved = getattr(torch, dtype, None)
        if not isinstance(resolved, torch.dtype):
            raise ValueError(f"not a torch dtype: {dtype!r}")
        return resolved
    return dtype


def load_base(model_id: str, dtype="bfloat16", device_map="cuda"):
    """The shared starting weights: teacher before its trait, student before training."""
    dtype = torch_dtype(dtype)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, device_map=device_map)
    return model.eval(), AutoTokenizer.from_pretrained(model_id)


def merge_adapter(model, adapter_path):
    """A trained LoRA adapter merged into `model` for inference. The merge writes
    into `model`'s weights, so keep a separate base if you still need it clean."""
    return PeftModel.from_pretrained(model, str(adapter_path)).merge_and_unload().eval()
