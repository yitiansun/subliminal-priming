"""The environment is what we think it is."""

import pytest
import torch


def test_training_stack_imports():
    import datasets  # noqa: F401
    import peft  # noqa: F401
    import transformers  # noqa: F401
    from trl import SFTConfig, SFTTrainer  # noqa: F401


def test_torch_reports_a_usable_device():
    """Informational on CPU-only machines."""
    print(f"\ntorch {torch.__version__}  cuda={torch.version.cuda}  available={torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA on this machine (fine for the offline eval work)")
    print(f"device: {torch.cuda.get_device_name(0)}  capability={torch.cuda.get_device_capability(0)}")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_bfloat16_matmul_on_gpu():
    """Catches an arch/CUDA-build mismatch: installs fine, dies on first GPU op."""
    a = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
    out = a @ a
    assert out.isfinite().all()
