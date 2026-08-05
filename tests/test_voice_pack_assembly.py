"""Unit tests for voice_pack_assembly.py's assemble_voice_pack."""

import pytest
import torch

from style_vector_inversion.voice_pack_assembly import assemble_voice_pack


def test_adds_delta_to_every_row_and_confirms_shape_dtype_device_and_no_grad() -> None:
    """The assembled tensor should be base_voice + delta, detached, on CPU, float32."""
    base_voice = torch.zeros(5, 1, 256)
    delta = torch.full((1, 256), 0.5, requires_grad=True)

    assembled = assemble_voice_pack(base_voice, delta)

    assert assembled.shape == (5, 1, 256)
    assert assembled.dtype == torch.float32
    assert assembled.device.type == "cpu"
    assert not assembled.requires_grad
    assert assembled.grad_fn is None
    assert torch.allclose(assembled, torch.full((5, 1, 256), 0.5))


def test_rejects_a_non_float32_result() -> None:
    """A base voice of the wrong dtype should be rejected rather than silently kept."""
    base_voice = torch.zeros(3, 1, 256, dtype=torch.float64)
    delta = torch.zeros(1, 256, dtype=torch.float64)

    with pytest.raises(TypeError, match="float32"):
        assemble_voice_pack(base_voice, delta)
