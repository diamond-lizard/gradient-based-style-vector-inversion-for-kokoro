"""Unit tests for voice_pack_io.py's validate_output_path and save_voice_pack."""

import pathlib

import pytest
import torch

from style_vector_inversion.voice_pack_io import save_voice_pack, validate_output_path


def test_accepts_a_valid_output_path() -> None:
    """A path ending in .pt with no comma should pass validation without error."""
    validate_output_path("/tmp/my_voice.pt")


def test_rejects_a_path_without_the_expected_suffix() -> None:
    """A path not ending in .pt should be rejected with a specific message."""
    with pytest.raises(ValueError, match=r"\.pt"):
        validate_output_path("/tmp/my_voice.bin")


def test_rejects_a_path_containing_a_comma() -> None:
    """A path containing a comma should be rejected with a specific message."""
    with pytest.raises(ValueError, match="comma"):
        validate_output_path("/tmp/my,voice.pt")


def test_saves_a_valid_tensor_to_a_reloadable_file(tmp_path: pathlib.Path) -> None:
    """A validated tensor should save to a plain, reloadable file with no wrapper."""
    path = tmp_path / "my_voice.pt"
    tensor = torch.full((4, 1, 256), 1.5)

    save_voice_pack(tensor, str(path))

    reloaded = torch.load(str(path), weights_only=True)
    assert torch.equal(reloaded, tensor)


def test_save_rejects_an_invalid_path_before_writing_anything(tmp_path: pathlib.Path) -> None:
    """An invalid output path should raise before any file is written."""
    path = tmp_path / "my_voice.bin"

    with pytest.raises(ValueError, match=r"\.pt"):
        save_voice_pack(torch.zeros(1, 1, 256), str(path))

    assert not path.exists()
