"""Unit tests for voice_pack.py's load_base_voice and HuggingFaceVoicePackSource."""

import pathlib

import pytest
import torch

from style_vector_inversion import voice_pack
from style_vector_inversion.voice_pack import HuggingFaceVoicePackSource, load_base_voice


def test_loads_directly_from_a_local_path_ending_in_the_voice_pack_suffix(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A base_voice ending in .pt should load directly, without any download."""
    path = tmp_path / "my_voice.pt"
    torch.save(torch.ones(3, 1, 256), str(path))

    def fail_if_called(**kwargs: str) -> str:
        raise AssertionError("hf_hub_download should not be called for a local path")

    monkeypatch.setattr(voice_pack, "hf_hub_download", fail_if_called)

    result = load_base_voice(str(path), "some/repo", "abc123", "cpu")

    assert torch.equal(result, torch.ones(3, 1, 256))


def test_fetches_a_bundled_name_from_the_pinned_revision(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A base_voice not ending in .pt should be fetched by name at the pinned revision."""
    downloaded_path = tmp_path / "downloaded_voice.pt"
    torch.save(torch.full((5, 1, 256), 2.0), str(downloaded_path))
    download_calls: list[dict[str, str]] = []

    def fake_download(**kwargs: str) -> str:
        download_calls.append(kwargs)
        return str(downloaded_path)

    monkeypatch.setattr(voice_pack, "hf_hub_download", fake_download)

    result = load_base_voice("af_heart", "hexgrad/Kokoro-82M", "abc123", "cpu")

    assert download_calls == [
        {"repo_id": "hexgrad/Kokoro-82M", "filename": "voices/af_heart.pt", "revision": "abc123"}
    ]
    assert torch.equal(result, torch.full((5, 1, 256), 2.0))


def test_voice_pack_source_delegates_to_load_base_voice(tmp_path: pathlib.Path) -> None:
    """The VoicePackSource class should delegate to load_base_voice with its own config."""
    path = tmp_path / "my_voice.pt"
    torch.save(torch.full((2, 1, 256), 3.0), str(path))
    source = HuggingFaceVoicePackSource("some/repo", "abc123", "cpu")

    result = source.load(str(path))

    assert torch.equal(result, torch.full((2, 1, 256), 3.0))


def test_voice_pack_source_rejects_empty_configuration() -> None:
    """The constructor should reject an empty repo_id, revision, or device."""
    with pytest.raises(ValueError, match="repo_id"):
        HuggingFaceVoicePackSource("", "abc123", "cpu")
    with pytest.raises(ValueError, match="revision"):
        HuggingFaceVoicePackSource("some/repo", "", "cpu")
    with pytest.raises(ValueError, match="device"):
        HuggingFaceVoicePackSource("some/repo", "abc123", "")
