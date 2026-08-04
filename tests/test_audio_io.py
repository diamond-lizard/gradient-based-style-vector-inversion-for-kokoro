"""Unit tests for reference-audio loading, mono conversion, and loudness normalization."""

import pathlib

import torch
import torchaudio

from style_vector_inversion.audio_io import load_reference_audio, normalize_loudness, to_mono


def test_to_mono_averages_channels() -> None:
    """Downmixing a 2-channel waveform should average the channels exactly."""
    stereo = torch.tensor([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]])
    mono = to_mono(stereo)
    assert torch.allclose(mono, torch.tensor([2.0, 3.0, 4.0]))


def test_to_mono_leaves_already_mono_unchanged() -> None:
    """An already-1-D waveform should pass through unchanged."""
    waveform = torch.tensor([1.0, 2.0, 3.0])
    assert torch.equal(to_mono(waveform), waveform)


def test_normalize_loudness_reaches_target_level() -> None:
    """Normalizing should bring the waveform within a tiny tolerance of the target."""
    sample_rate = 16000
    t = torch.arange(sample_rate * 2) / sample_rate
    waveform = 0.1 * torch.sin(2 * torch.pi * 440 * t)
    target_lkfs = -23.0
    normalized = normalize_loudness(waveform, sample_rate, target_lkfs)
    measured = torchaudio.functional.loudness(normalized.unsqueeze(0), sample_rate)
    assert abs(measured.item() - target_lkfs) < 0.01


def test_load_reference_audio_from_temp_file(tmp_path: pathlib.Path) -> None:
    """A synthetic stereo file at a non-target rate should be downmixed,
    resampled, and loudness-normalized correctly."""
    orig_rate = 8000
    target_rate = 16000
    target_lkfs = -23.0
    t = torch.arange(orig_rate * 2) / orig_rate
    left = 0.2 * torch.sin(2 * torch.pi * 220 * t)
    right = 0.1 * torch.sin(2 * torch.pi * 220 * t)
    stereo = torch.stack([left, right])
    path = tmp_path / "reference.wav"
    torchaudio.save(str(path), stereo, orig_rate)

    result = load_reference_audio(str(path), target_rate, target_lkfs)

    assert result.ndim == 1
    expected_samples = 2 * target_rate
    assert abs(result.shape[0] - expected_samples) < target_rate * 0.05
    measured = torchaudio.functional.loudness(result.unsqueeze(0), target_rate)
    assert abs(measured.item() - target_lkfs) < 0.5
