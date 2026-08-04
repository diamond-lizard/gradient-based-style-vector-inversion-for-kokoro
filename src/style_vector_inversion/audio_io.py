"""Reference-audio loading: decoding, mono conversion, and loudness normalization."""

from typing import cast

import torchaudio
from torch import Tensor


def to_mono(waveform: Tensor) -> Tensor:
    """Downmix a waveform to mono by averaging its channels.

    Applied identically to reference and synthesized audio, so the loss
    never partly measures a channel-count mismatch.

    Args:
        waveform: an audio waveform tensor, either shape (channels, time)
        or already 1-D, shape (time,).

    Returns:
        A 1-D (time,) mono waveform tensor.
    """
    if waveform.ndim == 1:
        return waveform
    return waveform.mean(dim=0)


def normalize_loudness(waveform: Tensor, sample_rate: int, target_lkfs: float) -> Tensor:
    """Normalize a 1-D mono waveform to a fixed target loudness level.

    Applied identically to reference and synthesized audio, so the loss
    does not partly measure a level or gain mismatch instead of a genuine
    voice-identity difference. Built entirely from ordinary differentiable
    tensor operations, so gradient flows through this function's output
    back into its input waveform.

    Args:
        waveform: a 1-D mono waveform tensor.
        sample_rate: the waveform's sample rate, in Hz.
        target_lkfs: the target loudness level, in LKFS.

    Returns:
        The loudness-normalized waveform tensor.
    """
    current_lkfs = torchaudio.functional.loudness(waveform.unsqueeze(0), sample_rate)
    ratio = 10 ** ((target_lkfs - current_lkfs) / 20)
    return cast(Tensor, waveform * ratio)


def load_reference_audio(path: str, target_sample_rate: int, target_lkfs: float) -> Tensor:
    """Load, downmix, resample, and loudness-normalize a reference-audio file.

    Args:
        path: a path to a reference-audio file in any common format.
        target_sample_rate: the sample rate to resample to, matching the
        speech-feature model's own expected rate.
        target_lkfs: the target loudness level, in LKFS.

    Returns:
        A 1-D, mono, resampled, loudness-normalized waveform tensor.
    """
    waveform, sample_rate = torchaudio.load(path)
    waveform = to_mono(waveform)
    waveform = torchaudio.functional.resample(waveform, sample_rate, target_sample_rate)
    return normalize_loudness(waveform, target_sample_rate, target_lkfs)
