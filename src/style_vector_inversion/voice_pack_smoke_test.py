"""The mandatory reload-and-resynthesize smoke test on a saved voice-pack
file, kept in its own file separate from voice_pack.py so neither file
needs its documentation shortened to satisfy this project's own
file-length limit.
"""

import torch
from kokoro import KModel, KPipeline
from torch import Tensor

from style_vector_inversion.sentence_loss import KOKORO_NATIVE_SAMPLE_RATE_HZ

_MIN_PLAUSIBLE_DURATION_SECONDS = 0.1
_MAX_PLAUSIBLE_DURATION_SECONDS = 60.0
_MIN_PLAUSIBLE_PEAK_AMPLITUDE = 1e-4


def smoke_test_voice_pack(
    output_path: str, model: KModel, repo_id: str, language_code: str, sentence: str
) -> None:
    """Reload a saved voice-pack file and run one real synthesis with it.

    Exercises the file's real-world consumption path exactly: the
    installed package's own path recognition (a path ending in the
    voice-pack file suffix is loaded directly, bypassing any bundled-name
    download), its own voice loading, and its own phoneme-length-based
    row selection -- none of which the manually-loaded,
    preselected-row path used elsewhere in this project exercises.
    Constructs its own KPipeline directly around the given,
    already-loaded, frozen, pinned-revision model instance, so this check
    never lets the installed package silently construct or download a
    second, possibly differently-versioned model of its own.

    Args:
        output_path: the just-saved voice-pack file's own path.
        model: the already-loaded, frozen, pinned-revision KModel
        instance the rest of this run uses.
        repo_id: the model repository id, passed through only to avoid
        the installed package's own default-repository warning message;
        irrelevant to which voice is actually loaded here, since
        output_path always ends in the voice-pack file suffix and so is
        always loaded directly as a local path, never as a bundled name
        requiring a repository lookup.
        language_code: the language code to run synthesis with.
        sentence: the plain text of one calibration sentence to
        synthesize.

    Raises:
        RuntimeError: if synthesis produces no audio, non-finite audio,
        or audio of implausible duration or amplitude.
    """
    pipeline = KPipeline(lang_code=language_code, repo_id=repo_id, model=model)
    chunks = [
        result.audio
        for result in pipeline(sentence, voice=output_path)
        if result.audio is not None
    ]
    if not chunks:
        raise RuntimeError("reload-and-resynthesize smoke test produced no audio")
    _check_plausible(torch.cat(chunks))


def _check_plausible(audio: Tensor) -> None:
    """Raise RuntimeError unless audio is finite and of plausible duration/amplitude."""
    if not audio.isfinite().all():
        raise RuntimeError("reload-and-resynthesize smoke test produced non-finite audio")
    duration = audio.numel() / KOKORO_NATIVE_SAMPLE_RATE_HZ
    if not _MIN_PLAUSIBLE_DURATION_SECONDS <= duration <= _MAX_PLAUSIBLE_DURATION_SECONDS:
        raise RuntimeError(
            f"reload-and-resynthesize smoke test produced implausible duration: {duration}s"
        )
    peak = audio.abs().max().item()
    if peak < _MIN_PLAUSIBLE_PEAK_AMPLITUDE:
        raise RuntimeError(
            f"reload-and-resynthesize smoke test produced implausible amplitude: {peak}"
        )
