"""Assembling, saving, and smoke-testing the final voice-pack file, kept
in its own file separate from orchestrator.py so neither file needs its
documentation shortened to satisfy this project's own file-length limit.
"""

from collections.abc import Callable

from torch import Tensor

from style_vector_inversion.voice_pack_assembly import assemble_voice_pack
from style_vector_inversion.voice_pack_io import save_voice_pack


def finalize_voice_pack(
    base_voice: Tensor,
    delta: Tensor,
    output_path: str,
    sentence: str,
    language_code: str,
    run_smoke_test: Callable[[str, str, str], None],
) -> None:
    """Assemble, save, and smoke-test the final voice-pack file.

    Assembles the final output tensor (voice_pack_assembly.py's
    assemble_voice_pack) and saves it (voice_pack_io.py's
    save_voice_pack), then runs the mandatory reload-and-resynthesize
    smoke test, aborting the entire run with a clear error if it fails
    rather than leaving a silently untrustworthy file in place.

    Args:
        base_voice: the (N, 1, 256) loaded base-voice tensor.
        delta: the optimized adjustment vector.
        output_path: the output file path to validate and save to.
        sentence: the plain text of one calibration sentence to
        resynthesize with during the smoke test.
        language_code: the language code to run the smoke test with.
        run_smoke_test: reloads output_path and runs one real synthesis
        with it, raising if the result is missing, non-finite, or of
        implausible duration or amplitude.

    Raises:
        RuntimeError: if the reload-and-resynthesize smoke test fails.
    """
    assembled = assemble_voice_pack(base_voice, delta)
    save_voice_pack(assembled, output_path)
    try:
        run_smoke_test(output_path, sentence, language_code)
    except RuntimeError as error:
        raise RuntimeError(f"reload-and-resynthesize smoke test failed: {error}") from error
