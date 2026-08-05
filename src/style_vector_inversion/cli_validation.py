"""Explicit command-line-input validation beyond click's own type checking,
kept separate from cli.py so cli.py's own module-level imports can stay
minimal for a fast command-line startup.
"""

import pathlib
from typing import NoReturn

import click

_VOICE_PACK_SUFFIX = ".pt"


def _fail(message: str) -> NoReturn:
    """Print a clear, specific error to stderr and exit with the application-error code.

    Args:
        message: the specific problem to report.

    Raises:
        SystemExit: always, with the application-error status code (1).
    """
    click.echo(f"Error: {message}", err=True)
    raise SystemExit(1)


def validate_cli_inputs(
    output_path: str,
    reference_audio_paths: tuple[str, ...],
    calibration_text_path: str,
    base_voice: str,
) -> None:
    """Validate every path-shaped command-line input beyond click's own checks.

    The output path must end in the voice-pack file suffix and must not
    contain a comma; each supplied reference-audio path and the
    calibration-text path must exist; and, if base_voice itself ends in
    that same suffix (indicating a local path rather than a bundled
    name), its path must exist too. Reports a clear, specific error on
    the standard-error stream and exits with the application-error
    status code on any failure, rather than the command-line library's
    own usage-error status code, since these are this program's own
    semantic checks on otherwise well-formed arguments, not malformed
    command-line syntax.

    Args:
        output_path: the proposed output voice-pack file path.
        reference_audio_paths: every supplied reference-audio file path.
        calibration_text_path: the supplied calibration-text file path.
        base_voice: the supplied base-voice name or local path.

    Raises:
        SystemExit: with the application-error status code (1), if any
        check fails.
    """
    from style_vector_inversion.voice_pack_io import validate_output_path

    try:
        validate_output_path(output_path)
    except ValueError as error:
        _fail(str(error))
    for path in (*reference_audio_paths, calibration_text_path):
        if not pathlib.Path(path).exists():
            _fail(f"path {path!r} does not exist")
    if base_voice.endswith(_VOICE_PACK_SUFFIX) and not pathlib.Path(base_voice).exists():
        _fail(f"base voice path {base_voice!r} does not exist")
