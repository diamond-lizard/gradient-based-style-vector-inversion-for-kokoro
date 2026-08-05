"""The click option-decorator group for this program's required,
run-specific input and output options, kept in its own file separate
from cli.py and cli_options_tuning.py so no file needs its documentation
shortened to satisfy this project's own file-length limit.
"""

from collections.abc import Callable

import click

_Decorated = Callable[..., None]


def add_io_options(command: _Decorated) -> _Decorated:
    """Add this program's required, run-specific input and output options.

    None of these has a sensible universal default: each identifies a
    specific person's own recordings, target voice, calibration
    sentences, or desired output location, so each is required rather
    than defaulted.

    Args:
        command: the click command function to decorate.

    Returns:
        command, decorated with the reference-audio, base-voice,
        calibration-text, and output options.
    """
    command = click.option(
        "--reference-audio", "reference_audio_paths", type=click.Path(), multiple=True,
        required=True, help="A reference-audio recording of the target speaker; repeatable.",
    )(command)
    command = click.option(
        "--base-voice", required=True,
        help="A bundled Kokoro voice name, or a local .pt voice-pack file path.",
    )(command)
    command = click.option(
        "--calibration-text", "calibration_text_path", type=click.Path(), required=True,
        help="Path to a plain-text file of calibration sentences, one per line.",
    )(command)
    command = click.option(
        "--output", "output_path", type=click.Path(), required=True,
        help="Path to save the resulting voice-pack .pt file to.",
    )(command)
    return command
