"""Unit tests for cli.py's argument parsing and validation."""

import pathlib

from click.testing import CliRunner

from style_vector_inversion.cli import cli


def test_help_flag_succeeds_and_prints_usage() -> None:
    """--help should succeed and print usage information."""
    result = CliRunner().invoke(cli, ["--help"])

    assert result.exit_code == 0
    assert "Usage" in result.output


def test_missing_required_option_produces_usage_error_status_code() -> None:
    """Omitting a required option should produce the library's own usage-error code."""
    result = CliRunner().invoke(cli, [])

    assert result.exit_code == 2


def _valid_args(tmp_path: pathlib.Path, output_path: str) -> list[str]:
    """Build a minimal, otherwise-valid argument list for the given output path."""
    reference_path = tmp_path / "reference.wav"
    reference_path.write_bytes(b"")
    calibration_path = tmp_path / "calibration.txt"
    calibration_path.write_text("hello there\n")
    return [
        "--reference-audio", str(reference_path),
        "--base-voice", "af_heart",
        "--calibration-text", str(calibration_path),
        "--output", output_path,
    ]


def test_output_path_without_expected_suffix_produces_application_error(
    tmp_path: pathlib.Path,
) -> None:
    """An output path not ending in .pt should exit 1 with a specific stderr message."""
    args = _valid_args(tmp_path, str(tmp_path / "voice.bin"))

    result = CliRunner().invoke(cli, args)

    assert result.exit_code == 1
    assert ".pt" in result.stderr


def test_output_path_with_comma_produces_application_error(tmp_path: pathlib.Path) -> None:
    """An output path containing a comma should exit 1 with a specific stderr message."""
    args = _valid_args(tmp_path, str(tmp_path / "voice,1.pt"))

    result = CliRunner().invoke(cli, args)

    assert result.exit_code == 1
    assert "comma" in result.stderr
