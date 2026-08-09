"""Unit tests calling cli_run.py's run_style_vector_inversion_cli directly,
confirming the full composition-root wiring succeeds without the
command-line library's own test runner and without any real model.
"""

import pathlib

import pytest
import torch
import torchaudio

from style_vector_inversion.cli_run import run_style_vector_inversion_cli
from style_vector_inversion.hyperparameters import Hyperparameters
from style_vector_inversion.run_dependencies import RunDependencies
from tests.fakes_orchestrator import FakeOrchestratorBackend, FakeVoicePackSource
from tests.fakes_sentence_loss import FakeFeatureExtractor, fake_phonemize


def _no_op_smoke_test(output_path: str, sentence: str, language_code: str) -> None:
    """A smoke-test stand-in that always succeeds."""


def _fake_build_dependencies(hyperparameters: Hyperparameters) -> RunDependencies:
    """A dependency-construction stand-in returning fakes, never a real model."""
    return RunDependencies(
        backend=FakeOrchestratorBackend(),
        feature_extractor=FakeFeatureExtractor(),
        voice_pack_source=FakeVoicePackSource(torch.ones(100, 1, 256)),
        target_sample_rate=16000,
        run_smoke_test=_no_op_smoke_test,
    )


@pytest.fixture
def run_paths(tmp_path: pathlib.Path) -> tuple[str, str, str]:
    """Write a real reference-audio file and a calibration file for one run."""
    reference_path = tmp_path / "reference.wav"
    sample_rate = 16000
    t = torch.arange(sample_rate * 2) / sample_rate
    tone = (0.1 * torch.sin(2 * torch.pi * 220 * t)).unsqueeze(0)
    torchaudio.save(str(reference_path), tone, sample_rate)
    calibration_path = tmp_path / "calibration.txt"
    calibration_path.write_text("hello there\n")
    return str(reference_path), str(calibration_path), str(tmp_path / "voice.pt")


def test_run_style_vector_inversion_cli_wires_everything_together(
    run_paths: tuple[str, str, str],
) -> None:
    """Supplying a fake dependency-construction function should succeed end to end."""
    reference_path, calibration_path, output_path = run_paths

    result = run_style_vector_inversion_cli(
        [reference_path], "some_bundled_name", calibration_path, output_path,
        "en-us", "abc123", "cpu", 0.01, 2, 1, 1.0, 0.5, 0.5, 3, 0.01, 0, 1e-5,
        "some/checkpoint", 4, True,
        build_dependencies=_fake_build_dependencies,
        phonemize=fake_phonemize,
    )

    assert result.output_path == output_path
    assert isinstance(result.final_loss, float)
    assert pathlib.Path(output_path).exists()
