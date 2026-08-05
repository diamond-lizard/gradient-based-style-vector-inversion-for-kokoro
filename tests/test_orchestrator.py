"""Unit tests for orchestrator.py's run_style_vector_inversion."""

import pathlib

import pytest
import torch
import torchaudio

from style_vector_inversion.hyperparameters import Hyperparameters
from style_vector_inversion.orchestrator import run_style_vector_inversion
from tests.fakes_orchestrator import FakeOrchestratorBackend, FakeVoicePackSource
from tests.fakes_sentence_loss import FakeFeatureExtractor, fake_phonemize


def _no_op_smoke_test(saved_path: str, sentence: str, language_code: str) -> None:
    """A smoke-test stand-in that always succeeds."""


def _failing_smoke_test(saved_path: str, sentence: str, language_code: str) -> None:
    """A smoke-test stand-in that must never be reached in these tests."""
    raise AssertionError("the smoke test should never run when the startup check fails")


@pytest.fixture
def run_paths(tmp_path: pathlib.Path) -> tuple[str, str, str]:
    """Write a real reference-audio file and a calibration file for one run.

    Returns (reference_path, calibration_path, output_path), the last of
    which is not yet created.
    """
    reference_path = tmp_path / "reference.wav"
    sample_rate = 16000
    t = torch.arange(sample_rate * 2) / sample_rate
    tone = (0.1 * torch.sin(2 * torch.pi * 220 * t)).unsqueeze(0)
    torchaudio.save(str(reference_path), tone, sample_rate)
    calibration_path = tmp_path / "calibration.txt"
    calibration_path.write_text("hello there\ngoodbye friend\n")
    return str(reference_path), str(calibration_path), str(tmp_path / "voice.pt")


def test_complete_successful_run_produces_output_path_and_final_loss(
    run_paths: tuple[str, str, str],
) -> None:
    """A full run with three fakes together should save a file and report a loss."""
    reference_path, calibration_path, output_path = run_paths
    hyperparameters = Hyperparameters(
        max_optimization_steps=2, eval_interval_steps=1, plateau_patience=10
    )

    result = run_style_vector_inversion(
        FakeOrchestratorBackend(),
        FakeFeatureExtractor(),
        FakeVoicePackSource(torch.ones(100, 1, 256)),
        hyperparameters,
        [reference_path],
        "some_bundled_name",
        calibration_path,
        output_path,
        "en-us",
        16000,
        _no_op_smoke_test,
        phonemize=fake_phonemize,
    )

    assert result.output_path == output_path
    assert isinstance(result.final_loss, float)
    assert pathlib.Path(output_path).exists()


def test_startup_check_failure_aborts_before_any_optimization_step(
    run_paths: tuple[str, str, str],
) -> None:
    """A failing startup check should abort before the loop runs any step.

    There is no parameter anywhere on run_style_vector_inversion to skip
    the startup check, so it always runs; this confirms it also always
    aborts the entire run, before the optimization loop, the file save,
    or the smoke test ever run, whenever it fails.
    """
    reference_path, calibration_path, output_path = run_paths

    with pytest.raises(RuntimeError, match="parity"):
        run_style_vector_inversion(
            FakeOrchestratorBackend(parity_offset=10.0),
            FakeFeatureExtractor(),
            FakeVoicePackSource(torch.ones(100, 1, 256)),
            Hyperparameters(),
            [reference_path],
            "some_bundled_name",
            calibration_path,
            output_path,
            "en-us",
            16000,
            _failing_smoke_test,
            phonemize=fake_phonemize,
        )

    assert not pathlib.Path(output_path).exists()
