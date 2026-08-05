"""The RunDependencies dataclass bundling the run-specific dependencies
the orchestrator needs beyond a Hyperparameters instance, kept in its own
file separate from cli_dependencies.py so neither file needs its
documentation shortened to satisfy this project's own file-length limit.
"""

from collections.abc import Callable
from dataclasses import dataclass

from style_vector_inversion.interfaces import KokoroBackend, SpeechFeatureExtractor, VoicePackSource


@dataclass(frozen=True)
class RunDependencies:
    """The run-specific dependencies the orchestrator needs beyond Hyperparameters.

    Attributes:
        backend: the KokoroBackend to synthesize with.
        feature_extractor: the SpeechFeatureExtractor for pooled statistics.
        voice_pack_source: the VoicePackSource to load the base voice with.
        target_sample_rate: the speech-feature model's own expected rate.
        run_smoke_test: reloads the saved output file and runs one real
        synthesis with it, raising if the result is untrustworthy.
    """

    backend: KokoroBackend
    feature_extractor: SpeechFeatureExtractor
    voice_pack_source: VoicePackSource
    target_sample_rate: int
    run_smoke_test: Callable[[str, str, str], None]
