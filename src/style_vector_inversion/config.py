"""Typed default constants for style-vector-inversion.

Every constant below is a starting-point default only. No module downstream
of the composition root may import these names directly; each one exists
solely to seed the Hyperparameters dataclass's own field defaults (defined
in hyperparameters.py) and each corresponding command-line option's own
default value, so that every tunable value actually used during a run flows
through one resolved Hyperparameters instance built from that run's own
parsed options, never through a direct import of this module.
"""

# Optimization loop.
LEARNING_RATE: float = 0.01
MAX_OPTIMIZATION_STEPS: int = 1000
EVAL_INTERVAL_STEPS: int = 50  # Steps between full-calibration-set evaluations.
PLATEAU_PATIENCE: int = 5  # Evaluations with no sufficient gain before stopping.
PLATEAU_MIN_RELATIVE_IMPROVEMENT: float = 0.01  # Minimum fractional loss drop.

# Automatic learning-rate decay (ReduceLROnPlateau), applied to every run with
# no option to disable it. Every value below is reused unchanged from
# empirically validated diagnostic runs rather than newly guessed.
LR_DECAY_FACTOR: float = 0.5  # Multiplier applied to the learning rate on decay.
# Evaluations with no sufficient improvement before decay fires. Deliberately
# smaller than PLATEAU_PATIENCE above so a reduced rate gets a chance to help
# before the run gives up entirely.
LR_DECAY_PATIENCE: int = 3
LR_DECAY_THRESHOLD: float = 0.01  # Minimum relative improvement to count as progress.
LR_DECAY_COOLDOWN: int = 0  # Evaluations to wait after a decay before resuming checks.
LR_DECAY_MIN_LR: float = 1e-5  # Floor below which the learning rate is never reduced.

# Numerical safeguards.
GRADIENT_CLIP_NORM: float = 1.0
# Cap on the adjustment vector's own norm, as a ratio of the base voice's own
# typical (median) per-row vector norm.
DELTA_NORM_CAP_RATIO: float = 0.5

# Speech-feature model used by the perceptual loss.
SPEECH_MODEL_CHECKPOINT: str = "microsoft/wavlm-base-plus"
SPEECH_MODEL_REVISION: str = "4c66d4806a428f2e922ccfa1a962776e232d487b"
SPEECH_MODEL_LAYER: int = 4  # Hidden-state layer carrying peak speaker signal.

# Reference-audio segmentation.
MAX_CHUNK_DURATION_SECONDS: float = 30.0
MIN_TRAILING_CHUNK_DURATION_SECONDS: float = 5.0  # Merge a shorter remainder.

# Audio normalization, applied identically to reference and synthesized audio.
LOUDNESS_TARGET_LKFS: float = -23.0

# Kokoro run-time defaults.
DEFAULT_LANGUAGE_CODE: str = "en-us"  # Resolved by Kokoro's own alias table.
DEFAULT_DEVICE_MODE: str = "auto"  # Auto-select CUDA if available, else CPU.

# Forward-pass parity validation: a dedicated seed and tolerances, distinct
# from the run's own unfixed synthesis randomness.
PARITY_CHECK_SEED: int = 0
PARITY_CHECK_ATOL: float = 1e-4
PARITY_CHECK_RTOL: float = 1e-3

# Pinned pretrained-model repository: an immutable commit identifier, not a
# movable reference such as a branch name.
MODEL_REPO_ID: str = "hexgrad/Kokoro-82M"
MODEL_REVISION: str = "f3ff3571791e39611d31c381e3a41a3af07b4987"
