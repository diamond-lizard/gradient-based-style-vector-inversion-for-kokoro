"""The content-independent perceptual loss: time-axis pooling of hidden states."""

from torch import Tensor


def pool_hidden_states(hidden_states: Tensor) -> tuple[Tensor, Tensor]:
    """Pool a hidden-state sequence over its time axis into mean and std vectors.

    Used identically for synthesized and reference audio, applied to
    whichever layer's hidden-state sequence the speech feature extractor
    (Phase 0500) produced. A standard deviation computed over very few
    time frames is not a meaningful statistic; callers are responsible for
    keeping any single segment long enough to yield a reasonable number of
    frames, which is exactly why Phase 0600's segmentation enforces a
    minimum trailing-chunk duration.

    Args:
        hidden_states: a (1, time, hidden_dim) hidden-state sequence
        tensor, as returned by a SpeechFeatureExtractor, or by
        concatenating several such sequences along the time axis.

    Returns:
        A (mean, std) tuple, each a 1-D (hidden_dim,) vector holding,
        respectively, the mean and the standard deviation of the sequence
        across its time axis.
    """
    mean = hidden_states.mean(dim=1).squeeze(0)
    std = hidden_states.std(dim=1).squeeze(0)
    return mean, std


def perceptual_loss(
    synthesized: tuple[Tensor, Tensor], reference: tuple[Tensor, Tensor]
) -> Tensor:
    """Compute the content-independent perceptual loss between pooled statistics.

    The loss is the sum of the squared L2 distance between the two pooled
    mean vectors and between their two corresponding pooled
    standard-deviation vectors. This measures how different the
    synthesized and reference audio's voice identity sounds, independent
    of what words either one contains, since no transcript alignment is
    ever used. Expressed as a plain, differentiable tensor computation:
    neither input is detached and neither is ever converted to a
    non-tensor array format, so gradient flows from the returned scalar
    back into whichever pooled statistic still requires gradient (the
    synthesized-audio side, during optimization).

    Args:
        synthesized: the (mean, std) pooled statistics computed from
        synthesized audio.
        reference: the (mean, std) pooled statistics computed from
        reference audio.

    Returns:
        A scalar tensor: the sum of the two squared L2 distances.
    """
    synthesized_mean, synthesized_std = synthesized
    reference_mean, reference_std = reference
    mean_distance = (synthesized_mean - reference_mean).pow(2).sum()
    std_distance = (synthesized_std - reference_std).pow(2).sum()
    return mean_distance + std_distance
