"""Loading the real, frozen, pinned-revision speech feature model."""

from transformers import AutoProcessor, SequenceFeatureExtractor, WavLMModel


def load_frozen_speech_model(
    checkpoint: str, revision: str, device: str
) -> tuple[WavLMModel, SequenceFeatureExtractor]:
    """Load the real speech-feature model and its paired preprocessing instance.

    Every parameter's requires_grad is set to False, the model is
    separately put in evaluation mode, and finally moved to the given
    device.

    Args:
        checkpoint: the speech-model checkpoint identifier, e.g.
        "microsoft/wavlm-base-plus".
        revision: a pinned, immutable revision identifier for that checkpoint.
        device: the compute device to move the model to.

    Returns:
        A tuple of the loaded, frozen, evaluation-mode model on the given
        device, and its paired input-preprocessing instance.
    """
    model = WavLMModel.from_pretrained(checkpoint, revision=revision)
    # transformers' own AutoProcessor.from_pretrained carries no type
    # annotations at all.
    processor = AutoProcessor.from_pretrained(  # type: ignore[no-untyped-call]
        checkpoint, revision=revision
    )
    for param in model.parameters():
        param.requires_grad = False
    # PreTrainedModel.eval overrides nn.Module's own typed eval with an
    # untyped one; PreTrainedModel.to borrows nn.Module.to's own
    # overloaded signature via @wraps, which mypy resolves against the
    # wrong overload for a plain device string.
    model.eval()  # type: ignore[no-untyped-call]
    return model.to(device), processor  # type: ignore[arg-type]
