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
    processor = AutoProcessor.from_pretrained(checkpoint, revision=revision)
    for param in model.parameters():
        param.requires_grad = False
    model.eval()
    return model.to(device), processor
