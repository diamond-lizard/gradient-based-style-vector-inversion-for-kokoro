"""Loading the real, frozen, pinned-revision pretrained Kokoro model."""

from huggingface_hub import hf_hub_download
from kokoro import KModel


def load_frozen_model(repo_id: str, revision: str, device: str) -> KModel:
    """Load the real pretrained Kokoro model, frozen and evaluation-ready.

    The installed package's own model constructor does not itself accept a
    pinned revision; this function downloads both files the constructor
    needs directly at the given revision first, then hands their local
    paths to that constructor, so the model always loads from the exact
    pinned revision rather than silently following an unpinned, movable
    default. Every parameter's requires_grad is then set to False, the
    model is separately put in evaluation mode, and finally moved to the
    given device.

    Args:
        repo_id: the model repository id, e.g. "hexgrad/Kokoro-82M".
        revision: a pinned, immutable revision identifier for that repository.
        device: the compute device to move the model to.

    Returns:
        The loaded, frozen, evaluation-mode model on the given device.
    """
    config_path = hf_hub_download(repo_id=repo_id, filename="config.json", revision=revision)
    weights_filename = KModel.MODEL_NAMES[repo_id]
    weights_path = hf_hub_download(repo_id=repo_id, filename=weights_filename, revision=revision)
    model = KModel(repo_id=repo_id, config=config_path, model=weights_path)
    for param in model.parameters():
        param.requires_grad = False
    model.eval()
    return model.to(device)
