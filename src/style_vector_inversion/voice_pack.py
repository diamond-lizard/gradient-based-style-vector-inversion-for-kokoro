"""Base-voice loading, given either a bundled name or a local file path.

The single point of entry for turning a bundled voice name or a local
path into a loaded, device-placed base-voice tensor.
"""

import torch
from huggingface_hub import hf_hub_download
from torch import Tensor

_VOICE_PACK_SUFFIX = ".pt"


def load_base_voice(base_voice: str, repo_id: str, revision: str, device: str) -> Tensor:
    """Load a base voice tensor by bundled name or local file path.

    A base_voice ending in the voice-pack file suffix is treated as a
    local path and loaded directly; anything else is treated as a
    bundled name and fetched from repo_id at the given, pinned revision
    -- which must be the exact same revision the frozen model itself was
    loaded with, so the base voice always matches the model it will be
    optimized against. Either way, the file is loaded with the same safe,
    restricted loading mode this project's own output file must itself
    support.

    Args:
        base_voice: a bundled voice name, or a local path ending in the
        voice-pack file suffix.
        repo_id: the model repository id to fetch a bundled name from,
        e.g. "hexgrad/Kokoro-82M".
        revision: the pinned revision to fetch a bundled name from.
        device: the compute device to move the loaded tensor to.

    Returns:
        The loaded (N, 1, 256) base-voice tensor, on the given device.
    """
    if base_voice.endswith(_VOICE_PACK_SUFFIX):
        path = base_voice
    else:
        path = hf_hub_download(
            repo_id=repo_id, filename=f"voices/{base_voice}.pt", revision=revision
        )
    pack: Tensor = torch.load(path, weights_only=True)
    return pack.to(device)


class HuggingFaceVoicePackSource:
    """Constructor-injected VoicePackSource loading from a pinned revision.

    Implements the VoicePackSource interface. Performs no loading or
    downloading itself at construction time; its single member delegates
    to load_base_voice above using the repository id, revision, and
    device stored at construction time.
    """

    def __init__(self, repo_id: str, revision: str, device: str) -> None:
        """Store the repository id, pinned revision, and device to load with.

        Args:
            repo_id: the model repository id to fetch a bundled name from.
            revision: the pinned revision to fetch a bundled name from --
            must be the exact same revision the frozen model itself uses.
            device: the compute device to move a loaded tensor to.

        Raises:
            ValueError: if repo_id, revision, or device is empty.
        """
        if not repo_id:
            raise ValueError("repo_id must be provided")
        if not revision:
            raise ValueError("revision must be provided")
        if not device:
            raise ValueError("device must be provided")
        self._repo_id = repo_id
        self._revision = revision
        self._device = device

    def load(self, base_voice: str) -> Tensor:
        """Load a base voice tensor by bundled name or local file path.

        Args:
            base_voice: a bundled voice name, or a local path ending in
            the voice-pack file suffix.

        Returns:
            The loaded (N, 1, 256) base-voice tensor, on this source's
            own configured device.
        """
        return load_base_voice(base_voice, self._repo_id, self._revision, self._device)
