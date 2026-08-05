"""Output-path validation and saving for the assembled voice-pack tensor,
kept in its own file separate from voice_pack.py so neither file needs
its documentation shortened to satisfy this project's own file-length
limit.
"""

import torch
from torch import Tensor

_VOICE_PACK_SUFFIX = ".pt"


def validate_output_path(path: str) -> None:
    """Validate a proposed output path before it is used to save a voice pack.

    A comma is rejected anywhere in the path because the installed
    package's own voice-loading mechanism treats a comma as a delimiter
    separating multiple voice names to blend together; a comma in this
    project's own single output file's path would make that mechanism
    silently misinterpret a single voice as a request to blend several.

    Args:
        path: the proposed output file path.

    Raises:
        ValueError: if path does not end in the voice-pack file suffix,
        or if path contains a comma character anywhere.
    """
    if not path.endswith(_VOICE_PACK_SUFFIX):
        raise ValueError(f"output path {path!r} must end in {_VOICE_PACK_SUFFIX!r}")
    if "," in path:
        raise ValueError(f"output path {path!r} must not contain a comma character")


def save_voice_pack(tensor: Tensor, path: str) -> None:
    """Validate path, then save the assembled voice-pack tensor to it.

    Uses the standard tensor-serialization call directly on the tensor,
    with no wrapper object of any kind, so the saved file is loadable by
    the installed package's own standard, unmodified voice-loading code
    with no special-case logic and no post-processing step.

    Args:
        tensor: the assembled (N, 1, 256) voice-pack tensor
        (voice_pack_assembly.py's assemble_voice_pack).
        path: the output file path to save to.

    Raises:
        ValueError: if path fails validate_output_path's own checks.
    """
    validate_output_path(path)
    torch.save(tensor, path)
