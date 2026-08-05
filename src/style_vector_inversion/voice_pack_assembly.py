"""Final output-tensor assembly, kept in its own file separate from
voice_pack.py so neither file needs its documentation shortened to
satisfy this project's own file-length limit.
"""

import torch
from torch import Tensor


def assemble_voice_pack(base_voice: Tensor, delta: Tensor) -> Tensor:
    """Assemble the final output tensor: the adjustment vector added to every row.

    Relies on base_voice's own row count -- never a hardcoded constant --
    so the assembled result always matches whatever row count the
    installed package's own official voice packs use. Detaches the result
    from any autograd graph and moves it to the CPU device before
    confirming it is 32-bit floating point, satisfying this project's
    single, mandatory output-format contract.

    Args:
        base_voice: the (N, 1, 256) base voice-pack tensor.
        delta: the (1, 256) adjustment vector, added identically to every
        one of base_voice's N rows.

    Returns:
        The assembled (N, 1, 256) CPU tensor, detached and 32-bit
        floating point.

    Raises:
        TypeError: if the assembled tensor is not 32-bit floating point.
    """
    assembled = (base_voice + delta).detach().cpu()
    if assembled.dtype != torch.float32:
        raise TypeError(f"expected a float32 voice-pack tensor, got {assembled.dtype}")
    return assembled
