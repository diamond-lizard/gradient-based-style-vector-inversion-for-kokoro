"""The OrchestratorResult returned by a complete optimization run, kept in
its own file separate from orchestrator.py so neither file needs its
documentation shortened to satisfy this project's own file-length limit.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class OrchestratorResult:
    """The outcome of one complete, real optimization run.

    Attributes:
        output_path: the path the final voice-pack file was saved to.
        final_loss: the optimization loop's own final aggregate loss.
    """

    output_path: str
    final_loss: float
