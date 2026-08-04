"""Minimal fake sub-modules for differentiable_forward.py's own unit tests."""

from typing import cast

import torch
from torch import Tensor, nn

HIDDEN_DIM = 4
STYLE_HALF = 128


class FakeBert(nn.Module):
    """Tiny stand-in for the phoneme-level encoder."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(20, HIDDEN_DIM)

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        """Ignore the mask and return a tiny embedded sequence."""
        return cast(Tensor, self.embed(input_ids))


class FakeTextEncoder(nn.Module):
    """Tiny stand-in for the model-level text encoder."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(20, HIDDEN_DIM)

    def forward(self, input_ids: Tensor, input_lengths: Tensor, text_mask: Tensor) -> Tensor:
        """Ignore lengths and mask, returning a channel-first embedding."""
        return cast(Tensor, self.embed(input_ids).transpose(1, 2))


class FakePredictor(nn.Module):
    """Tiny stand-in for the prosody predictor's own sub-modules."""

    def __init__(self) -> None:
        super().__init__()
        self.combine = nn.Linear(HIDDEN_DIM + STYLE_HALF, HIDDEN_DIM)
        self.lstm = nn.LSTM(HIDDEN_DIM, HIDDEN_DIM, batch_first=True)
        self.duration_proj = nn.Linear(HIDDEN_DIM, 1)
        with torch.no_grad():
            self.duration_proj.weight.zero_()
            self.duration_proj.bias.fill_(10.0)
        self.f0n_lin = nn.Linear(HIDDEN_DIM + STYLE_HALF, 2)

    def text_encoder(self, d_en: Tensor, s: Tensor, *_ignored: object) -> Tensor:
        """Combine the projected phoneme features with the style vector."""
        seq_len = d_en.shape[-1]
        s_expanded = s.unsqueeze(-1).expand(-1, -1, seq_len)
        combined = torch.cat([d_en, s_expanded], dim=1).transpose(1, 2)
        return cast(Tensor, self.combine(combined))

    def F0Ntrain(self, en: Tensor, s: Tensor) -> tuple[Tensor, Tensor]:
        """Predict tiny pitch and energy curves from aligned features."""
        pooled = en.mean(dim=-1)
        out = self.f0n_lin(torch.cat([pooled, s], dim=-1))
        num_frames = en.shape[-1]
        return out[:, 0:1].expand(-1, num_frames), out[:, 1:2].expand(-1, num_frames)


class FakeDecoder(nn.Module):
    """Tiny stand-in for the decoder, combining every conditioning input."""

    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(HIDDEN_DIM + 2 + STYLE_HALF, 1)

    def forward(self, asr: Tensor, f0: Tensor, n: Tensor, style_first: Tensor) -> Tensor:
        """Combine aligned text, pitch, energy, and style into a waveform."""
        num_frames = asr.shape[-1]
        style_expanded = style_first.unsqueeze(-1).expand(-1, -1, num_frames)
        combined = torch.cat([asr, f0.unsqueeze(1), n.unsqueeze(1), style_expanded], dim=1)
        return cast(Tensor, self.lin(combined.transpose(1, 2)).transpose(1, 2))


class FakeModel(nn.Module):
    """Minimal fake exposing the same sub-module call signatures as KModel."""

    def __init__(self) -> None:
        super().__init__()
        self.bert = FakeBert()
        self.bert_encoder = nn.Linear(HIDDEN_DIM, HIDDEN_DIM)
        self.predictor = FakePredictor()
        self.text_encoder = FakeTextEncoder()
        self.decoder = FakeDecoder()
        self.device = "cpu"
