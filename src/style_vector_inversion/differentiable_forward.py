"""Gradient-preserving reimplementation of KModel's forward computation.

Reproduces, entirely without disabling gradient tracking anywhere, the
sequence the installed package's own forward computation performs:
constructing the text attention mask from input lengths; running the
phoneme-level encoder and its linear projection; running the prosody
predictor's own text encoder and recurrent layer conditioned on the style
vector's second half; predicting per-phoneme durations; building a
phoneme-to-audio-frame alignment matrix from those durations; predicting
pitch and energy from the aligned prosody features; running the text
encoder and aligning its output the same way; and running the decoder
conditioned on the style vector's first half to produce the final
waveform.

Two specific partial-gradient-flow limitations, plus one additional
implementation note, are an accepted, known consequence of this approach
rather than a bug. First, the alignment-matrix construction step blocks
gradient from reaching the predicted duration itself, since building that
matrix requires rounding and an integer cast that cannot carry gradient.
Second, the decoder's own internal gradient-disabled block — inside its
generator's forward method, wrapping the pitch-driven harmonic
excitation-source computation specifically — blocks gradient from
reaching that one pathway. The style vector still receives gradient
through other, unblocked paths inside that same decoder: it conditions
the initial encoder block, every intermediate decode block, and the
generator's own upsampling stages, all of which sit outside that no-grad
block. Third, the two recurrent sub-modules whose own inputs actually
carry gradient from the style vector run with the accelerated CUDA
recurrent-kernel backend disabled for the duration of just their own
call, and only when a backward pass through this function is genuinely
about to be attempted: that accelerated kernel does not support a
backward pass while its owning module stays permanently in evaluation
mode, which every pretrained module in this project always does. This
narrow, conditional disabling never applies when gradient tracking is
off, so an existing, unrelated comparison elsewhere in this project that
deliberately runs this same function without gradient tracking keeps
selecting its own kernels exactly as it did before.
"""

from typing import cast

import torch
from kokoro import KModel
from torch import Tensor

from style_vector_inversion.alignment import build_alignment_matrix
from style_vector_inversion.cudnn_backward_guard import cudnn_disabled_for_backward
from style_vector_inversion.differentiable_f0n_train import differentiable_f0n_train


def differentiable_forward(
    model: KModel, input_ids: Tensor, style: Tensor, speed: float
) -> Tensor:
    """Run this reimplementation of the model's forward pass, gradient intact.

    Accepts the same model, phoneme-id tensor, style vector, and speed
    inputs the installed package's own forward computation accepts.

    Args:
        model: an already-loaded KModel instance (or any object exposing
        the same sub-module attributes and a device attribute).
        input_ids: a (1, N) boundary-token-augmented phoneme-id tensor.
        style: a (1, 256) style vector.
        speed: a speaking-rate multiplier.

    Returns:
        The synthesized audio waveform tensor, still attached to any
        autograd graph style or input_ids belongs to.
    """
    input_lengths = torch.full(
        (input_ids.shape[0],),
        input_ids.shape[-1],
        device=input_ids.device,
        dtype=torch.long,
    )
    text_mask = torch.arange(int(input_lengths.max().item()), device=input_ids.device)
    text_mask = text_mask.unsqueeze(0).expand(input_lengths.shape[0], -1)
    text_mask = torch.gt(text_mask + 1, input_lengths.unsqueeze(1)).to(model.device)
    bert_dur = model.bert(input_ids, attention_mask=(~text_mask).int())
    d_en = model.bert_encoder(bert_dur).transpose(-1, -2)
    s = style[:, 128:]
    with cudnn_disabled_for_backward(s.requires_grad):
        d = model.predictor.text_encoder(d_en, s, input_lengths, text_mask)
    x, _ = model.predictor.lstm(d)
    duration = model.predictor.duration_proj(x)
    duration = torch.sigmoid(duration).sum(dim=-1) / speed
    pred_dur = torch.round(duration).clamp(min=1).long().squeeze()
    pred_aln_trg = build_alignment_matrix(pred_dur).to(model.device)
    en = d.transpose(-1, -2) @ pred_aln_trg
    f0_pred, n_pred = differentiable_f0n_train(model, en, s)
    t_en = model.text_encoder(input_ids, input_lengths, text_mask)
    asr = t_en @ pred_aln_trg
    return cast(Tensor, model.decoder(asr, f0_pred, n_pred, style[:, :128]).squeeze())
