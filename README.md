# style-vector-inversion

`style-vector-inversion` derives a personalized [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M)
voice pack for a specific person's voice. It optimizes a single small
conditioning vector against a completely frozen, unmodified pretrained
Kokoro model, comparing synthesized audio to one or more reference
recordings of the target speaker with a content-independent perceptual
loss. No weight of the pretrained model is ever changed. The result is a
single `.pt` voice-pack file, directly usable by the standard, unmodified
`kokoro` package exactly like any of its own bundled voices.

This tool's methodology — optimizing a conditioning vector against a
frozen, unmodified text-to-speech model by comparing time-pooled
statistics of a frozen self-supervised speech model's hidden states,
rather than an aligned, transcript-dependent reconstruction — is based on
the technique described in Gyeongmin Kim, "Extracting Voice Styles from
Frozen TTS Models via Gradient-Based Inverse Optimization," arXiv:2607.25351
[eess.AS], <https://doi.org/10.48550/arXiv.2607.25351>. That paper applies
the technique to a different frozen model (SupertonicTTS); this project
applies the same general approach to Kokoro-82M.

## Prerequisites

- **[uv](https://docs.astral.sh/uv/)** — the sole package-management and
  environment tool this project uses. Install it via your own package
  manager or uv's own installer before doing anything else.
- **espeak-ng** — a system-level package the installed Kokoro package's
  grapheme-to-phoneme fallback depends on for out-of-dictionary words and
  for several supported languages. Install it via your own operating
  system's package manager (for example `apt install espeak-ng`,
  `brew install espeak-ng`, or your distribution's equivalent).
- **Network access on first run** — the pretrained model, its
  configuration, a base voice pack, and the speech-feature-model
  checkpoint are all downloaded and cached the first time you run the
  program. Subsequent runs reuse the cached files.

## Usage

Run `uv sync` once, from the project root, to install every dependency
into a managed virtual environment. From then on, invoke the program
through its shell wrapper — it resolves its own project root
automatically, so it works whether run directly or through a symlink on
your own command search path, and never changes your current directory:

```sh
bin/style-vector-inversion \
  --reference-audio recording1.wav --reference-audio recording2.wav \
  --base-voice af_heart \
  --calibration-text calibration.txt \
  --output my_voice.pt
```

`--reference-audio` may be repeated to supply more than one recording.
`--base-voice` accepts either a bundled Kokoro voice name (such as
`af_heart`) or a local path to a `.pt` voice-pack file. `--calibration-text`
is a plain-text file with one calibration sentence per line (five or more
is recommended). The resulting voice pack is written to the path given by
`--output`, which must end in `.pt`.

Once saved, the resulting file is used exactly like any other Kokoro
voice:

```python
from kokoro import KPipeline

pipeline = KPipeline(lang_code="en-us")
for _, _, audio in pipeline("Hello there!", voice="my_voice.pt"):
    ...  # use audio as usual
```

## Choosing reference audio and calibration text

These two inputs are unrelated to each other, and that's by design — the
program never checks what either one says, so their content, language,
and length don't need to match at all.

- **Reference audio** should be one or more recordings of the target
  speaker's own voice, saying anything at all. Clear, clean recordings
  work best; try to avoid heavy background noise, music, or other people
  talking. Aim for somewhere around 10 to 30 seconds in total — a little
  less can still work, and more generally helps, up to a couple of
  minutes. If you have several separate recordings, just pass each one
  with its own `--reference-audio` flag rather than combining them
  yourself.
- Almost any common audio file format works — `.wav`, `.mp3`, `.flac`,
  `.m4a`, and most others are all fine, at any sample rate and channel
  count, since the program converts everything automatically. A
  lossless format such as `.wav` or `.flac` is preferred if you have a
  choice, but an ordinary, reasonably high-quality `.mp3` (an audiobook
  recording, for example) works fine too; only heavily compressed,
  very-low-bitrate audio is worth avoiding.
- **Calibration text** is a list of ordinary sentences, one per line, that
  gets read aloud (in the synthetic voice being adjusted) many times
  during the process. Provide at least 5 sentences. A few classic
  sentences that use a wide variety of sounds work well — for example,
  "The quick brown fox jumps over the lazy dog" — and mixing in some
  sentences of different lengths helps too.

## Command-line options

| Option | Default | Purpose |
| --- | --- | --- |
| `--reference-audio PATH` | *(required, repeatable)* | A reference-audio recording of the target speaker. Supply more than once for multiple recordings. |
| `--base-voice TEXT` | *(required)* | A bundled Kokoro voice name, or a local `.pt` voice-pack file path. |
| `--calibration-text PATH` | *(required)* | Path to a plain-text file of calibration sentences, one per line. |
| `--output PATH` | *(required)* | Path to save the resulting voice-pack `.pt` file to. Must end in `.pt` and must not contain a comma. |
| `--language-code TEXT` | `en-us` | Language code to phonemize calibration sentences with. |
| `--model-revision TEXT` | `f3ff3571791e39611d31c381e3a41a3af07b4987` | Pinned Kokoro model-repository revision. |
| `--device TEXT` | `auto` | Compute device: `auto` (select CUDA if available, else CPU), `cpu`, `cuda`, or another device string. |
| `--learning-rate FLOAT` | `0.01` | Optimizer learning rate. |
| `--max-steps INTEGER` | `1000` | Maximum optimization step count. |
| `--eval-interval INTEGER` | `50` | Steps between full-calibration-set evaluations. |
| `--gradient-clip-norm FLOAT` | `1.0` | Maximum allowed gradient norm. |
| `--delta-norm-cap-ratio FLOAT` | `0.5` | Adjustment-vector norm cap, as a ratio of the base voice's typical row norm. |
| `--lr-decay-factor FLOAT` | `0.5` | Multiplier applied to the learning rate when decay fires. |
| `--lr-decay-patience INTEGER` | `3` | Evaluations with no sufficient improvement before decay fires. |
| `--lr-decay-threshold FLOAT` | `0.01` | Minimum relative improvement to count as progress. |
| `--lr-decay-cooldown INTEGER` | `0` | Evaluations to wait after a decay before resuming improvement checks. |
| `--lr-decay-min-lr FLOAT` | `1e-05` | Floor below which the learning rate is never reduced further. |
| `--speech-model-checkpoint TEXT` | `microsoft/wavlm-base-plus` | Speech self-supervised model checkpoint identifier, used by the perceptual loss. |
| `--speech-model-layer INTEGER` | `4` | Speech-model hidden-state layer index used by the perceptual loss. |
| `--quiet` | off | Reduce log verbosity to warnings and above. |
| `--help` | — | Show usage information and exit. |

There is deliberately no option to skip the automatic forward-pass parity
check that runs before every optimization attempt: it cannot be bypassed.
There is also deliberately no general-purpose random-seed option, since
the optimization run never fixes Kokoro's own synthesis randomness, and
calibration sentences are always cycled in the same fixed order they were
loaded in.

## Tuning guidance

The defaults above are reasonable starting points, not universally correct
values; the right setting for any of the following depends on your own
reference recordings, base voice, and hardware.

- **`--learning-rate`**: a smaller value optimizes more slowly but more
  stably; a larger value converges faster but risks overshooting or
  destabilizing the adjustment vector. If the reported aggregate loss
  oscillates or diverges rather than trending downward, try a smaller
  learning rate first.
- **`--max-steps`**: an upper bound on how long a run can take; the
  optimization loop typically stops earlier on its own once the aggregate
  loss plateaus. Raise this if a run consistently reaches the step cap
  without plateauing.
- **`--gradient-clip-norm`**: guards against any single step's gradient
  being unusually large. Lowering it trades some optimization speed for
  more stability; raising it does the reverse.
- **`--delta-norm-cap-ratio`**: bounds how far the adjustment vector may
  drift from the base voice, as a ratio of that voice's own typical
  per-row vector norm. A smaller ratio keeps the result closer to the
  base voice's own character; a larger ratio allows a more dramatic
  adjustment, at greater risk of pushing synthesis into a region the
  decoder was never trained on.
- **Learning-rate decay** (`--lr-decay-factor`, `--lr-decay-patience`,
  `--lr-decay-threshold`, `--lr-decay-cooldown`, `--lr-decay-min-lr`):
  automatically reduces the learning rate once progress stalls, and
  always runs -- there is no option to turn it off. `--lr-decay-factor`
  sets how much the rate shrinks each time decay fires (a smaller
  fraction decays more aggressively). `--lr-decay-patience` sets how
  many consecutive evaluations must show insufficient improvement before
  decay fires; lowering it reacts to a plateau sooner, at the risk of
  reducing the rate during ordinary short-term noise. `--lr-decay-threshold`
  sets how large a relative improvement counts as genuine progress rather
  than a plateau. `--lr-decay-cooldown` sets how many evaluations to wait
  after one decay before another can fire. `--lr-decay-min-lr` sets a
  floor the learning rate is never reduced below, so optimization always
  keeps making some progress rather than stalling completely.

## Known limitations

- **No length-dependent variation is captured.** The same fixed
  adjustment is applied to the base voice regardless of how long the
  text being synthesized is. If a target speaker's real voice genuinely
  changes character between short and long utterances, this will not be
  reflected in the result.
- **Fidelity is bounded by the frozen model's own expressiveness.** Since
  no weight of the pretrained model is ever changed, the achievable
  result can only be as close to the target speaker as some point within
  the space the frozen decoder is already capable of producing allows.
- **Gradient flow into the style vector is only partial.** The decoder's
  own pitch-driven excitation-source computation runs inside its own
  internal block that never carries gradient, independent of anything
  this program does. The style vector still receives gradient through
  other, unblocked paths, so optimization still works, but it cannot
  directly shape that one pathway.
- **Synthesis is not perfectly deterministic.** Part of the decoder's own
  source-signal generation draws genuine random numbers on every forward
  pass, adding noise to the optimization's gradients from step to step.
  Ordinary optimizers tolerate this reasonably well, but it means two
  runs against identical inputs will not produce bit-identical results.
- **Predicted duration and timing cannot be directly shaped by this
  optimization.** The step that turns predicted per-phoneme durations
  into an alignment matrix blocks gradient from reaching that duration
  prediction itself. The learned adjustment can still shape timbral and
  other qualities that survive through other paths, but not rhythm or
  pacing, through this mechanism.
