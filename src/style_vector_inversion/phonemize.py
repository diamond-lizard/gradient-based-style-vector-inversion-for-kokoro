"""Text-to-phoneme-string conversion and context-length validation.

IMPORTANT: a phoneme string's own character length -- never its phoneme
count, any token count, or the length of any later boundary-token-augmented
id tensor -- is the exact quantity used to select which row of a base voice
pack to use for a given sentence. This matches the installed Kokoro
package's own confirmed row-selection convention exactly: its own
KPipeline.infer selects pack[len(ps) - 1], where ps is the phoneme string.
"""

from functools import cache

from kokoro import KPipeline
from phonemizer.backend.espeak.wrapper import EspeakWrapper

from style_vector_inversion import config

# Importing kokoro (above) transitively imports its own grapheme-to-phoneme
# fallback dependency, which unconditionally points the underlying native
# espeak-ng library at a specific bundled copy of its own data files.
# That particular bundled copy has a confirmed bug: it silently ignores
# the data directory it is actually given and fails outright the first
# time English fallback phonemization is attempted on some systems,
# regardless of that directory's own correctness. Resetting both
# overrides back to their unset default here, immediately after that
# import, makes this dependency fall back to auto-detecting a
# system-installed espeak-ng library instead -- exactly the one this
# project already asks a person running it to install -- which does not
# share that bug.
EspeakWrapper.set_library(None)
EspeakWrapper.set_data_path(None)


@cache
def _quiet_pipeline(language_code: str) -> KPipeline:
    """Construct, and cache, a non-audio-generating pipeline for one language.

    A "quiet" pipeline (constructed with model=False) performs only
    grapheme-to-phoneme conversion and text chunking; it never constructs
    or downloads a model of its own and never synthesizes audio. Caching
    by language code avoids reloading that language's own
    grapheme-to-phoneme resources (such as its espeak-ng fallback) on
    every call to phonemize_sentence below. Passes this project's own
    pinned model-repository id explicitly, matching what the installed
    package's own pipeline would otherwise silently default to and warn
    about on every call.

    Args:
        language_code: the language code to configure the pipeline with.

    Returns:
        The constructed, non-audio-generating KPipeline instance.
    """
    return KPipeline(lang_code=language_code, model=False, repo_id=config.MODEL_REPO_ID)


def phonemize_sentence(sentence: str, language_code: str) -> str:
    """Convert a single sentence of text into a phoneme string.

    Reuses, rather than duplicates, the installed Kokoro package's own
    grapheme-to-phoneme logic via a cached, non-audio-generating pipeline
    instance (see _quiet_pipeline above) configured for the requested
    language code. See this module's own docstring for why the returned
    string's character length matters later.

    Args:
        sentence: a single sentence of plain text.
        language_code: the language code to phonemize with (e.g. "en-us").

    Returns:
        The phoneme string for the given sentence.
    """
    pipeline = _quiet_pipeline(language_code)
    chunks = [result.phonemes for result in pipeline(sentence) if result.phonemes]
    return " ".join(chunks)


def validate_context_length(phonemes: str, max_length: int, sentence: str) -> None:
    """Validate a phoneme string's length fits the model's max context length.

    Args:
        phonemes: a phoneme string, as produced by phonemize_sentence above.
        max_length: the model's maximum supported context length
        (KokoroBackend.max_context_length).
        sentence: the original calibration sentence that produced
        phonemes, named in the raised error if validation fails.

    Raises:
        ValueError: if len(phonemes) exceeds max_length.
    """
    if len(phonemes) > max_length:
        raise ValueError(
            f"Calibration sentence {sentence!r} produced a phoneme string "
            f"of length {len(phonemes)}, exceeding the model's maximum "
            f"supported context length of {max_length}."
        )
