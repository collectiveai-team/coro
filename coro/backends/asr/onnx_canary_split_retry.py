"""INT8 decoder-step retry for Canary windows decoded with the fp32 step on CUDA.

On CUDA the dynamic INT8 ``decoder_step`` runs its ``MatMulInteger`` and
``DynamicQuantizeLinear`` nodes on the CPU execution provider, with copies
around them, so the fp32 step decodes about 4x faster. The fp32 step alone
transcribes worse on telephone audio (more early stops and word loops), so a
window is decoded once more with the INT8 step when its fp32 reading shows one
of three failures:

- ``alignment``: CTC word alignment rejects the window;
- ``loop``: a phrase of 1 to 4 words repeats ``MIN_LOOP_REPEATS`` times in a row;
- ``uncovered_speech``: ``GAP_RETRY_SECONDS`` or more of Speech Spans have no
  aligned word, each word widened by ``WORD_MARGIN_SECONDS``.

The INT8 step runs on the CPU execution provider, where those nodes ran
anyway, so the retry adds no GPU memory. It lives in a shallow copy of the
model that shares the encoder and cross-attention K/V sessions; concurrent
windows never swap a decoder on a shared object. Evidence: issue 153 / 09.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

import numpy as np

from coro.audio import SAMPLE_RATE
from coro.backends.asr.onnx_canary_split_artifacts import _resolve_artifacts
from coro.settings.selection import FP32_QUANTIZATION_SENTINEL

if TYPE_CHECKING:
    from collections.abc import Sequence

    import onnxruntime as rt

    from coro.backends.asr.onnx_canary_split_adapter import SplitCanaryAsr
    from coro.core.models import TranscriptToken
    from coro.core.protocols import SpeechSegmenter
    from coro.settings.selection import CanaryCudaDecoderStep

CANARY_DECODER_RETRY_REVISION: Final = "1"
"""Version of the retry rule; part of the ASR Fingerprint."""

MIN_LOOP_REPEATS: Final = 6
MAX_LOOP_PHRASE_WORDS: Final = 4
GAP_RETRY_SECONDS: Final = 5.0
WORD_MARGIN_SECONDS: Final = 0.3

RetryReason = Literal["alignment", "loop", "uncovered_speech"]
RetryCountTable = dict[RetryReason, int]
Reading = tuple[str, "list[TranscriptToken] | None"]
"""A decoded text and its aligned words, None when CTC alignment rejected it."""

_WORD_CHARS = re.compile(r"\W+")


@dataclass(frozen=True)
class DecoderRetry:
    """The ASR copy with the INT8 decoder step, and the Speech Segmenter it checks."""

    asr: SplitCanaryAsr
    speech_segmenter: SpeechSegmenter


def repeated_phrase(text: str) -> str | None:
    """Return a 1-4 word phrase that repeats ``MIN_LOOP_REPEATS`` times in a row, if any.

    Words are compared lowercased and without punctuation, so ``"92. 92. 92."``
    counts as a loop of ``92``.
    """
    words = [w for w in (_WORD_CHARS.sub("", word.lower()) for word in text.split()) if w]
    for size in range(1, MAX_LOOP_PHRASE_WORDS + 1):
        for start in range(len(words) - size * MIN_LOOP_REPEATS + 1):
            phrase = words[start : start + size]
            if all(
                words[start + k * size : start + (k + 1) * size] == phrase
                for k in range(1, MIN_LOOP_REPEATS)
            ):
                return " ".join(phrase)
    return None


def uncovered_speech_seconds(
    spans: list[tuple[int, int]], tokens: list[TranscriptToken], samples: int
) -> float:
    """Return the seconds of Speech Spans that no aligned word covers.

    Silero splits speech at short pauses, so a dropped sentence shows up as
    several uncovered spans; their total is measured, not the longest one.
    """
    speech = np.zeros(samples, dtype=bool)
    for start, end in spans:
        speech[start:end] = True
    for token in tokens:
        start = max(0, int((token.start - WORD_MARGIN_SECONDS) * SAMPLE_RATE))
        speech[start : int((token.end + WORD_MARGIN_SECONDS) * SAMPLE_RATE)] = False
    return float(speech.sum()) / SAMPLE_RATE


def retry_reason(
    text: str,
    tokens: list[TranscriptToken] | None,
    speech_spans: list[tuple[int, int]],
    samples: int,
) -> RetryReason | None:
    """Return why a fp32 reading should be decoded again with INT8, or None to keep it.

    Args:
        text: The fp32 decoded text.
        tokens: Its aligned words, or None when CTC alignment rejected it.
        speech_spans: The window's Speech Spans.
        samples: The window length in samples.

    """
    if tokens is None:
        return "alignment"
    if repeated_phrase(text) is not None:
        return "loop"
    if uncovered_speech_seconds(speech_spans, tokens, samples) >= GAP_RETRY_SECONDS:
        return "uncovered_speech"
    return None


def keep_reading(reason: RetryReason, first: Reading, retried: Reading) -> Reading:
    """Choose between the fp32 reading and its INT8 retry.

    After a rejected alignment the retry is kept, aligned or not. After a loop
    it is kept when it aligns. After uncovered speech it is kept when it aligns
    more words.
    """
    retried_tokens = retried[1]
    if reason == "alignment":
        return retried
    if retried_tokens is None:
        return first
    if reason == "loop" or len(retried_tokens) > len(first[1] or []):
        return retried
    return first


def build_decoder_retry(
    asr: SplitCanaryAsr,
    *,
    model_asr: str,
    quantization: str | None,
    decoder_quantization: str,
    hf_token: str | None,
    session_options: rt.SessionOptions,
    speech_segmenter: SpeechSegmenter,
) -> DecoderRetry:
    """Load the quantized ``decoder_step`` on CPU into a copy of ``asr``.

    The copy shares every other session with ``asr``.
    """
    import onnxruntime as rt

    artifacts = _resolve_artifacts(
        model_asr,
        quantization=quantization,
        decoder_quantization=decoder_quantization,
        hf_token=hf_token,
    )
    session = rt.InferenceSession(
        str(artifacts.decoder_step),
        sess_options=session_options,
        providers=["CPUExecutionProvider"],
    )
    retry_asr = copy.copy(asr)
    # The split class aliases _decoder to _decoder_step; keep them together.
    retry_asr._decoder_step = retry_asr._decoder = session  # type: ignore[attr-defined]
    return DecoderRetry(asr=retry_asr, speech_segmenter=speech_segmenter)


def decoder_retry_step(
    providers: Sequence[str] | None,
    decoder_quantization: str | None,
    cuda_decoder_step: CanaryCudaDecoderStep,
) -> str | None:
    """Return the ``decoder_step`` quantization of the Decoder Retry, or None for no retry.

    The Decoder Retry applies when the decoder runs on CUDA and a quantized step
    is configured.
    """
    import onnxruntime as rt

    candidates = providers if providers is not None else rt.get_available_providers()
    on_cuda = bool(candidates) and candidates[0] == "CUDAExecutionProvider"
    if not on_cuda or cuda_decoder_step != "fp32-with-quantized-retry":
        return None
    if decoder_quantization in (None, FP32_QUANTIZATION_SENTINEL):
        return None
    return decoder_quantization
