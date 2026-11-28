"""Greedy Canary decode loop that finishes each batch item on its own.

onnx-asr 0.11.0's ``NemoConformerAED._decoding`` stops only when every item of
the batch emits EOS in the same step, and keeps the tokens an item decodes
after its own EOS. One item that never reaches EOS then decodes to the
1024-step limit and changes the text of its batch neighbours (9 of 20 real
Speech Spans of AMI ES2002a 0-600 s decoded batched differed from one-by-one).
``decode_greedy`` finishes an item at its first EOS, or after its decode cap,
and forces EOS for it afterwards. Evidence: issue 153 / 13.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, NamedTuple

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    import numpy.typing as npt

CANARY_DECODE_CAP_REVISION: Final = "1"
"""Version of the per-item EOS and cap rule; part of the ASR Fingerprint."""

# Measured with Canary's SentencePiece tokenizer: AMI 2 s sliding windows reach
# p99.9 13.87 and at most 19.1 tokens/s, 28 s windows p99.9 8.05 tokens/s, and
# segments under 1 s at most 13 tokens. The worst real case uses 53% of the cap.
DECODE_CAP_BASE_TOKENS: Final = 32
DECODE_CAP_TOKENS_PER_SECOND: Final = 20


def decode_cap_tokens(seconds: npt.NDArray[np.floating]) -> npt.NDArray[np.int64]:
    """Return the most tokens each item may decode, from its audio duration in seconds."""
    return DECODE_CAP_BASE_TOKENS + np.floor(DECODE_CAP_TOKENS_PER_SECOND * seconds).astype(
        np.int64
    )


def decoding_prefix(
    transcribe_input: npt.NDArray[np.int64],
    tokens: Mapping[str, int],
    batch_size: int,
    kwargs: Mapping[str, object | None],
) -> npt.NDArray[np.int64]:
    """Return each item's decoder prompt, built as onnx-asr 0.11.0's ``_decoding`` builds it."""
    batch_tokens = np.repeat(transcribe_input, batch_size, axis=0)

    language = kwargs.get("language")
    if language:
        batch_tokens[:, 4] = tokens[f"<|{language}|>"]

    target_language = kwargs.get("target_language") or language
    if target_language:
        batch_tokens[:, 5] = tokens[f"<|{target_language}|>"]

    pnc = kwargs.get("pnc")
    if pnc is not None:
        if isinstance(pnc, bool):
            pnc = "pnc" if pnc else "nopnc"
        batch_tokens[:, 6] = tokens[f"<|{pnc}|>"]
    return batch_tokens


class GreedyDecode(NamedTuple):
    """The tokens each item decoded after the prefix, and which items hit their cap."""

    tokens: npt.NDArray[np.int64]
    """Shape ``(batch, steps)``; EOS fills every position after an item finished."""
    logprobs: npt.NDArray[np.float32]
    cap_hits: npt.NDArray[np.bool_]


def decode_greedy(
    step: Callable[[npt.NDArray[np.int64]], npt.NDArray[np.float32]],
    prefix: npt.NDArray[np.int64],
    *,
    eos_token_id: int,
    max_sequence_length: int,
    caps: npt.NDArray[np.int64],
) -> GreedyDecode:
    """Decode greedily until every item emitted EOS or decoded ``caps[i]`` tokens.

    Args:
        step: Returns the last-position logits ``(batch, vocab)`` for the tokens so far.
        prefix: The decoder prompt, ``(batch, prefix_len)``.
        eos_token_id: The end-of-text token.
        max_sequence_length: The most prefix plus decoded tokens, as in onnx-asr.
        caps: The most tokens each item may decode before EOS.

    """
    batch_size, prefix_len = prefix.shape
    batch_tokens = prefix
    batch_logprobs = np.zeros((batch_size, 0), dtype=np.float32)
    finished = np.zeros(batch_size, dtype=bool)
    cap_hits = np.zeros(batch_size, dtype=bool)
    decoded = np.zeros(batch_size, dtype=np.int64)
    while batch_tokens.shape[1] < max_sequence_length:
        logits = step(batch_tokens)
        next_tokens = np.argmax(logits, axis=-1)
        finished |= next_tokens == eos_token_id
        if finished.all():
            break
        next_tokens = np.where(finished, eos_token_id, next_tokens)
        next_logprobs = np.take_along_axis(logits, next_tokens[:, None], axis=-1).squeeze(axis=-1)
        batch_tokens = np.concatenate((batch_tokens, next_tokens[:, None]), axis=-1)
        batch_logprobs = np.concatenate((batch_logprobs, next_logprobs[:, None]), axis=-1)
        decoded += ~finished
        cap_hits |= ~finished & (decoded >= caps)
        finished |= cap_hits
        if finished.all():
            break
    return GreedyDecode(batch_tokens[:, prefix_len:], batch_logprobs, cap_hits)
