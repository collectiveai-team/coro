"""The split Canary decode loop finishes each batch item at its EOS or its decode cap.

The tests call ``recognize_batch`` of the real ``_NemoConformerAEDSplitDecode``
class, built around an in-memory encoder and decoder step instead of ONNX
sessions. The first sample of a waveform picks its token script; row ``r``
follows that script, indexed by how many tokens it decoded, whatever the other
rows do. A script continues after EOS, as Canary does when it is fed EOS.
"""

# botica: ignore-file[test-through-interface] -- the constructor loads three ONNX sessions, so
# _model sets the attributes it would set; the tests call only recognize_batch and decode_cap_hits

from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("onnx_asr")

from onnx_asr.models.nemo import NemoConformerAED

from coro.backends.asr.canary_decode_cap import (
    DECODE_CAP_BASE_TOKENS,
    DECODE_CAP_TOKENS_PER_SECOND,
    decode_cap_tokens,
)
from coro.backends.asr.onnx_canary_split_decoder import _split_canary_asr_class

_PREFIX = ["\u2581", "<|startofcontext|>", "<|startoftranscript|>", "<|emo:undefined|>"]
_PREFIX += ["<|en|>", "<|es|>", "<|pnc|>", "<|nopnc|>", "<|noitn|>", "<|notimestamp|>"]
_PREFIX += ["<|nodiarize|>", "<|endoftext|>"]
_WORDS = ["\u2581uno", "\u2581dos", "\u2581tres", "\u2581loop"]
_VOCAB = {token_id: token.replace("\u2581", " ") for token_id, token in enumerate(_PREFIX + _WORDS)}
_IDS = {token: token_id for token_id, token in _VOCAB.items()}
EOS = _IDS["<|endoftext|>"]
UNO, DOS, TRES, LOOP = (_IDS[" uno"], _IDS[" dos"], _IDS[" tres"], _IDS[" loop"])
_PREFIX_LEN = 10
_FRAME_SECONDS = 0.08
SAMPLE_RATE = 16_000

SCRIPTS = {
    0: [UNO, EOS, TRES, TRES, TRES, EOS],  # stops early, then goes on if fed EOS
    1: [UNO, DOS, TRES, DOS, EOS],
    2: [LOOP] * 2000,  # never emits EOS
}


class FakeDecoderStep:
    """Picks each row's next token from its script; ``decoder_mems`` grows like Canary's."""

    def __init__(self) -> None:
        self.prompts: list[list[list[int]]] = []

    def get_inputs(self):
        return [SimpleNamespace(name="decoder_mems", shape=[2, "B", "P", 4])]

    def __call__(self, input_ids, encoder_embeddings, encoder_mask, decoder_mems):
        step = input_ids.shape[1] - _PREFIX_LEN
        if decoder_mems.shape[2] == 0:
            self.prompts.append(input_ids.tolist())
        new = input_ids.shape[1] - decoder_mems.shape[2]
        logits = np.zeros((input_ids.shape[0], new, len(_VOCAB)), dtype=np.float32)
        for row in range(input_ids.shape[0]):
            script = SCRIPTS[int(encoder_embeddings[row, 0, 0])]
            logits[row, -1, script[min(step, len(script) - 1)]] = 1.0
        mems = np.ones((2, input_ids.shape[0], input_ids.shape[1], 4), dtype=np.float32)
        return logits, mems


def _encode(waveforms, waveforms_len):
    """Encode each waveform to one frame per 80 ms, carrying its script in frame 0."""
    frames = np.maximum(np.rint(waveforms_len / SAMPLE_RATE / _FRAME_SECONDS), 1).astype(np.int64)
    embeddings = np.zeros((len(waveforms), int(frames.max()), 4), dtype=np.float32)
    embeddings[:, 0, 0] = waveforms[:, 0]
    mask = (np.arange(embeddings.shape[1])[None, :] < frames[:, None]).astype(np.int64)
    return embeddings, mask


def _model(asr_class=None):
    """Build ``asr_class`` around the in-memory encoder and step, without ONNX sessions."""
    asr = object.__new__(asr_class or _split_canary_asr_class())
    step = FakeDecoderStep()
    asr.config = {}
    vars(asr).update(
        _vocab=_VOCAB,
        _tokens=dict(_IDS),
        _eos_token_id=EOS,
        _preprocessor=lambda waveforms, waveforms_len: (waveforms, waveforms_len),
        _encode=_encode,
        _decoder=step,
        _decode=step,
        _kv_cache=threading.local(),
        _transcribe_input=np.array(
            [[_IDS[" "], *(_IDS[t] for t in _PREFIX[1:7]), *(_IDS[t] for t in _PREFIX[8:11])]],
            dtype=np.int64,
        ),
    )
    return asr, step


def _waveforms(scripts: list[int], seconds: list[float]):
    lengths = np.array([round(s * SAMPLE_RATE) for s in seconds], dtype=np.int64)
    waveforms = np.zeros((len(scripts), int(lengths.max())), dtype=np.float32)
    waveforms[:, 0] = scripts
    return waveforms, lengths


def _recognize(asr, scripts, seconds, **kwargs):
    return list(
        asr.recognize_batch(*_waveforms(scripts, seconds), **(kwargs or {"language": "en"}))
    )


def _tokens(asr, scripts, seconds):
    return [result.tokens for result in _recognize(asr, scripts, seconds)]


def test_batched_items_decode_as_they_do_one_by_one():
    asr, _ = _model()
    alone = [_tokens(asr, [script], [2.0])[0] for script in (0, 1)]

    assert (
        _tokens(asr, [0, 1], [2.0, 2.0]) == alone == [[" uno"], [" uno", " dos", " tres", " dos"]]
    )


def test_onnx_asr_keeps_the_tokens_decoded_after_an_items_eos():
    """The contamination this override removes (#153, issue 13)."""
    asr, _ = _model(NemoConformerAED)

    assert _tokens(asr, [0, 1], [2.0, 2.0])[0] != [" uno"]


def test_logprobs_cover_only_the_tokens_before_eos():
    asr, _ = _model()

    results = _recognize(asr, [0, 1], [2.0, 2.0])

    assert [len(result.logprobs) for result in results] == [1, 4]


def test_an_item_without_eos_stops_at_its_cap_and_is_reported():
    asr, _ = _model()

    tokens = _tokens(asr, [1, 2], [2.0, 3.0])

    assert tokens[0] == [" uno", " dos", " tres", " dos"]
    assert tokens[1] == [" loop"] * (DECODE_CAP_BASE_TOKENS + 3 * DECODE_CAP_TOKENS_PER_SECOND)
    assert asr.decode_cap_hits() == [False, True]


def test_cap_hits_belong_to_the_thread_that_decoded():
    asr, _ = _model()
    _tokens(asr, [2], [1.0])
    other: list[list[bool]] = []

    thread = threading.Thread(target=lambda: other.append(asr.decode_cap_hits()))
    thread.start()
    thread.join()

    assert asr.decode_cap_hits() == [True]
    assert other == [[]]


def test_the_cap_grows_with_the_audio_duration():
    np.testing.assert_array_equal(
        decode_cap_tokens(np.array([0.0, 0.5, 2.0, 28.0])), [32, 42, 72, 592]
    )


def test_the_sequence_limit_still_bounds_a_long_capped_item():
    asr, _ = _model()
    asr.config = {"max_sequence_length": _PREFIX_LEN + 50}

    assert len(_tokens(asr, [2], [28.0])[0]) == 50
    assert asr.decode_cap_hits() == [False]


@pytest.mark.parametrize("script", [0, 1])
@pytest.mark.parametrize(
    "kwargs", [{"language": "en"}, {"language": "es", "target_language": "en", "pnc": False}]
)
def test_one_item_matches_onnx_asr_when_no_cap_is_hit(script, kwargs):
    """Guards the copied prefix and output code against onnx-asr drift."""
    ours, our_step = _model()
    theirs, their_step = _model(NemoConformerAED)

    assert _recognize(ours, [script], [2.0], **kwargs) == _recognize(
        theirs, [script], [2.0], **kwargs
    )
    assert our_step.prompts == their_step.prompts
