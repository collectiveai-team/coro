"""The split Canary decode loop finishes each batch item at its EOS or its decode cap.

The model is the real ``_NemoConformerAEDSplitDecode`` class with an in-memory
decoder step: row ``r`` of a batch follows the token script chosen by its
encoder embeddings, indexed by how many tokens it decoded, whatever the other
rows do. A script continues after EOS, as Canary does when it is fed EOS.
"""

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


def _model():
    """Build the split class around the fake step without loading ONNX sessions."""
    asr = object.__new__(_split_canary_asr_class())
    step = FakeDecoderStep()
    asr.config = {}
    asr._vocab = _VOCAB
    asr._tokens = dict(_IDS)
    asr._eos_token_id = EOS
    asr._decoder = step
    asr._decode = step
    asr._kv_cache = threading.local()
    asr._transcribe_input = np.array(
        [[_IDS[" "], *(_IDS[t] for t in _PREFIX[1:7]), *(_IDS[t] for t in _PREFIX[8:11])]],
        dtype=np.int64,
    )
    return asr


def _encoded(scripts: list[int], seconds: list[float]):
    frames = max(round(s / _FRAME_SECONDS) for s in seconds)
    embeddings = np.zeros((len(scripts), frames, 4), dtype=np.float32)
    embeddings[:, 0, 0] = scripts
    mask = np.zeros((len(scripts), frames), dtype=np.int64)
    for row, s in enumerate(seconds):
        mask[row, : round(s / _FRAME_SECONDS)] = 1
    return embeddings, mask


def _ids(asr, scripts, seconds, decoding=None):
    decoding = decoding or type(asr)._decoding
    return [list(ids) for ids, _, _ in decoding(asr, *_encoded(scripts, seconds), language="en")]


def test_batched_items_decode_as_they_do_one_by_one():
    asr = _model()
    alone = [_ids(asr, [script], [2.0])[0] for script in (0, 1)]

    assert _ids(asr, [0, 1], [2.0, 2.0]) == alone == [[UNO], [UNO, DOS, TRES, DOS]]


def test_onnx_asr_keeps_the_tokens_decoded_after_an_items_eos():
    """The contamination this override removes (#153, issue 13)."""
    asr = _model()

    assert _ids(asr, [0, 1], [2.0, 2.0], NemoConformerAED._decoding)[0] != [UNO]


def test_logprobs_cover_only_the_tokens_before_eos():
    asr = _model()

    results = list(asr._decoding(*_encoded([0, 1], [2.0, 2.0]), language="en"))

    assert [len(logprobs) for _, _, logprobs in results] == [1, 4]


def test_an_item_without_eos_stops_at_its_cap_and_is_reported():
    asr = _model()

    ids = _ids(asr, [1, 2], [2.0, 3.0])

    assert ids[0] == [UNO, DOS, TRES, DOS]
    assert ids[1] == [LOOP] * (DECODE_CAP_BASE_TOKENS + 3 * DECODE_CAP_TOKENS_PER_SECOND)
    assert asr.decode_cap_hits() == [False, True]


def test_cap_hits_belong_to_the_thread_that_decoded():
    asr = _model()
    _ids(asr, [2], [1.0])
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
    asr = _model()
    asr.config = {"max_sequence_length": _PREFIX_LEN + 50}

    assert len(_ids(asr, [2], [28.0])[0]) == 50
    assert asr.decode_cap_hits() == [False]


@pytest.mark.parametrize("script", [0, 1])
@pytest.mark.parametrize(
    "kwargs", [{"language": "en"}, {"language": "es", "target_language": "en", "pnc": False}]
)
def test_one_item_matches_onnx_asr_when_no_cap_is_hit(script, kwargs):
    """Guards the copied prefix and output code against onnx-asr drift."""
    asr = _model()
    encoded = _encoded([script], [2.0])

    ours = [(list(i), list(p)) for i, _, p in asr._decoding(*encoded, **kwargs)]
    theirs = [(list(i), list(p)) for i, _, p in NemoConformerAED._decoding(asr, *encoded, **kwargs)]

    assert ours == theirs
    ours_prompt, theirs_prompt = asr._decoder.prompts
    assert ours_prompt == theirs_prompt
