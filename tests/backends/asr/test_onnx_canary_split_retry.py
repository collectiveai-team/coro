"""Canary on CUDA: a window decoded with the fp32 step is retried with the INT8 step."""

from __future__ import annotations

import shutil
from types import SimpleNamespace

import onnxruntime as rt
import pytest
from support.speech_segmenter import FixedSpeechSegmenter

from coro.backends.asr.onnx_canary_split import (
    OnnxCanarySplitASRAdapter,
    build_onnx_canary_split_adapter,
)
from coro.backends.asr.onnx_canary_split_retry import DecoderRetry, repeated_phrase
from coro.core.models import TranscriptToken

SAMPLE_RATE = 16_000
LANGUAGES = {"es": 171}


class TextAsr:
    """Decodes every window to the same text and counts its calls."""

    language_token_ids = LANGUAGES

    def __init__(self, text: str) -> None:
        self.text = text
        self.calls = 0

    def recognize_batch(self, waveforms, waveforms_len, /, **kwargs):
        self.calls += 1
        yield SimpleNamespace(text=self.text)


class WordAligner:
    """Aligns word i to [i, i + 0.5) s, and rejects the texts it is given."""

    def __init__(self, rejected: tuple[str, ...] = ()) -> None:
        self.rejected = rejected

    def align(self, audio, text):
        if text in self.rejected:
            raise ValueError("Canary CTC alignment did not match all transcript words")
        return [
            TranscriptToken(start=float(i), end=i + 0.5, text=f" {word}", probability=1.0)
            for i, word in enumerate(text.split())
        ]


def _pcm(seconds: float) -> bytes:
    return b"\x00\x00" * int(SAMPLE_RATE * seconds)


def _adapter(primary, retry, *, aligner=None, spans=()):
    return OnnxCanarySplitASRAdapter(
        primary,
        word_aligner=aligner or WordAligner(),
        decoder_retry=DecoderRetry(asr=retry, speech_segmenter=FixedSpeechSegmenter(list(spans))),
    )


async def _words(adapter, seconds=10.0) -> list[str]:
    return [t.text.strip() for t in await adapter.transcribe_pcm(_pcm(seconds), language="es")]


async def test_a_clean_fp32_window_is_not_retried():
    retry = TextAsr("int8")
    adapter = _adapter(TextAsr("hola mundo"), retry, spans=[(0, SAMPLE_RATE)])

    assert await _words(adapter) == ["hola", "mundo"]
    assert retry.calls == 0
    assert adapter.decoder_retries_total == {}


async def test_a_rejected_alignment_takes_the_int8_reading():
    adapter = _adapter(
        TextAsr("mal"), TextAsr("bien dicho"), aligner=WordAligner(rejected=("mal",))
    )

    assert await _words(adapter) == ["bien", "dicho"]
    assert adapter.decoder_retries_total == {"alignment": 1}
    assert adapter.alignment_fallbacks_total == 0


async def test_a_retry_that_also_fails_alignment_falls_back_to_spread_words():
    adapter = _adapter(
        TextAsr("mal"), TextAsr("peor aun"), aligner=WordAligner(rejected=("mal", "peor aun"))
    )

    tokens = await adapter.transcribe_pcm(_pcm(4.0), language="es")

    assert [(t.text, t.start, t.end) for t in tokens] == [(" peor", 0.0, 2.0), (" aun", 2.0, 4.0)]
    assert adapter.alignment_fallbacks_total == 1


async def test_a_word_loop_takes_the_int8_reading():
    adapter = _adapter(TextAsr("92. " * 8), TextAsr("noventa y dos"))

    assert await _words(adapter) == ["noventa", "y", "dos"]
    assert adapter.decoder_retries_total == {"loop": 1}


async def test_a_loop_keeps_fp32_when_the_int8_retry_fails_alignment():
    adapter = _adapter(TextAsr("si " * 6), TextAsr("x"), aligner=WordAligner(rejected=("x",)))

    assert await _words(adapter) == ["si"] * 6
    assert adapter.alignment_fallbacks_total == 0


async def test_uncovered_speech_takes_int8_when_it_aligns_more_words():
    # One fp32 word covers [0, 0.5) s; 8 s of speech follows it uncovered.
    adapter = _adapter(
        TextAsr("hola"),
        TextAsr("hola que tal"),
        spans=[(0, 9 * SAMPLE_RATE)],
    )

    assert await _words(adapter) == ["hola", "que", "tal"]
    assert adapter.decoder_retries_total == {"uncovered_speech": 1}


async def test_uncovered_speech_keeps_fp32_when_int8_aligns_fewer_words():
    adapter = _adapter(TextAsr("uno dos"), TextAsr("uno"), spans=[(0, 9 * SAMPLE_RATE)])

    assert await _words(adapter) == ["uno", "dos"]


async def test_less_than_five_seconds_of_uncovered_speech_is_not_retried():
    retry = TextAsr("int8")
    # The word covers [0, 0.8) s with its margin; 4.2 s of the span stays uncovered.
    adapter = _adapter(TextAsr("hola"), retry, spans=[(0, 5 * SAMPLE_RATE)])

    await _words(adapter)

    assert retry.calls == 0


@pytest.mark.parametrize(
    ("text", "loop"),
    [
        ("92. 92. 92. 92. 92. 92.", "92"),
        ("Güey, güey, güey, güey, güey, güey", "güey"),
        ("a b " * 6, "a b"),
        ("uno dos tres cuatro " * 6, "uno dos tres cuatro"),
    ],
)
def test_loops_of_one_to_four_words_are_found(text, loop):
    assert repeated_phrase(text) == loop


@pytest.mark.parametrize(
    "text",
    [
        "no no no no no",
        "uno dos tres cuatro cinco " * 6,
        "sí, sí, claro, sí, sí, sí, sí",
    ],
)
def test_valid_repetition_is_not_a_loop(text):
    assert repeated_phrase(text) is None


class RecordingSession:
    """A real ``InferenceSession`` that records its file, providers and runs."""

    def __init__(self, path, **kwargs) -> None:
        self.file = str(path).rsplit("/", 1)[-1]
        self.providers = list(kwargs.get("providers") or [])
        self.runs = 0
        self.session = _REAL_INFERENCE_SESSION(path, **kwargs)
        OPENED.append(self)

    def run(self, *args, **kwargs):
        self.runs += 1
        return self.session.run(*args, **kwargs)

    def run_with_iobinding(self, *args, **kwargs):
        self.runs += 1
        return self.session.run_with_iobinding(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.session, name)


class RejectFirstAligner:
    """Rejects the first ``rejections`` texts, then aligns word i to [i, i + 0.5) s."""

    def __init__(self, rejections: int = 0) -> None:
        self.rejections = rejections

    def align(self, audio, text):
        if self.rejections > 0:
            self.rejections -= 1
            raise ValueError("Canary CTC alignment did not match all transcript words")
        return WordAligner().align(audio, text)


_REAL_INFERENCE_SESSION = rt.InferenceSession
OPENED: list[RecordingSession] = []
_CUDA = ["CUDAExecutionProvider", "CPUExecutionProvider"]
_INT8_STEP = "decoder_step.dynamic_v1_quint8.onnx"


@pytest.fixture
def tiny():
    """The tiny split Canary graphs, which need ``onnx`` to write."""
    pytest.importorskip("onnx")
    import support.tiny_canary_split

    return support.tiny_canary_split


@pytest.fixture
def build(tiny, tmp_path, monkeypatch):
    """Build the adapter over the tiny split Canary graphs; return it and its sessions."""
    tiny.write_tiny_canary_split(tmp_path)
    shutil.copy(tmp_path / "decoder_step.onnx", tmp_path / _INT8_STEP)
    OPENED.clear()
    monkeypatch.setattr(rt, "InferenceSession", RecordingSession)

    def _build(rejections=0, **options):
        adapter = build_onnx_canary_split_adapter(
            str(tmp_path),
            decoder_quantization="dynamic_v1_quint8",
            word_aligner=RejectFirstAligner(rejections),
            speech_segmenter=FixedSpeechSegmenter([]),
            **options,
        )
        return adapter, {session.file: session for session in OPENED}

    return _build


async def test_cuda_opens_fp32_on_cuda_int8_on_cpu_and_the_other_graphs_once(build):
    build(providers=_CUDA)

    assert sorted((s.file, s.providers) for s in OPENED) == [
        (_INT8_STEP, ["CPUExecutionProvider"]),
        ("decoder_step.onnx", _CUDA),
        ("encoder-model.onnx", _CUDA),
        ("xattn_kv.onnx", _CUDA),
    ]


async def test_cuda_decodes_a_rejected_window_again_with_the_int8_session(build, tiny):
    adapter, sessions = build(rejections=1, providers=_CUDA)

    words = await _words(adapter, seconds=tiny.SHORT_WINDOW_SECONDS)

    assert words == list(tiny.SHORT_WORDS)
    assert sessions["decoder_step.onnx"].runs > 0
    assert sessions[_INT8_STEP].runs > 0
    assert adapter.decoder_retries_total == {"alignment": 1}


async def test_cuda_keeps_a_clean_fp32_window_off_the_int8_session(build, tiny):
    adapter, sessions = build(providers=_CUDA)

    assert await _words(adapter, seconds=tiny.SHORT_WINDOW_SECONDS) == list(tiny.SHORT_WORDS)
    assert sessions[_INT8_STEP].runs == 0


@pytest.mark.parametrize(
    "options",
    [{"providers": _CUDA, "cuda_decoder_step": "quantized"}, {"device": "cpu"}],
    ids=["cuda-quantized", "cpu"],
)
async def test_only_int8_is_loaded_and_a_rejected_window_is_not_retried(build, tiny, options):
    adapter, sessions = build(rejections=1, **options)

    await _words(adapter, seconds=tiny.SHORT_WINDOW_SECONDS)

    assert [name for name in sessions if "decoder_step" in name] == [_INT8_STEP]
    assert adapter.decoder_retries_total == {}
    assert adapter.alignment_fallbacks_total == 1
