"""Silero Speech Segmenter: the onnx-asr Silero VAD behind the Speech Segmenter port."""

from __future__ import annotations

import sys
import wave
from types import SimpleNamespace

import numpy as np
import onnxruntime as rt
import pytest

from coro.backends.asr.onnx_session import SPIN_DURATION_US
from coro.backends.asr.silero_segmenter import (
    MIN_INPUT_SAMPLES,
    SAMPLE_RATE,
    SileroSpeechSegmenter,
    build_silero_speech_segmenter,
    merge_speech_spans,
)
from coro.settings.selection import TUNED_SILERO_PARAMETERS, SileroParameters


class RecordingVad:
    """A stand-in for onnx-asr's Silero VAD that returns fixed sample spans."""

    def __init__(self, spans: list[tuple[int, int]]) -> None:
        self.spans = spans
        self.waveforms: list[np.ndarray] = []
        self.options: list[dict] = []

    def segment_batch(self, waveforms, waveforms_len, sample_rate, **kwargs):
        self.waveforms.append(waveforms)
        self.options.append(kwargs)
        yield iter(self.spans)


def _pcm(samples: np.ndarray) -> bytes:
    return samples.astype("<i2").tobytes()


def test_input_shorter_than_one_silero_frame_has_no_speech_spans():
    vad = RecordingVad([(0, 100)])
    segmenter = SileroSpeechSegmenter(vad)

    spans = segmenter.speech_spans(_pcm(np.ones(MIN_INPUT_SAMPLES - 1)))

    assert spans == []
    assert vad.waveforms == []


def test_returns_the_vad_spans_as_integer_sample_ranges():
    vad = RecordingVad([(np.int64(512), np.int64(4096)), (8000, 12000)])
    segmenter = SileroSpeechSegmenter(vad)

    spans = segmenter.speech_spans(_pcm(np.zeros(16_000)))

    assert spans == [(512, 4096), (8000, 12000)]
    assert {type(value) for span in spans for value in span} == {int}


def test_feeds_silero_one_normalised_float_waveform():
    vad = RecordingVad([])
    segmenter = SileroSpeechSegmenter(vad)

    segmenter.speech_spans(_pcm(np.array([16384, -32768] * 400)))

    (waveforms,) = vad.waveforms
    assert waveforms.shape == (1, 800)
    assert waveforms.dtype == np.float32
    np.testing.assert_array_equal(waveforms[0, :2], [0.5, -1.0])


def test_another_threshold_uses_the_same_silero_and_keeps_the_other_parameters():
    vad = RecordingVad([])
    segmenter = SileroSpeechSegmenter(vad, parameters=TUNED_SILERO_PARAMETERS)

    other = segmenter.with_threshold(0.6)
    other.speech_spans(_pcm(np.zeros(16_000)))
    segmenter.speech_spans(_pcm(np.zeros(16_000)))

    assert [options["threshold"] for options in vad.options] == [0.6, 0.35]
    assert other.parameters.speech_pad_ms == TUNED_SILERO_PARAMETERS.speech_pad_ms
    assert other.parameters.merge_gap_seconds == TUNED_SILERO_PARAMETERS.merge_gap_seconds


def test_defaults_to_the_onnx_asr_silero_options():
    vad = RecordingVad([])

    SileroSpeechSegmenter(vad).speech_spans(_pcm(np.zeros(16_000)))

    assert vad.options == [
        {
            "threshold": 0.5,
            "speech_pad_ms": 30.0,
            "max_speech_duration_s": 20.0,
            "min_speech_duration_ms": 250.0,
        }
    ]


def test_passes_the_tuned_options_to_silero():
    """A 300 ms pad raises the minimum speech so onnx-asr's bound is zero, not negative."""
    vad = RecordingVad([])

    SileroSpeechSegmenter(vad, parameters=TUNED_SILERO_PARAMETERS).speech_spans(
        _pcm(np.zeros(16_000))
    )

    assert vad.options == [
        {
            "threshold": 0.35,
            "speech_pad_ms": 300.0,
            "max_speech_duration_s": 28.0,
            "min_speech_duration_ms": 600.0,
        }
    ]


def test_merges_the_silero_spans_across_gaps_up_to_the_merge_gap():
    second = 16_000
    vad = RecordingVad([(0, second), (3 * second, 4 * second), (7 * second, 8 * second)])
    parameters = SileroParameters(
        threshold=0.5, speech_pad_ms=30.0, max_span_seconds=28.0, merge_gap_seconds=2.0
    )

    spans = SileroSpeechSegmenter(vad, parameters=parameters).speech_spans(
        _pcm(np.zeros(9 * second))
    )

    assert spans == [(0, 4 * second), (7 * second, 8 * second)]


def test_a_zero_merge_gap_keeps_the_silero_spans():
    vad = RecordingVad([(0, 1000), (1000, 2000), (3000, 4000)])

    spans = SileroSpeechSegmenter(vad).speech_spans(_pcm(np.zeros(16_000)))

    assert spans == [(0, 1000), (1000, 2000), (3000, 4000)]


# MARK: invalid Silero spans (#153, issue 13)
def test_drops_the_onnx_asr_sentinel_span():
    """onnx-asr 0.11.0 yields its -INF sentinel as a span when the pad exceeds 125 ms."""
    vad = RecordingVad([(0, -999_999_999_995_200), (4000, 12000)])

    spans = SileroSpeechSegmenter(vad, parameters=TUNED_SILERO_PARAMETERS).speech_spans(
        _pcm(np.zeros(16_000))
    )

    assert spans == [(4000, 12000)]


def test_drops_reversed_and_too_short_spans():
    vad = RecordingVad(
        [(5000, 4000), (6000, 6000 + MIN_INPUT_SAMPLES - 1), (8000, 8000 + MIN_INPUT_SAMPLES)]
    )

    spans = SileroSpeechSegmenter(vad).speech_spans(_pcm(np.zeros(16_000)))

    assert spans == [(8000, 8000 + MIN_INPUT_SAMPLES)]


def test_clips_spans_to_the_audio():
    vad = RecordingVad([(-300, 2000), (12000, 20_000), (16_000 - 100, 30_000)])

    spans = SileroSpeechSegmenter(vad).speech_spans(_pcm(np.zeros(16_000)))

    assert spans == [(0, 2000), (12000, 16_000)]


def test_an_invalid_span_does_not_join_a_merge():
    second = 16_000
    vad = RecordingVad([(0, -999_999_999_995_200), (second, 2 * second), (3 * second, 4 * second)])

    spans = SileroSpeechSegmenter(vad, parameters=TUNED_SILERO_PARAMETERS).speech_spans(
        _pcm(np.zeros(5 * second))
    )

    assert spans == [(second, 4 * second)]


# MARK: merge_speech_spans
def test_a_gap_equal_to_the_limit_merges():
    spans = merge_speech_spans([(0, 10), (30, 40)], max_gap_samples=20, max_span_samples=100)

    assert spans == [(0, 40)]


def test_a_gap_just_above_the_limit_does_not_merge():
    spans = merge_speech_spans([(0, 10), (31, 40)], max_gap_samples=20, max_span_samples=100)

    assert spans == [(0, 10), (31, 40)]


def test_a_merge_never_exceeds_the_maximum_span_length():
    spans = merge_speech_spans(
        [(0, 40), (50, 100), (110, 150), (160, 170)], max_gap_samples=20, max_span_samples=100
    )

    assert spans == [(0, 100), (110, 170)]
    assert all(end - start <= 100 for start, end in spans)


def test_merging_no_spans_returns_none():
    assert merge_speech_spans([], max_gap_samples=20, max_span_samples=100) == []


class FakeOnnxAsr:
    """An ``onnx_asr`` module stand-in that records its ``load_vad`` calls."""

    def __init__(self) -> None:
        self.calls: list[tuple[tuple, dict]] = []

    def load_vad(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return RecordingVad([])


@pytest.fixture
def fake_onnx_asr(monkeypatch):
    module = FakeOnnxAsr()
    monkeypatch.setitem(sys.modules, "onnx_asr", module)
    monkeypatch.setitem(sys.modules, "onnx_asr.vad", SimpleNamespace(BaseVad=RecordingVad))
    return module


def test_builder_loads_silero_with_tuned_options_and_device_providers(fake_onnx_asr):
    build_silero_speech_segmenter(device="cpu")

    ((args, kwargs),) = fake_onnx_asr.calls
    assert args == ("silero",)
    assert kwargs["providers"] == ["CPUExecutionProvider"]
    assert isinstance(kwargs["sess_options"], rt.SessionOptions)
    assert (
        kwargs["sess_options"].get_session_config_entry("session.intra_op.spin_duration_us")
        == SPIN_DURATION_US
    )


def test_builder_gives_the_segmenter_the_parameters(fake_onnx_asr):
    segmenter = build_silero_speech_segmenter(device="cpu", parameters=TUNED_SILERO_PARAMETERS)

    assert segmenter.parameters == TUNED_SILERO_PARAMETERS


class RecordingAsr:
    """An onnx-asr ASR stand-in that records nothing and returns empty text."""

    def recognize_batch(self, waveforms, waveforms_len, **kwargs):
        return [SimpleNamespace(text="", timestamps=None, tokens=None, logprobs=None)] * len(
            waveforms
        )


def _speech_with_pauses() -> np.ndarray:
    """Return ``jfk.wav`` twice, each copy after 2 s of silence."""
    from coro.bench.data import WARMUP_AUDIO_PATH

    with wave.open(str(WARMUP_AUDIO_PATH)) as handle:
        speech = np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2")
    silence = np.zeros(SAMPLE_RATE * 2, dtype="<i2")
    return np.concatenate([silence, speech, silence, speech])


def _with_vad_spans(vad, samples: np.ndarray) -> list[tuple[int, int]]:
    """Return the sample spans onnx-asr's ``with_vad`` path decodes."""
    waveform = samples.astype(np.float32) / 32768.0
    (segments,) = vad.recognize_batch(
        RecordingAsr(), waveform[None, :], np.array([len(waveform)]), SAMPLE_RATE, {}
    )
    return [
        (round(segment.start * SAMPLE_RATE), round(segment.end * SAMPLE_RATE))
        for segment in segments
    ]


@pytest.mark.real_model
def test_pure_silence_has_no_speech_spans_with_the_tuned_parameters():
    """The tuned 300 ms pad makes onnx-asr emit its sentinel span on silence."""
    segmenter = build_silero_speech_segmenter(device="cpu", parameters=TUNED_SILERO_PARAMETERS)

    assert segmenter.speech_spans(_pcm(np.zeros(60 * SAMPLE_RATE))) == []


@pytest.mark.real_model
def test_speech_spans_match_the_onnx_asr_vad_path():
    """The adapter returns the spans onnx-asr VAD's own ``with_vad`` path decodes."""
    import onnx_asr

    samples = _speech_with_pauses()
    vad = onnx_asr.load_vad("silero", providers=["CPUExecutionProvider"])

    spans = SileroSpeechSegmenter(vad).speech_spans(_pcm(samples))

    assert len(spans) > 1
    assert spans == _with_vad_spans(vad, samples)
