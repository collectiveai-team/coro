"""The split Canary decode loop gives the same words with and without I/O binding.

Production binds only decoder steps on CUDA. These tests add the CPU
execution provider to ``BINDING_DEVICES`` so the bound path runs on CPU
OrtValues, and drive the adapter over the tiny graphs of
``support.tiny_canary_split``.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

pytest.importorskip("onnx")

from support.tiny_canary_split import (
    LONG_WORDS,
    SHORT_WINDOW_SECONDS,
    SHORT_WORDS,
    write_tiny_canary_split,
)

from coro.backends.asr import onnx_canary_split_iobinding
from coro.backends.asr.onnx_canary_split import build_onnx_canary_split_adapter
from coro.backends.asr.onnx_canary_split_iobinding import Device, binding_device
from coro.core.models import TranscriptToken

_SAMPLE_RATE = 16_000


class WordAligner:
    """Aligns word i to [i, i + 0.5) s."""

    def align(self, audio, text):
        return [
            TranscriptToken(start=float(i), end=i + 0.5, text=word)
            for i, word in enumerate(text.split())
        ]


def _pcm(seconds: float) -> bytes:
    return b"\x10\x00" * int(_SAMPLE_RATE * seconds)


def _words(tokens: list[TranscriptToken]) -> tuple[str, ...]:
    return tuple(token.text for token in tokens)


@pytest.fixture
def bind_on_cpu(monkeypatch):
    monkeypatch.setitem(onnx_canary_split_iobinding.BINDING_DEVICES, "CPUExecutionProvider", "cpu")


@pytest.fixture
def adapter(tmp_path):
    return build_onnx_canary_split_adapter(
        str(write_tiny_canary_split(tmp_path)),
        device="cpu",
        word_aligner=WordAligner(),
        max_concurrency=8,
        max_queue_depth=64,
    )


async def _transcribe_short_and_long(adapter) -> tuple[tuple[str, ...], tuple[str, ...]]:
    short = await adapter.transcribe_pcm(_pcm(SHORT_WINDOW_SECONDS), language="es")
    long = await adapter.transcribe_pcm(_pcm(3.0), language="en")
    return _words(short), _words(long)


async def test_the_plain_path_decodes_each_window_to_its_words(adapter):
    assert await _transcribe_short_and_long(adapter) == (SHORT_WORDS, LONG_WORDS)


@pytest.mark.usefixtures("bind_on_cpu")
async def test_the_bound_path_decodes_the_same_words_as_the_plain_path(adapter):
    assert await _transcribe_short_and_long(adapter) == (SHORT_WORDS, LONG_WORDS)


@pytest.mark.usefixtures("bind_on_cpu")
async def test_concurrent_bound_windows_do_not_share_decoder_state(adapter):
    windows = [_pcm(SHORT_WINDOW_SECONDS), _pcm(3.0)] * 32

    results = await asyncio.gather(
        *(adapter.transcribe_pcm(window, language="es") for window in windows)
    )

    assert [_words(tokens) for tokens in results] == [SHORT_WORDS, LONG_WORDS] * 32


@pytest.mark.parametrize("bound", [False, True])
async def test_language_detection_reads_the_second_decoder_step(adapter, monkeypatch, bound):
    if bound:
        monkeypatch.setitem(
            onnx_canary_split_iobinding.BINDING_DEVICES, "CPUExecutionProvider", "cpu"
        )

    detected = [
        await adapter.detect_language(_pcm(SHORT_WINDOW_SECONDS)),
        await adapter.detect_language(_pcm(3.0)),
    ]

    assert detected == ["es", "en"]


def _session(provider: str, options: dict[str, str] | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        get_providers=lambda: [provider, "CPUExecutionProvider"],
        get_provider_options=lambda: {provider: options or {}},
    )


def test_a_cuda_decoder_step_binds_on_its_cuda_device():
    assert binding_device(_session("CUDAExecutionProvider", {"device_id": "1"})) == Device(
        "cuda", 1
    )


def test_a_cpu_decoder_step_keeps_plain_run():
    """The CPU default and the INT8 retry decoder step both run on CPU."""
    assert binding_device(_session("CPUExecutionProvider")) is None
