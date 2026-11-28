"""Speech Segmentation inside the ASR Adapter stack that ``build_asr_adapter_stack`` builds.

The backend adapter and the Silero builder are replaced with in-memory ones, so
no model loads.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
from starlette.testclient import TestClient

from coro.app import create_app
from coro.backends.asr import factory as asr_factory
from coro.backends.asr import silero_segmenter
from coro.backends.asr.factory import LazyASRAdapter, build_asr_adapter_stack
from coro.backends.asr.lazy_adapter import LazyBatchASRAdapter
from coro.backends.asr.speech_segmentation import SpeechSegmentationASRAdapter
from coro.cache.adapter import CachingASRAdapter
from coro.core.models import TranscriptToken
from coro.settings import ServerSettings
from coro.settings.selection import TUNED_SILERO_PARAMETERS, SileroParameters
from support.adapters import RecordingASR
from support.speech_segmenter import FixedSpeechSegmenter

PCM = b"\x00\x00" * 16000
WHISPER_WITH_SEGMENTATION = {
    "model_asr": "whisper-large-v3-turbo",
    "asr_speech_segmentation": "enabled",
}


class CanaryLikeASR(RecordingASR):
    """A RecordingASR that, like Canary, resolves a language to its base subtag."""

    honours_prompt = False
    fallback_language = "es"

    def resolve_language(self, language: str | None) -> str:
        return (language or self.fallback_language).split("-")[0]


@pytest.fixture
def segmenters(monkeypatch) -> list[tuple[str, SileroParameters, FixedSpeechSegmenter]]:
    """Serve the Silero builder in-memory Speech Segmenters, keeping how each was built."""
    built: list[tuple[str, SileroParameters, FixedSpeechSegmenter]] = []

    def build(device: str = "auto", *, parameters: SileroParameters) -> FixedSpeechSegmenter:
        segmenter = FixedSpeechSegmenter([(0, 8000)])
        built.append((device, parameters, segmenter))
        return segmenter

    monkeypatch.setattr(silero_segmenter, "build_silero_speech_segmenter", build)
    return built


@pytest.fixture
def backend(monkeypatch) -> list[dict]:
    """Serve the ASR Backend Adapter Factory a RecordingASR, keeping its options."""
    builds: list[dict] = []

    def build(settings, **options):
        builds.append({"adapter": RecordingASR(), **options})
        return builds[-1]["adapter"]

    monkeypatch.setattr(asr_factory, "build_asr_adapter", build)
    return builds


def _settings(tmp_path, **overrides) -> ServerSettings:
    return ServerSettings(_env_file=None, asr_cache_dir=str(tmp_path / "cache"), **overrides)


def test_the_stack_is_cache_then_speech_segmentation_then_lazy_then_backend(
    tmp_path, segmenters, backend, undetectable_filesystem
):
    settings = _settings(tmp_path, asr_cache="enabled", **WHISPER_WITH_SEGMENTATION)

    stack = build_asr_adapter_stack(settings, lazy=True)

    assert isinstance(stack, CachingASRAdapter)
    assert isinstance(stack.inner, SpeechSegmentationASRAdapter)
    assert isinstance(stack.inner.inner, LazyASRAdapter)


def test_silero_runs_on_cpu_with_the_configured_threshold(tmp_path, segmenters, backend):
    settings = _settings(
        tmp_path,
        asr_device="cuda",
        asr_speech_segmentation_threshold=0.3,
        **WHISPER_WITH_SEGMENTATION,
    )

    build_asr_adapter_stack(settings)

    expected = replace(TUNED_SILERO_PARAMETERS, threshold=0.3)
    assert [(device, parameters) for device, parameters, _ in segmenters] == [("cpu", expected)]


def test_the_backend_builder_gets_the_same_speech_segmenter(tmp_path, segmenters, backend):
    build_asr_adapter_stack(
        _settings(tmp_path, model_asr="canary-1b-v2", asr_speech_segmentation="enabled")
    )

    (build,) = backend
    assert build["speech_segmenter"] is segmenters[0][2]


@pytest.mark.parametrize(
    "overrides",
    [
        {"model_asr": "whisper-large-v3"},
        {"model_asr": "parakeet-tdt-0.6b-v3", "asr_speech_segmentation": "disabled"},
    ],
)
def test_no_wrapper_when_disabled(tmp_path, segmenters, backend, overrides):
    stack = build_asr_adapter_stack(_settings(tmp_path, **overrides))

    assert not isinstance(stack, SpeechSegmentationASRAdapter)
    assert segmenters == []
    assert "speech_segmenter" not in backend[0]


@pytest.mark.parametrize(
    "overrides",
    [
        {"model_asr": "parakeet-tdt-0.6b-v3"},
        {"backend_asr": "onnx-asr", "model_asr": "m", "asr_onnx_vad": "enabled"},
    ],
)
def test_parakeet_and_the_onnx_vad_alias_get_the_speech_segmentation_wrapper(
    tmp_path, segmenters, backend, overrides
):
    stack = build_asr_adapter_stack(_settings(tmp_path, **overrides))

    assert isinstance(stack, SpeechSegmentationASRAdapter)
    assert [(device, parameters) for device, parameters, _ in segmenters] == [
        ("cpu", TUNED_SILERO_PARAMETERS)
    ]


@pytest.mark.parametrize(
    ("model_asr", "decodes_batch"),
    [("parakeet-tdt-0.6b-v3", True), ("canary-1b-v2", True), ("whisper-large-v3-turbo", False)],
)
def test_the_lazy_adapter_offers_batch_decoding_only_for_batch_providers(
    tmp_path, segmenters, backend, model_asr, decodes_batch
):
    settings = _settings(tmp_path, model_asr=model_asr, asr_speech_segmentation="enabled")

    stack = build_asr_adapter_stack(settings, lazy=True)

    assert isinstance(stack, SpeechSegmentationASRAdapter)
    assert isinstance(stack.inner, LazyASRAdapter)
    assert hasattr(stack.inner, "transcribe_pcm_batch") is decodes_batch
    assert backend == []


@pytest.mark.asyncio
async def test_the_lazy_adapter_forwards_a_batch_to_the_backend_it_builds():
    built: list[BatchRecordingASR] = []

    def build() -> BatchRecordingASR:
        built.append(BatchRecordingASR())
        return built[-1]

    lazy = LazyBatchASRAdapter(build, honours_prompt=False)

    result = await lazy.transcribe_pcm_batch([PCM, PCM[:100]], language="es")

    assert [len(tokens) for tokens in result] == [1, 1]
    assert [batch for asr in built for batch in asr.batches] == [[16000, 50]]


@pytest.mark.asyncio
async def test_the_lazy_batch_adapter_rejects_a_backend_without_batch_decoding():
    lazy = LazyBatchASRAdapter(RecordingASR, honours_prompt=False)

    with pytest.raises(TypeError, match="transcribe_pcm_batch"):
        await lazy.transcribe_pcm_batch([PCM])


class BatchRecordingASR(RecordingASR):
    """A RecordingASR that also decodes batches, keeping each batch's clip sizes."""

    def __init__(self) -> None:
        super().__init__([TranscriptToken(start=0.0, end=0.1, text=" hola")])
        self.batches: list[list[int]] = []

    async def transcribe_pcm_batch(self, pcms, *, language=None, prompt=None):
        self.batches.append([len(pcm) // 2 for pcm in pcms])
        return [list(self.tokens) for _ in pcms]


@pytest.mark.asyncio
async def test_a_cached_window_loads_neither_the_model_nor_the_speech_segmenter(
    tmp_path, segmenters, backend, undetectable_filesystem
):
    settings = _settings(tmp_path, asr_cache="enabled", **WHISPER_WITH_SEGMENTATION)
    await build_asr_adapter_stack(settings, lazy=True).transcribe_pcm(PCM)
    builds_after_cold_run = (len(backend), len(segmenters))

    await build_asr_adapter_stack(settings, lazy=True).transcribe_pcm(PCM)

    assert builds_after_cold_run == (1, 1)
    assert (len(backend), len(segmenters)) == (1, 1)


@pytest.mark.asyncio
async def test_canary_cache_keys_treat_a_locale_and_its_base_language_as_one(
    tmp_path, segmenters, monkeypatch, undetectable_filesystem
):
    inner = CanaryLikeASR([TranscriptToken(start=0.0, end=0.1, text=" hola")])
    monkeypatch.setattr(asr_factory, "build_asr_adapter", lambda settings, **options: inner)
    settings = _settings(
        tmp_path, asr_cache="enabled", model_asr="canary-1b-v2", asr_speech_segmentation="enabled"
    )
    stack = build_asr_adapter_stack(settings)

    await stack.transcribe_pcm(PCM, language="es-US")
    await stack.transcribe_pcm(PCM, language="es")
    await stack.transcribe_pcm(PCM)

    assert inner.languages == ["es"]


def test_server_warmup_reaches_the_speech_segmenter_on_every_start(
    tmp_path, segmenters, backend, undetectable_filesystem
):
    settings = _settings(
        tmp_path, asr_cache="enabled", warmup="enabled", **WHISPER_WITH_SEGMENTATION
    )

    readiness = []
    for _ in range(2):
        with TestClient(create_app(settings)) as client:
            readiness.append(client.get("/health").json()["warmup_ready"])

    assert readiness == [True, True]
    assert [bool(segmenter.calls) for _, _, segmenter in segmenters] == [True, True]
    assert {size for build in backend for size in build["adapter"].window_sizes} == {16000}
