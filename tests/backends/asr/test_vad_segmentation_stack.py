"""VAD Segmentation inside the ASR Adapter stack that ``build_asr_adapter_stack`` builds.

The backend adapter and the Silero builder are replaced with in-memory ones, so
no model loads.
"""

# botica: ignore-file[test-through-interface] -- the assertions read the in-memory fakes
# that the builders return

from __future__ import annotations

from dataclasses import replace

import pytest
from starlette.testclient import TestClient

from coro.app import create_app
from coro.backends.asr import factory as asr_factory
from coro.backends.asr import silero_segmenter
from coro.backends.asr.factory import build_asr_adapter_stack
from coro.backends.asr.lazy_adapter import LazyBatchASRAdapter
from coro.core.models import TranscriptToken
from coro.settings import ServerSettings
from coro.settings.selection import TUNED_SILERO_PARAMETERS, SileroParameters
from support.adapters import RecordingASR
from support.speech_segmenter import FixedSpeechSegmenter

PCM = b"\x00\x00" * 16000
SPAN_BYTES = 8000 * 2
WHISPER_WITH_SEGMENTATION = {
    "model_asr": "whisper-large-v3-turbo",
    "asr_vad": "enabled",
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


def _serve_backend(monkeypatch, adapter_class) -> list[dict]:
    builds: list[dict] = []

    def build(settings, **options):
        builds.append({"adapter": adapter_class(), **options})
        return builds[-1]["adapter"]

    monkeypatch.setattr(asr_factory, "build_asr_adapter", build)
    return builds


@pytest.fixture
def backend(monkeypatch) -> list[dict]:
    """Serve the ASR Backend Adapter Factory a RecordingASR, keeping its options."""
    return _serve_backend(monkeypatch, RecordingASR)


@pytest.fixture
def batch_backend(monkeypatch) -> list[dict]:
    """Serve the ASR Backend Adapter Factory a BatchRecordingASR, keeping its options."""
    return _serve_backend(monkeypatch, lambda: BatchRecordingASR())


def _settings(tmp_path, **overrides) -> ServerSettings:
    return ServerSettings(_env_file=None, asr_cache_dir=str(tmp_path / "cache"), **overrides)


@pytest.mark.asyncio
async def test_a_lazy_stack_builds_on_the_first_window_and_decodes_only_its_speech(
    tmp_path, segmenters, backend, undetectable_filesystem
):
    settings = _settings(tmp_path, asr_cache="enabled", **WHISPER_WITH_SEGMENTATION)

    stack = build_asr_adapter_stack(settings, lazy=True)
    built_before_the_first_window = (len(backend), len(segmenters))
    await stack.transcribe_pcm(PCM)

    assert built_before_the_first_window == (0, 0)
    assert backend[0]["adapter"].window_sizes == [SPAN_BYTES]


def test_silero_runs_on_cpu_with_the_configured_threshold(tmp_path, segmenters, backend):
    settings = _settings(
        tmp_path,
        asr_device="cuda",
        asr_vad_threshold=0.3,
        **WHISPER_WITH_SEGMENTATION,
    )

    build_asr_adapter_stack(settings)

    expected = replace(TUNED_SILERO_PARAMETERS, threshold=0.3)
    assert [(device, parameters) for device, parameters, _ in segmenters] == [("cpu", expected)]


def test_the_backend_builder_gets_the_same_speech_segmenter(tmp_path, segmenters, backend):
    build_asr_adapter_stack(_settings(tmp_path, model_asr="canary-1b-v2", asr_vad="enabled"))

    (build,) = backend
    assert build["speech_segmenter"] is segmenters[0][2]


@pytest.mark.parametrize(
    "overrides",
    [
        {"model_asr": "whisper-large-v3"},
        {"model_asr": "parakeet-tdt-0.6b-v3", "asr_vad": "disabled"},
    ],
)
@pytest.mark.asyncio
async def test_the_backend_gets_the_whole_window_when_disabled(
    tmp_path, segmenters, backend, overrides
):
    await build_asr_adapter_stack(_settings(tmp_path, **overrides)).transcribe_pcm(PCM)

    assert segmenters == []
    assert "speech_segmenter" not in backend[0]
    assert backend[0]["adapter"].window_sizes == [len(PCM)]


@pytest.mark.parametrize(
    "overrides",
    [
        {"model_asr": "parakeet-tdt-0.6b-v3"},
        {"backend_asr": "onnx-asr", "model_asr": "m", "asr_onnx_vad": "enabled"},
    ],
)
@pytest.mark.asyncio
async def test_parakeet_and_the_onnx_vad_alias_decode_only_the_speech_spans(
    tmp_path, segmenters, backend, overrides
):
    await build_asr_adapter_stack(_settings(tmp_path, **overrides)).transcribe_pcm(PCM)

    assert [(device, parameters) for device, parameters, _ in segmenters] == [
        ("cpu", TUNED_SILERO_PARAMETERS)
    ]
    assert backend[0]["adapter"].window_sizes == [SPAN_BYTES]


@pytest.mark.parametrize(
    ("model_asr", "decodes_batch"),
    [("parakeet-tdt-0.6b-v3", True), ("canary-1b-v2", True), ("whisper-large-v3-turbo", False)],
)
@pytest.mark.asyncio
async def test_a_lazy_stack_decodes_speech_spans_in_batches_only_for_batch_providers(
    tmp_path, segmenters, batch_backend, model_asr, decodes_batch
):
    settings = _settings(tmp_path, model_asr=model_asr, asr_vad="enabled")

    await build_asr_adapter_stack(settings, lazy=True).transcribe_pcm(PCM)

    (build,) = batch_backend
    assert build["adapter"].batches == ([[8000]] if decodes_batch else [])
    assert build["adapter"].window_sizes == ([] if decodes_batch else [SPAN_BYTES])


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
    settings = _settings(tmp_path, asr_cache="enabled", model_asr="canary-1b-v2", asr_vad="enabled")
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
