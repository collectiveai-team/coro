"""The caching decorator forwards to the model exactly when it must.

"Was the model called?" is the externally observable fact that matters here, so
every assertion is made against a fake inner adapter that records its calls,
rather than against cache internals like row layout or key strings.
"""

from __future__ import annotations

import pytest

from coro.backends.asr.factory import PROVIDER_HONOURS_PROMPT
from coro.backends.asr.vad_segmentation import VadSegmentationASRAdapter
from coro.cache.adapter import (
    CachingASRAdapter,
    adapter_honours_prompt,
    bypass_window_cache,
    unwrap_asr_adapter,
)
from coro.cache.store import ASRCacheStore
from support.cache_adapters import CallRecordingASR, CallRecordingASRWithFallback, DetectingASR
from support.speech_segmenter import FixedSpeechSegmenter

_PCM_A = b"\x01\x02" * 800
_PCM_B = b"\x03\x04" * 800


@pytest.fixture
def store(tmp_path):
    with ASRCacheStore(str(tmp_path / "cache"), max_bytes=0, ttl_seconds=0.0) as opened:
        yield opened


def _cached(inner, store, *, fingerprint: str = "fp", honours_prompt: bool | None = None):
    return CachingASRAdapter(
        inner, store=store, fingerprint=fingerprint, honours_prompt=honours_prompt
    )


# MARK: Forwarding
@pytest.mark.asyncio
async def test_a_repeated_window_is_not_forwarded(store):
    inner = CallRecordingASR()
    adapter = _cached(inner, store)

    first = await adapter.transcribe_pcm(_PCM_A, language="es")
    second = await adapter.transcribe_pcm(_PCM_A, language="es")

    assert len(inner.calls) == 1
    assert second == first


@pytest.mark.asyncio
async def test_a_different_window_is_forwarded(store):
    inner = CallRecordingASR()
    adapter = _cached(inner, store)

    await adapter.transcribe_pcm(_PCM_A)
    await adapter.transcribe_pcm(_PCM_B)

    assert len(inner.calls) == 2


@pytest.mark.asyncio
async def test_a_changed_language_is_forwarded(store):
    inner = CallRecordingASR()
    adapter = _cached(inner, store)

    await adapter.transcribe_pcm(_PCM_A, language="es")
    await adapter.transcribe_pcm(_PCM_A, language="en")

    assert len(inner.calls) == 2


@pytest.mark.asyncio
async def test_an_equivalent_language_spelling_is_not_forwarded(store):
    inner = CallRecordingASR()
    adapter = _cached(inner, store)

    await adapter.transcribe_pcm(_PCM_A, language="es")
    await adapter.transcribe_pcm(_PCM_A, language=" ES ")

    assert len(inner.calls) == 1


@pytest.mark.asyncio
async def test_a_locale_and_its_base_subtag_share_a_cache_entry_for_a_fallback_backend(store):
    """es-US and es hit the same window cache entry for a base-subtag-resolving backend."""
    inner = CallRecordingASRWithFallback()
    adapter = _cached(inner, store)

    await adapter.transcribe_pcm(_PCM_A, language="es-US")
    await adapter.transcribe_pcm(_PCM_A, language="es")

    assert len(inner.calls) == 1


@pytest.mark.asyncio
async def test_an_absent_language_shares_a_cache_entry_with_the_named_fallback(store):
    """No request language keys identically to explicitly naming the fallback."""
    inner = CallRecordingASRWithFallback(fallback_language="en")
    adapter = _cached(inner, store)

    await adapter.transcribe_pcm(_PCM_A, language=None)
    await adapter.transcribe_pcm(_PCM_A, language="en")

    assert len(inner.calls) == 1


@pytest.mark.asyncio
async def test_a_locale_is_not_collapsed_for_a_backend_without_a_fallback_language(store):
    """A backend that does not publish fallback_language keeps today's plain normalisation."""
    inner = CallRecordingASR()
    adapter = _cached(inner, store)

    await adapter.transcribe_pcm(_PCM_A, language="es-US")
    await adapter.transcribe_pcm(_PCM_A, language="es")

    assert len(inner.calls) == 2


@pytest.mark.asyncio
async def test_a_changed_fingerprint_is_forwarded(store):
    """An upgraded backend must never be served results the new build would not produce."""
    inner = CallRecordingASR()

    await _cached(inner, store, fingerprint="before").transcribe_pcm(_PCM_A)
    await _cached(inner, store, fingerprint="after").transcribe_pcm(_PCM_A)

    assert len(inner.calls) == 2


@pytest.mark.asyncio
async def test_a_separate_decorator_over_the_same_store_still_hits(store):
    """The cache is what survives the run, not the decorator instance."""
    first_inner = CallRecordingASR()
    second_inner = CallRecordingASR()

    await _cached(first_inner, store).transcribe_pcm(_PCM_A)
    await _cached(second_inner, store).transcribe_pcm(_PCM_A)

    assert second_inner.calls == []


# MARK: Prompt Capability
@pytest.mark.asyncio
async def test_a_prompt_difference_is_ignored_for_a_prompt_inert_backend(store):
    """The default backend cannot see the prompt, so it must not fragment its keys."""
    inner = CallRecordingASR()
    adapter = _cached(inner, store, honours_prompt=False)

    await adapter.transcribe_pcm(_PCM_A, prompt="earlier words")
    await adapter.transcribe_pcm(_PCM_A, prompt="completely different words")

    assert len(inner.calls) == 1


@pytest.mark.asyncio
async def test_a_prompt_difference_is_forwarded_for_a_prompt_honouring_backend(store):
    inner = CallRecordingASR()
    adapter = _cached(inner, store, honours_prompt=True)

    await adapter.transcribe_pcm(_PCM_A, prompt="earlier words")
    await adapter.transcribe_pcm(_PCM_A, prompt="completely different words")

    assert len(inner.calls) == 2


@pytest.mark.asyncio
async def test_the_prompt_still_reaches_a_prompt_honouring_backend(store):
    """Excluding the prompt from the key must never mean withholding it from the model."""
    inner = CallRecordingASR()
    adapter = _cached(inner, store, honours_prompt=False)

    await adapter.transcribe_pcm(_PCM_A, prompt="earlier words")

    assert inner.calls[0][2] == "earlier words"


def test_the_capability_defaults_to_the_wrapped_adapters_declaration(store):
    class _PromptHonouring(CallRecordingASR):
        honours_prompt = True

    assert _cached(_PromptHonouring(), store).honours_prompt is True
    assert _cached(CallRecordingASR(), store).honours_prompt is False


def test_an_undeclared_capability_is_read_pessimistically():
    """An unknown adapter costs hit rate rather than correctness."""
    assert adapter_honours_prompt(object()) is True


def test_every_provider_capability_matches_its_adapter_class():
    """The provider table and the adapter classes must not drift apart."""
    from coro.backends.asr.faster_whisper import FasterWhisperASRAdapter
    from coro.backends.asr.nemo import NemoASRAdapter
    from coro.backends.asr.onnx_asr import OnnxAsrASRAdapter
    from coro.backends.asr.onnx_canary_split import OnnxCanarySplitASRAdapter
    from coro.backends.asr.onnx_genai import OnnxGenaiASRAdapter
    from coro.backends.asr.onnx_parakeet_prompt import OnnxParakeetPromptASRAdapter

    declared = {
        "onnx-asr": OnnxAsrASRAdapter.honours_prompt,
        "onnx-genai": OnnxGenaiASRAdapter.honours_prompt,
        "nemo": NemoASRAdapter.honours_prompt,
        "onnx-parakeet-prompt": OnnxParakeetPromptASRAdapter.honours_prompt,
        "onnx-canary-split": OnnxCanarySplitASRAdapter.honours_prompt,
        "faster-whisper": FasterWhisperASRAdapter.honours_prompt,
    }
    assert declared == PROVIDER_HONOURS_PROMPT


def test_every_provider_auto_lid_capability_matches_its_adapter_class():
    """The auto-LID provider table and the adapter classes must not drift apart."""
    from coro.backends.asr.factory import PROVIDER_DETECTS_LANGUAGE
    from coro.backends.asr.faster_whisper import FasterWhisperASRAdapter
    from coro.backends.asr.nemo import NemoASRAdapter
    from coro.backends.asr.onnx_asr import OnnxAsrASRAdapter
    from coro.backends.asr.onnx_canary_split import OnnxCanarySplitASRAdapter
    from coro.backends.asr.onnx_genai import OnnxGenaiASRAdapter
    from coro.backends.asr.onnx_parakeet_prompt import OnnxParakeetPromptASRAdapter

    providers = {
        "onnx-asr": OnnxAsrASRAdapter,
        "onnx-genai": OnnxGenaiASRAdapter,
        "nemo": NemoASRAdapter,
        "onnx-parakeet-prompt": OnnxParakeetPromptASRAdapter,
        "onnx-canary-split": OnnxCanarySplitASRAdapter,
        "faster-whisper": FasterWhisperASRAdapter,
    }
    declared = {name: hasattr(cls, "detect_language") for name, cls in providers.items()}
    assert declared == {name: PROVIDER_DETECTS_LANGUAGE.get(name, False) for name in providers}


# MARK: Counters And Unwrapping
@pytest.mark.asyncio
async def test_hits_and_misses_are_counted(store):
    adapter = _cached(CallRecordingASR(), store)

    await adapter.transcribe_pcm(_PCM_A)
    await adapter.transcribe_pcm(_PCM_B)
    await adapter.transcribe_pcm(_PCM_A)

    assert (adapter.hits, adapter.misses) == (1, 2)


def test_unwrapping_reaches_the_real_adapter(store):
    inner = CallRecordingASR()
    assert unwrap_asr_adapter(_cached(inner, store)) is inner


def test_unwrapping_an_undecorated_adapter_returns_it_unchanged():
    inner = CallRecordingASR()
    assert unwrap_asr_adapter(inner) is inner


def test_unwrapping_follows_every_wrapper_down_to_the_backend_adapter(store):
    inner = CallRecordingASR()
    segmented = VadSegmentationASRAdapter(inner, speech_segmenter=FixedSpeechSegmenter([]))

    assert unwrap_asr_adapter(_cached(segmented, store)) is inner


def test_bypassing_the_window_cache_keeps_vad_segmentation(store):
    segmented = VadSegmentationASRAdapter(
        CallRecordingASR(), speech_segmenter=FixedSpeechSegmenter([])
    )

    assert bypass_window_cache(_cached(segmented, store)) is segmented
    assert bypass_window_cache(segmented) is segmented


# MARK: Auto-LID passthrough (ticket 05)
@pytest.mark.asyncio
async def test_detect_language_forwards_to_the_wrapped_adapter(store):
    inner = DetectingASR(detection="es")
    adapter = _cached(inner, store)

    detected = await adapter.detect_language(_PCM_A)

    assert detected == "es"
    assert inner.detect_calls == 1


@pytest.mark.asyncio
async def test_detect_language_is_none_for_a_backend_without_auto_lid(store):
    inner = CallRecordingASR()  # no detect_language attribute
    adapter = _cached(inner, store)

    assert await adapter.detect_language(_PCM_A) is None
