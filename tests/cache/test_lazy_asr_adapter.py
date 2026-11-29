"""The ASR Adapter is built only when a window misses the ASR window cache.

A fully cached re-run skips the model load, not just inference, so the
assertions are on whether the deferred builder ran.
"""

# botica: ignore-file[test-through-interface] -- the assertions read the builds of the in-memory
# builder this file defines and the public LazyASRAdapter.loaded property

from __future__ import annotations

import pytest

from coro.backends.asr.factory import LazyASRAdapter
from coro.cache.adapter import CachingASRAdapter
from coro.cache.store import ASRCacheStore
from support.cache_adapters import CallRecordingASR, DetectingASR

_PCM_A = b"\x01\x02" * 800
_PCM_B = b"\x03\x04" * 800


@pytest.fixture
def store(tmp_path):
    with ASRCacheStore(str(tmp_path / "cache"), max_bytes=0, ttl_seconds=0.0) as opened:
        yield opened


def _cached(inner, store):
    return CachingASRAdapter(inner, store=store, fingerprint="fp", honours_prompt=None)


# MARK: Deferred Construction
@pytest.mark.asyncio
async def test_a_fully_cached_run_never_builds_the_adapter(store):
    """The point of a cached re-run is skipping the model load, not just inference."""
    built: list[CallRecordingASR] = []

    def _build() -> CallRecordingASR:
        built.append(CallRecordingASR())
        return built[-1]

    # First run populates the cache, so it must build the adapter.
    await _cached(LazyASRAdapter(_build, honours_prompt=False), store).transcribe_pcm(_PCM_A)
    builds_after_cold_run = len(built)

    lazy = LazyASRAdapter(_build, honours_prompt=False)
    await _cached(lazy, store).transcribe_pcm(_PCM_A)

    assert lazy.loaded is False
    assert (builds_after_cold_run, len(built)) == (1, 1)


@pytest.mark.asyncio
async def test_a_missing_window_builds_the_adapter(store):
    lazy = LazyASRAdapter(CallRecordingASR, honours_prompt=False)
    await _cached(lazy, store).transcribe_pcm(_PCM_A)
    assert lazy.loaded is True


@pytest.mark.asyncio
async def test_the_adapter_is_built_only_once(store):
    built: list[CallRecordingASR] = []

    def _build() -> CallRecordingASR:
        built.append(CallRecordingASR())
        return built[-1]

    lazy = LazyASRAdapter(_build, honours_prompt=False)
    await lazy.transcribe_pcm(_PCM_A)
    await lazy.transcribe_pcm(_PCM_B)

    assert len(built) == 1


# MARK: LazyASRAdapter.detect_language
@pytest.mark.asyncio
async def test_lazy_adapter_never_builds_for_a_provider_without_auto_lid():
    """detects_language=False (the default): a fully-cached run must load nothing.

    Without this gate, every request without an explicit language would
    force-load the model just to learn it has no detect_language -- for
    every provider, not just auto-LID-capable ones.
    """
    built: list[CallRecordingASR] = []

    def _build() -> CallRecordingASR:
        built.append(CallRecordingASR())
        return built[-1]

    lazy = LazyASRAdapter(_build, honours_prompt=False)  # detects_language defaults False

    assert await lazy.detect_language(_PCM_A) is None
    assert lazy.loaded is False
    assert built == []


@pytest.mark.asyncio
async def test_lazy_adapter_forwards_detection_when_the_provider_has_it():
    lazy = LazyASRAdapter(
        lambda: DetectingASR(detection="es"),
        honours_prompt=False,
        detects_language=True,
    )

    detected = await lazy.detect_language(_PCM_A)

    assert detected == "es"
    assert lazy.loaded is True


@pytest.mark.asyncio
async def test_lazy_adapter_detects_language_only_builds_once():
    built: list[DetectingASR] = []

    def _build() -> DetectingASR:
        built.append(DetectingASR(detection="es"))
        return built[-1]

    lazy = LazyASRAdapter(_build, honours_prompt=False, detects_language=True)
    await lazy.detect_language(_PCM_A)
    await lazy.detect_language(_PCM_B)

    assert len(built) == 1
