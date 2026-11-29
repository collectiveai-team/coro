"""The ASR Adapter stack for one request that overrides VAD Segmentation.

The shared stack (ASR Window Cache, VAD Segmentation, backend adapter) serves
every request with the server's VAD Segmentation options. A request with other
options gets a stack of its own over the same backend adapter and the same
Silero model, so the shared stack never changes. Its ASR Window Cache shares
the store under a fingerprint that records the request's options.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from coro.backends.asr.vad_segmentation import (
    VadSegmentationASRAdapter,
    lazy_silero_speech_segmenter,
)
from coro.settings.vad_segmentation import VadSegmentationOptions

if TYPE_CHECKING:
    from coro.cache.adapter import CachingASRAdapter
    from coro.core.protocols import ASRAdapter, SpeechSegmenter
    from coro.settings import ServerSettings


class VadRequestStack:
    """Builds the ASR Adapter that serves a request with given VAD Segmentation options."""

    def __init__(
        self,
        settings: ServerSettings,
        *,
        shared: ASRAdapter,
        backend: ASRAdapter,
        speech_segmenter: SpeechSegmenter,
        cache: CachingASRAdapter | None,
    ) -> None:
        """Keep the parts of the shared stack that a request's stack reuses.

        Args:
            settings: Server Startup Selection.
            shared: The shared ASR Adapter stack.
            backend: The adapter beneath VAD Segmentation in the shared stack.
            speech_segmenter: The Speech Segmenter whose model every stack shares.
            cache: The shared ASR Window Cache, or ``None`` when it is off.

        """
        self._settings = settings
        self._shared = shared
        self._backend = backend
        self._speech_segmenter = speech_segmenter
        self._cache = cache
        self.server_options = VadSegmentationOptions.from_settings(settings)

    @property
    def shared(self) -> ASRAdapter:
        """The shared ASR Adapter stack."""
        return self._shared

    @classmethod
    def from_stack(cls, settings: ServerSettings, shared: ASRAdapter) -> VadRequestStack:
        """Take the parts of the stack that ``build_asr_adapter_stack`` built.

        When the server runs without VAD Segmentation, the Speech Segmenter is
        a lazy one, so Silero loads on the first request that enables it.
        """
        from coro.cache.adapter import CachingASRAdapter

        cache = shared if isinstance(shared, CachingASRAdapter) else None
        below = shared if cache is None else cache.inner
        if isinstance(below, VadSegmentationASRAdapter):
            backend, segmenter = below.inner, below.speech_segmenter
        else:
            backend, segmenter = below, lazy_silero_speech_segmenter(settings)
        return cls(
            settings, shared=shared, backend=backend, speech_segmenter=segmenter, cache=cache
        )

    def adapter_for(self, options: VadSegmentationOptions) -> ASRAdapter:
        """Return the shared stack, or a new one when ``options`` change the tokens."""
        if options.same_output_as(self.server_options):
            return self._shared
        adapter = self._backend
        if options.enabled:
            adapter = VadSegmentationASRAdapter(
                adapter, speech_segmenter=self._speech_segmenter.with_threshold(options.threshold)
            )
        if self._cache is None:
            return adapter
        from coro.cache.fingerprint import window_cache_fingerprint

        fingerprint = window_cache_fingerprint(
            self._settings, honours_prompt=self._cache.honours_prompt, vad=options
        )
        return self._cache.with_inner(adapter, fingerprint=fingerprint)
