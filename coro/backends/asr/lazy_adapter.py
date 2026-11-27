"""Deferred construction of the backend ASR Adapter."""

from __future__ import annotations

from typing import TYPE_CHECKING

from coro.core.protocols import BatchASRAdapter

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from coro.core.models import TranscriptToken
    from coro.core.protocols import ASRAdapter


class LazyASRAdapter:
    """An ASR Adapter that builds the real one on first inference.

    Loading a model costs seconds and hundreds of megabytes, and a fully-cached
    run needs neither: every window is answered from disk. Deferring construction
    is what makes such a run genuinely fast rather than merely inference-free.

    Server startup keeps eager construction so Server Warmup and readiness
    semantics are unchanged; this is for the offline command.
    """

    def __init__(
        self,
        build: Callable[[], ASRAdapter],
        *,
        honours_prompt: bool,
        detects_language: bool = False,
    ) -> None:
        """Defer adapter construction.

        Args:
            build: Zero-argument builder returning the real ASR Adapter.
            honours_prompt: The provider's declared prompt capability, known
                without building, so a cache fingerprint can be derived first.
            detects_language: The provider's declared auto-LID capability,
                known without building (see ``PROVIDER_DETECTS_LANGUAGE``)
                -- without it, :meth:`detect_language` would force-load the
                model on every request without an explicit language, for
                every provider, defeating laziness for the common case.

        """
        self._build = build
        self._adapter: ASRAdapter | None = None
        self.honours_prompt = honours_prompt
        self._detects_language = detects_language

    @property
    def loaded(self) -> bool:
        """Whether the real adapter has been constructed."""
        return self._adapter is not None

    def resolve(self) -> ASRAdapter:
        """Return the real adapter, constructing it on first call."""
        if self._adapter is None:
            self._adapter = self._build()
        return self._adapter

    async def transcribe_pcm(
        self,
        pcm: bytes,
        *,
        language: str | None = None,
        prompt: str | None = None,
    ) -> list[TranscriptToken]:
        """Build the adapter if needed, then transcribe through it."""
        return await self.resolve().transcribe_pcm(pcm, language=language, prompt=prompt)

    async def detect_language(self, pcm: bytes) -> str | None:
        """Resolve the adapter and forward, but only for a provider with auto-LID.

        Without ``detects_language`` gating this, EVERY lazily-wrapped
        request without an explicit language would force-load the model on
        window 1 just to learn it has no ``detect_language`` -- defeating
        laziness's whole point (a fully-cached run must load nothing) for
        every provider, not just auto-LID-capable ones. When it *is*
        capable, the same lazy load ``transcribe_pcm`` would have paid on a
        cache miss simply happens one call earlier.
        """
        if not self._detects_language:
            return None
        detect = getattr(self.resolve(), "detect_language", None)
        if detect is None:
            return None
        return await detect(pcm)


class LazyBatchASRAdapter(LazyASRAdapter):
    """A :class:`LazyASRAdapter` for a provider in ``PROVIDER_DECODES_BATCH``.

    It has ``transcribe_pcm_batch`` before the model loads, so Speech
    Segmentation can choose batch decoding without building the adapter.
    """

    async def transcribe_pcm_batch(
        self,
        pcms: Sequence[bytes],
        *,
        language: str | None = None,
        prompt: str | None = None,
    ) -> list[list[TranscriptToken]]:
        """Build the adapter if needed, then decode the batch through it.

        Raises:
            TypeError: If the built adapter has no ``transcribe_pcm_batch``,
                which means ``PROVIDER_DECODES_BATCH`` is wrong.

        """
        adapter = self.resolve()
        if not isinstance(adapter, BatchASRAdapter):
            msg = f"{type(adapter).__name__} does not implement transcribe_pcm_batch"
            raise TypeError(msg)
        return await adapter.transcribe_pcm_batch(pcms, language=language, prompt=prompt)
