"""In-memory ASR Adapters that record the calls the ASR window cache forwards to them."""

from __future__ import annotations

from coro.core.models import TranscriptToken


class CallRecordingASR:
    """Inner ASR Adapter that records every call it receives."""

    honours_prompt = False

    def __init__(self) -> None:
        self.calls: list[tuple[bytes, str | None, str | None]] = []

    async def transcribe_pcm(self, pcm, *, language=None, prompt=None):
        self.calls.append((pcm, language, prompt))
        return [
            TranscriptToken(start=0.0, end=1.0, text=f" call{len(self.calls)}", probability=0.5)
        ]


class CallRecordingASRWithFallback(CallRecordingASR):
    """A base-subtag-resolving backend (like onnx-canary-split): publishes
    ``fallback_language``, which the cache key derivation uses to collapse a
    locale to its base subtag and an absent language to the fallback."""

    def __init__(self, *, fallback_language: str = "en") -> None:
        super().__init__()
        self.fallback_language = fallback_language


class DetectingASR(CallRecordingASRWithFallback):
    """A canary-like fake exposing ``detect_language``, scripted per call."""

    def __init__(self, *, detection: str | None, fallback_language: str = "en") -> None:
        super().__init__(fallback_language=fallback_language)
        self._detection = detection
        self.detect_calls = 0

    async def detect_language(self, pcm: bytes) -> str | None:
        self.detect_calls += 1
        return self._detection
