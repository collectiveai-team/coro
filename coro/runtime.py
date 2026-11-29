"""App-scoped RuntimeState.

Contains settings, ASR adapter, optional diarization adapter, and
backend-owned resources such as locks. All state is explicit and
test-injectable — no module-level globals.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from coro.backends.asr.vad_request_stack import VadRequestStack
    from coro.core.protocols import (
        ASRAdapter,
        DiarizationAdapter,
        StreamingDiarizerFactory,
        TranscriptionPipeline,
    )


# MARK: Singleton Runtime State
@dataclass
class RuntimeState:
    """Holds all live resources for one running coro instance.

    An instance with ``asr_adapter=None`` is considered not ready.
    The runtime is injected into the FastAPI app via ``app.state``.

    Every component is typed by its Core Boundary protocol, so
    protocol-compatible fakes can be used in tests without subclassing.
    """

    pipeline: TranscriptionPipeline | None = None
    pipeline_selector: str = "full-memory"
    asr_provider: str = "faster-whisper"
    asr_model: str = "openai/whisper-medium"
    diarization_provider: str = "none"
    diarization_model: str | None = None
    asr_adapter: ASRAdapter | None = None
    vad_request_stack: VadRequestStack | None = None
    diarization_adapter: DiarizationAdapter | None = None
    streaming_diarizer_factory: StreamingDiarizerFactory | None = None
    diarization_latency: str | None = None
    warmup_ready: bool = False
    _extra: dict[str, object] = field(default_factory=dict, repr=False)

    # Capability Readiness --------------------------------------------------
    @property
    def ready(self) -> bool:
        """Return True when the ASR adapter is loaded and available."""
        return self.asr_adapter is not None
