"""Per-request VAD Segmentation overrides shared by the vendor endpoints.

The endpoints accept ``coro_vad`` and ``coro_vad_threshold`` as extra request
parameters, next to the ASR Windowing overrides. When a request leaves them
out, the server's ``CORO_ASR_VAD`` and ``CORO_ASR_VAD_THRESHOLD`` apply.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from coro.api.request_override import InvalidRequestOverride
from coro.settings.vad_segmentation import VadSegmentationOptions

if TYPE_CHECKING:
    from coro.backends.asr.vad_request_stack import VadRequestStack
    from coro.core.protocols import ASRAdapter, TranscriptionPipeline

VAD_PARAM = "coro_vad"
VAD_THRESHOLD_PARAM = "coro_vad_threshold"
VAD_MODES = ("enabled", "disabled")

VAD_DOC = (
    "coro extension. VAD Segmentation for this request: enabled or disabled; "
    "defaults to CORO_ASR_VAD."
)
VAD_THRESHOLD_DOC = (
    "coro extension. Silero speech probability threshold of VAD Segmentation for this "
    "request, between 0 and 1 exclusive; defaults to CORO_ASR_VAD_THRESHOLD. "
    "Has no effect when VAD Segmentation does not run."
)


class InvalidVadOverride(InvalidRequestOverride):
    """A request asked for VAD Segmentation options the server cannot use."""

    description = "Invalid VAD override"


@dataclass(frozen=True)
class VadOverrides:
    """The VAD Segmentation options one request asked for; ``None`` keeps the server's."""

    vad: str | None = None
    threshold: float | None = None

    @property
    def requested(self) -> bool:
        """Whether the request overrides any VAD Segmentation option."""
        return self.vad is not None or self.threshold is not None

    def options(self, server: VadSegmentationOptions) -> VadSegmentationOptions:
        """Return ``server`` with this request's overrides applied.

        Raises:
            InvalidVadOverride: If ``vad`` is not a mode or the threshold is
                outside (0, 1).

        """
        if self.vad is not None and self.vad not in VAD_MODES:
            raise InvalidVadOverride(
                f"{VAD_PARAM} must be 'enabled' or 'disabled', got {self.vad!r}.", param=VAD_PARAM
            )
        if self.threshold is not None and not 0 < self.threshold < 1:
            raise InvalidVadOverride(
                f"{VAD_THRESHOLD_PARAM} must be between 0 and 1 exclusive.",
                param=VAD_THRESHOLD_PARAM,
            )
        return VadSegmentationOptions(
            enabled=server.enabled if self.vad is None else self.vad == "enabled",
            threshold=server.threshold if self.threshold is None else self.threshold,
        )


def adapter_for_request(
    asr: ASRAdapter, stack: VadRequestStack | None, overrides: VadOverrides
) -> ASRAdapter:
    """Return the ASR Adapter that serves a request with its VAD overrides applied.

    Raises:
        InvalidVadOverride: If a value is invalid, or the server has no stack to
            build a request's adapter from.

    """
    if not overrides.requested:
        return asr
    if stack is None:
        raise InvalidVadOverride(
            "The configured ASR Adapter does not support VAD overrides.", param=VAD_PARAM
        )
    return stack.adapter_for(overrides.options(stack.server_options))


def pipeline_for_vad_request(
    pipeline: TranscriptionPipeline, stack: VadRequestStack | None, overrides: VadOverrides
) -> TranscriptionPipeline:
    """Return the pipeline that serves a request with its VAD overrides applied.

    The shared pipeline and its adapters are not changed: a request whose
    options change the tokens gets a new pipeline over its own adapter.

    Raises:
        InvalidVadOverride: If a value is invalid or the pipeline cannot take
            another ASR Adapter.

    """
    if not overrides.requested:
        return pipeline
    with_asr = getattr(pipeline, "with_asr", None)
    if stack is None or with_asr is None:
        raise InvalidVadOverride(
            "The configured pipeline does not support VAD overrides.", param=VAD_PARAM
        )
    adapter = adapter_for_request(stack.shared, stack, overrides)
    return pipeline if adapter is stack.shared else with_asr(adapter)
