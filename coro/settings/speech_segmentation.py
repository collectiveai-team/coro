"""Resolution of the Speech Segmentation setting against the slug and onnx-asr VAD (ADR 0026)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from coro.settings.selection import (
    OnnxVadSelector,
    SpeechSegmentationMode,
    SpeechSegmentationSelector,
)

if TYPE_CHECKING:
    from coro.settings.server import ServerSettings


@dataclass(frozen=True)
class SpeechSegmentationResolution:
    """The resolved Speech Segmentation and the onnx-asr VAD settings that follow from it."""

    speech_segmentation: SpeechSegmentationMode
    asr_onnx_vad: OnnxVadSelector
    asr_onnx_vad_threshold: float | None


def resolve_speech_segmentation(
    *,
    requested: SpeechSegmentationSelector,
    threshold: float,
    slug_default: SpeechSegmentationMode | None,
    backend_asr: str,
    asr_onnx_vad: OnnxVadSelector,
    asr_onnx_vad_threshold: float | None,
    explicit_fields: frozenset[str],
) -> SpeechSegmentationResolution:
    """Resolve ``auto`` and combine Speech Segmentation with the onnx-asr VAD settings.

    ``auto`` takes the slug's default, or ``disabled`` for a raw ``model_asr``.
    On the ``onnx-asr`` backend the result drives onnx-asr VAD, and
    ``asr_onnx_vad`` ends equal to it. An explicitly set ``asr_onnx_vad``
    decides there while ``asr_speech_segmentation`` is ``auto``. Other backends
    keep ``asr_onnx_vad`` as given.

    The threshold applies only when onnx-asr VAD ends enabled. An explicit
    ``asr_speech_segmentation_threshold`` wins, then an explicit
    ``asr_onnx_vad_threshold``. When neither is set, a VAD turned on by
    Speech Segmentation uses ``threshold`` and a VAD turned on by
    ``asr_onnx_vad`` keeps ``None``, onnx-asr's own default.

    Args:
        requested: The ``asr_speech_segmentation`` value before resolution.
        threshold: The ``asr_speech_segmentation_threshold`` value.
        slug_default: The Model Slug's default, ``None`` for a raw ``model_asr``.
        backend_asr: The resolved ASR Backend Provider.
        asr_onnx_vad: The ``asr_onnx_vad`` value.
        asr_onnx_vad_threshold: The ``asr_onnx_vad_threshold`` value.
        explicit_fields: The fields the operator set.

    Returns:
        The resolved values, never ``auto``.

    """
    mode: SpeechSegmentationMode = (
        (slug_default or "disabled") if requested == "auto" else requested
    )

    if backend_asr != "onnx-asr":
        return SpeechSegmentationResolution(mode, asr_onnx_vad, asr_onnx_vad_threshold)

    legacy = requested == "auto" and "asr_onnx_vad" in explicit_fields
    if legacy:
        mode = asr_onnx_vad
    if mode == "disabled":
        return SpeechSegmentationResolution(mode, "disabled", asr_onnx_vad_threshold)

    vad_threshold = asr_onnx_vad_threshold
    if "asr_speech_segmentation_threshold" in explicit_fields or (
        vad_threshold is None and not legacy
    ):
        vad_threshold = threshold
    return SpeechSegmentationResolution(mode, "enabled", vad_threshold)


def speech_segmentation_wraps_adapter(settings: ServerSettings) -> bool:
    """Return whether the Speech Segmentation ASR Adapter wraps the backend adapter.

    It does when the resolved Speech Segmentation is ``enabled``, except while
    onnx-asr VAD is in use on the ``onnx-asr`` backend: that backend already
    decodes Speech Spans, and the two never stack.
    """
    onnx_asr_vad = settings.backend_asr == "onnx-asr" and settings.asr_onnx_vad == "enabled"
    return settings.asr_speech_segmentation == "enabled" and not onnx_asr_vad
