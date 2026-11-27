"""Resolution of Speech Segmentation and its deprecated onnx-asr VAD aliases (ADR 0026)."""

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

# Each deprecated onnx-asr VAD setting and the Speech Segmentation setting it is an alias of.
ONNX_VAD_ALIASES: tuple[tuple[str, str], ...] = (
    ("asr_onnx_vad", "asr_speech_segmentation"),
    ("asr_onnx_vad_threshold", "asr_speech_segmentation_threshold"),
)


@dataclass(frozen=True)
class SpeechSegmentationResolution:
    """The resolved Speech Segmentation and the onnx-asr VAD settings that follow from it."""

    speech_segmentation: SpeechSegmentationMode
    speech_segmentation_threshold: float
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
    """Resolve ``auto`` and the deprecated onnx-asr VAD aliases.

    ``auto`` takes the slug's default, or ``disabled`` for a raw ``model_asr``.
    On the ``onnx-asr`` backend, ``asr_onnx_vad`` and ``asr_onnx_vad_threshold``
    are aliases of ``asr_speech_segmentation`` and its threshold: each applies
    only when the operator set it and did not set the new setting. The result
    drives onnx-asr VAD, so ``asr_onnx_vad`` ends equal to the resolved
    Speech Segmentation and, when it is enabled, ``asr_onnx_vad_threshold``
    ends equal to the resolved threshold (0.5 when neither is set, onnx-asr's
    own default). A disabled VAD keeps ``asr_onnx_vad_threshold`` as given, so
    the ASR Fingerprint of a disabled configuration does not change.

    Other backends ignore the aliases and keep ``asr_onnx_vad`` as given.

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
    onnx_asr = backend_asr == "onnx-asr"
    selector: SpeechSegmentationSelector = requested
    if onnx_asr and _alias_applies("asr_onnx_vad", explicit_fields):
        selector = asr_onnx_vad
    mode: SpeechSegmentationMode = (slug_default or "disabled") if selector == "auto" else selector

    if not onnx_asr:
        return SpeechSegmentationResolution(mode, threshold, asr_onnx_vad, asr_onnx_vad_threshold)

    if (
        _alias_applies("asr_onnx_vad_threshold", explicit_fields)
        and asr_onnx_vad_threshold is not None
    ):
        threshold = asr_onnx_vad_threshold
    if mode == "disabled":
        return SpeechSegmentationResolution(mode, threshold, "disabled", asr_onnx_vad_threshold)
    return SpeechSegmentationResolution(mode, threshold, "enabled", threshold)


def _alias_applies(alias: str, explicit_fields: frozenset[str]) -> bool:
    """Return whether the operator set ``alias`` and not the setting it stands for."""
    target = dict(ONNX_VAD_ALIASES)[alias]
    return alias in explicit_fields and target not in explicit_fields


def onnx_vad_alias_warnings(settings: ServerSettings) -> list[str]:
    """Return one deprecation message per onnx-asr VAD alias the operator set on ``onnx-asr``.

    On other backends the aliases have no effect, and the ignored-setting
    warning of the ASR Backend Adapter Factory reports them instead.
    """
    if settings.backend_asr != "onnx-asr":
        return []
    explicit = settings._explicit_fields
    messages: list[str] = []
    for alias, target in ONNX_VAD_ALIASES:
        if alias not in explicit:
            continue
        old, new = f"CORO_{alias.upper()}", f"CORO_{target.upper()}"
        value = getattr(settings, target)
        if target in explicit:
            messages.append(
                f"{old} and {new} are both set; {new}={value!r} wins and {old} is ignored. "
                f"{old} is deprecated: remove it."
            )
        else:
            messages.append(f"{old} is deprecated: it sets {new}={value!r}. Use {new} instead.")
    return messages


def speech_segmentation_wraps_adapter(settings: ServerSettings) -> bool:
    """Return whether the Speech Segmentation ASR Adapter wraps the backend adapter.

    It does when the resolved Speech Segmentation is ``enabled``, except while
    onnx-asr VAD is in use on the ``onnx-asr`` backend: that backend already
    decodes Speech Spans, and the two never stack.
    """
    onnx_asr_vad = settings.backend_asr == "onnx-asr" and settings.asr_onnx_vad == "enabled"
    return settings.asr_speech_segmentation == "enabled" and not onnx_asr_vad
