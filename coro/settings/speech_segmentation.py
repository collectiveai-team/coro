"""Resolution of Speech Segmentation and its deprecated onnx-asr VAD aliases (ADR 0026)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from coro.settings.selection import (
    RAW_MODEL_SILERO_PARAMETERS,
    OnnxVadSelector,
    SileroParameters,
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
    """The resolved Speech Segmentation setting and the Silero parameters it uses."""

    speech_segmentation: SpeechSegmentationMode
    silero_parameters: SileroParameters

    @property
    def speech_segmentation_threshold(self) -> float:
        """The resolved Silero speech probability threshold."""
        return self.silero_parameters.threshold


def resolve_speech_segmentation(
    *,
    requested: SpeechSegmentationSelector,
    threshold: float,
    slug_default: SpeechSegmentationMode | None,
    slug_parameters: SileroParameters | None,
    backend_asr: str,
    asr_onnx_vad: OnnxVadSelector,
    asr_onnx_vad_threshold: float | None,
    explicit_fields: frozenset[str],
) -> SpeechSegmentationResolution:
    """Resolve ``auto``, the Silero parameters and the deprecated onnx-asr VAD aliases.

    ``auto`` takes the slug's default, or ``disabled`` for a raw ``model_asr``.
    The Silero parameters are the slug's, or ``RAW_MODEL_SILERO_PARAMETERS``
    for a raw ``model_asr``; an operator-set threshold replaces theirs. On the
    ``onnx-asr`` backend, ``asr_onnx_vad`` and ``asr_onnx_vad_threshold`` are
    aliases of ``asr_speech_segmentation`` and its threshold: each applies
    only when the operator set it and did not set the new setting. Other
    backends ignore the aliases.

    Args:
        requested: The ``asr_speech_segmentation`` value before resolution.
        threshold: The ``asr_speech_segmentation_threshold`` value.
        slug_default: The Model Slug's default, ``None`` for a raw ``model_asr``.
        slug_parameters: The Model Slug's Silero parameters, ``None`` for a raw
            ``model_asr``.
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
    parameters = slug_parameters or RAW_MODEL_SILERO_PARAMETERS
    if "asr_speech_segmentation_threshold" in explicit_fields:
        parameters = replace(parameters, threshold=threshold)
    elif (
        onnx_asr
        and _alias_applies("asr_onnx_vad_threshold", explicit_fields)
        and asr_onnx_vad_threshold is not None
    ):
        parameters = replace(parameters, threshold=asr_onnx_vad_threshold)
    return SpeechSegmentationResolution(mode, parameters)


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
    """Return whether the Speech Segmentation ASR Adapter wraps the backend adapter."""
    return settings.asr_speech_segmentation == "enabled"
