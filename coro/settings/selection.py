"""Startup selector types and the ASR Model Selection slug registry (ADR 0020)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypedDict

# MARK: Startup Selector Types
PipelineSelector = Literal["full-memory", "streaming"]
# License note (see CONTEXT.md's Sortformer-v1 precedent for the same policy
# applied to a Diarization Model Selection): "nemo" and "onnx-parakeet-prompt"
# both exist to drive parakeet-rnnt-1.1b-multilingual-prompt, which is
# licensed under the NVIDIA Community Model License and gated behind an
# NVIDIA NIM runtime / AI Enterprise subscription for production use -- see
# ``coro/backends/asr/nemo.py``'s and ``coro/backends/asr/onnx_parakeet_prompt.py``'s
# module docstrings. Comparative-reference backends only: never the default
# (``onnx-canary-split`` is, see ADR 0019), never recommended, and their
# weights/derivative ONNX exports must not be redistributed. "onnx-canary-split"
# drives `nvidia/canary-1b-v2` (CC-BY-4.0, no NIM/redistribution restriction)
# -- see ``coro/backends/asr/onnx_canary_split.py``'s module docstring and
# ADR 0019 for why it is the default.
ASRBackendProvider = Literal[
    "faster-whisper", "onnx-asr", "onnx-genai", "nemo", "onnx-parakeet-prompt", "onnx-canary-split"
]
DiarizationBackendProvider = Literal["none", "nemo", "pyannote"]
ASRDevice = Literal["auto", "cuda", "cpu"]
CanaryAlignmentModel = Literal["canary-nemo", "omnilingual-ctc-int8"]
DEFAULT_CANARY_ALIGNMENT_MODEL: CanaryAlignmentModel = "canary-nemo"
OnnxVadSelector = Literal["enabled", "disabled"]
SpeechSegmentationMode = Literal["enabled", "disabled"]
SpeechSegmentationSelector = Literal["auto", "enabled", "disabled"]


@dataclass(frozen=True)
class SileroParameters:
    """How the Silero Speech Segmenter finds Speech Spans (ADR 0026).

    ``threshold``, ``speech_pad_ms`` and ``max_span_seconds`` go to onnx-asr's
    Silero; ``max_span_seconds`` also caps the length of a merged Speech Span.
    Consecutive Speech Spans separated by at most ``merge_gap_seconds`` are
    merged; 0 keeps onnx-asr's Speech Spans unchanged.
    """

    threshold: float
    speech_pad_ms: float
    max_span_seconds: float
    merge_gap_seconds: float


ONNX_ASR_SILERO_PARAMETERS = SileroParameters(
    threshold=0.5, speech_pad_ms=30.0, max_span_seconds=20.0, merge_gap_seconds=0.0
)
"""onnx-asr 0.11.0's Silero defaults, with no merging."""

TUNED_SILERO_PARAMETERS = SileroParameters(
    threshold=0.35, speech_pad_ms=300.0, max_span_seconds=28.0, merge_gap_seconds=2.0
)
"""Variant A of #153: 2.8% of AMI reference speech outside Speech Spans, against 19.9%."""

CanaryCudaDecoderStep = Literal["fp32-with-quantized-retry", "quantized"]
DEFAULT_CANARY_CUDA_DECODER_STEP: CanaryCudaDecoderStep = "fp32-with-quantized-retry"
DiarizationDevice = Literal["auto", "cuda", "cpu"]
DiarizationLatencyTier = Literal["very-high", "high", "low", "ultra-low"]

DEFAULT_WINDOW_SECONDS = 30.0
"""Default ASR Windowing window length; part of the ASR window cache fingerprint."""

DEFAULT_OVERLAP_SECONDS = 2.0
"""Default ASR Windowing overlap; part of the ASR window cache fingerprint."""


# MARK: Model Slug Registry
class _SlugConfig(TypedDict):
    """One slug's complete ASR configuration -- see ``resolve_model_slug``."""

    backend_asr: ASRBackendProvider
    model_asr: str
    asr_quantization: str | None
    asr_decoder_quantization: str | None
    asr_speech_segmentation: SpeechSegmentationMode
    silero_parameters: SileroParameters


# A slug names a complete, known-good ASR configuration so a `model_asr` value
# alone can select backend + model + quantization together. See ADR 0020.
# silero_parameters also apply when the operator enables Speech Segmentation
# on a slug that defaults to disabled.
MODEL_SLUGS: dict[str, _SlugConfig] = {
    "canary-1b-v2": {
        "backend_asr": "onnx-canary-split",
        "model_asr": "collectiveai/canary-1b-v2-onnx-split-int8",
        "asr_quantization": "static_qdq_v4_pct_excl",
        "asr_decoder_quantization": "dynamic_v1_quint8",
        "asr_speech_segmentation": "disabled",
        "silero_parameters": TUNED_SILERO_PARAMETERS,
    },
    "parakeet-tdt-0.6b-v3": {
        "backend_asr": "onnx-asr",
        "model_asr": "nemo-parakeet-tdt-0.6b-v3",
        "asr_quantization": None,
        "asr_decoder_quantization": None,
        "asr_speech_segmentation": "enabled",
        "silero_parameters": TUNED_SILERO_PARAMETERS,
    },
    "whisper-large-v3-turbo": {
        "backend_asr": "faster-whisper",
        "model_asr": "large-v3-turbo",
        "asr_quantization": None,
        "asr_decoder_quantization": None,
        "asr_speech_segmentation": "enabled",
        "silero_parameters": TUNED_SILERO_PARAMETERS,
    },
    "whisper-large-v3": {
        "backend_asr": "faster-whisper",
        "model_asr": "large-v3",
        "asr_quantization": None,
        "asr_decoder_quantization": None,
        "asr_speech_segmentation": "disabled",
        "silero_parameters": TUNED_SILERO_PARAMETERS,
    },
}

RAW_MODEL_SILERO_PARAMETERS = TUNED_SILERO_PARAMETERS
"""The Silero parameters of a raw ``model_asr`` with Speech Segmentation enabled."""

DEFAULT_MODEL_SLUG = "canary-1b-v2"

# The sentinel that turns a slug's quantization off. Distinct from `None`
# (unset -- let the slug or the backend's own default decide) because a slug
# default needs an explicit way to say "no quantization" rather than merely
# "no opinion".
FP32_QUANTIZATION_SENTINEL = "fp32"
