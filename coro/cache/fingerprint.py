"""Key derivation for the ASR window cache.

A cached window may only be served when it is provably what a fresh run would
produce. That splits into two parts:

- The **fingerprint** covers everything *outside* the request that can change a
  prediction: the ASR Backend Provider, the ASR Model Selection, the
  provider-specific knobs that provider actually honours, the resolved device,
  the inference runtime version, the accelerator identity, the ASR Windowing
  geometry, whether the backend honours prompts, and an explicit cache format
  version.
- The **window key** adds the request inputs that can change a prediction: the
  canonical PCM of the window, a normalised language, and — only for a backend
  that honours it — the carried prompt.

Runtime and accelerator identity are in the fingerprint because determinism is
not portable across them. Measured: CPU and GPU agree on text and timestamps but
diverge on token probabilities by up to 4e-4, and those probabilities are part
of the response.

Keying on canonical PCM (post-decode, post-resample, 16 kHz mono s16le) is what
makes container, encoding, declared sample rate, channel count and filename
automatically irrelevant: the same audio in a different container decodes to the
same bytes and therefore hits the same entry.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, assert_never

from coro.backends.asr.canary_ctc_alignment import CANARY_CTC_REVISION, CTC_INPUT_PADDING
from coro.backends.asr.canary_decode_cap import CANARY_DECODE_CAP_REVISION
from coro.backends.asr.canary_word_loops import CANARY_WORD_LOOP_RECOVERY_REVISION
from coro.backends.asr.omnilingual_ctc_alignment import OMNILINGUAL_CTC_REVISION
from coro.backends.asr.onnx_canary_split_retry import CANARY_DECODER_RETRY_REVISION
from coro.backends.asr.silero_segmenter import SPEECH_SPAN_FILTER_REVISION
from coro.cache.language_key import normalise_language
from coro.settings.host import host_environment
from coro.settings.vad_segmentation import VadSegmentationOptions
from coro.settings.selection import (
    DEFAULT_CANARY_ALIGNMENT_MODEL,
    DEFAULT_OVERLAP_SECONDS,
    DEFAULT_WINDOW_SECONDS,
    CanaryAlignmentModel,
)

if TYPE_CHECKING:
    from coro.settings import ServerSettings

CACHE_FORMAT_VERSION = 1
"""Stored-shape version. Bump to invalidate every existing entry.

Entries are never migrated: a fingerprint mismatch is simply a miss, and a miss
costs one recomputation rather than a wrong answer.
"""

# Provider-specific settings that can change a *prediction*, with the ASR Backend
# Providers that honour each. Deliberately narrower than the factory's
# leakage-warning table: the concurrency knobs there are honoured but cannot
# change a prediction (determinism under concurrency was measured), so including
# them would cost hit rate for no correctness gain.
# VAD Segmentation has no entry here: _vad_segmentation_identity records
# it while the VAD Segmentation ASR Adapter wraps the backend, so a disabled
# configuration keeps the key it had before VAD Segmentation existed. The
# deprecated asr_onnx_vad settings only feed asr_vad.
PREDICTION_AFFECTING_SETTINGS: tuple[tuple[str, frozenset[str]], ...] = (
    ("asr_compute_type", frozenset({"faster-whisper"})),
    ("asr_quantization", frozenset({"onnx-asr", "onnx-parakeet-prompt", "onnx-canary-split"})),
    ("asr_decoder_quantization", frozenset({"onnx-canary-split"})),
)

_ONNX_PROVIDERS = frozenset({"onnx-asr", "onnx-genai", "onnx-parakeet-prompt", "onnx-canary-split"})
_NVIDIA_PROC_ROOT = Path("/proc/driver/nvidia/gpus")


# MARK: Runtime And Accelerator Identity
def _module_version(name: str) -> str | None:
    """Return an installed module's version without importing the module."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(name)
    except PackageNotFoundError:
        return None


def runtime_identity(
    provider: str, *, alignment_model: CanaryAlignmentModel = DEFAULT_CANARY_ALIGNMENT_MODEL
) -> str:
    """Return the inference runtime identity for an ASR Backend Provider.

    Read from distribution metadata rather than by importing the runtime, so
    computing a fingerprint stays cheap enough for a fully-cached run that never
    loads a model.

    Args:
        provider: ASR Backend Provider selector.
        alignment_model: Word alignment model, used only by Canary.

    Returns:
        A stable identity string; ``"<name> unknown"`` when the distribution is
        not installed, which still differs from any real version.

    """
    if provider in _ONNX_PROVIDERS:
        names = ("onnxruntime-gpu", "onnxruntime")
    elif provider == "faster-whisper":
        names = ("faster-whisper", "ctranslate2")
    elif provider == "nemo":
        names = ("torch", "nemo-toolkit")
    else:
        names = ()

    parts = [f"{name} {_module_version(name) or 'absent'}" for name in names]
    if provider == "onnx-canary-split":
        parts.extend(_alignment_identity(alignment_model))
        parts.append(f"word-loop-recovery r{CANARY_WORD_LOOP_RECOVERY_REVISION}")
        parts.append(f"decode-cap r{CANARY_DECODE_CAP_REVISION}")
    return ", ".join(parts) if parts else f"{provider} unknown"


def _alignment_identity(model: CanaryAlignmentModel) -> tuple[str, ...]:
    """Identify the alignment weights and runtime that produced cached words."""
    match model:
        case "canary-nemo":
            return (
                f"canary-ctc {CANARY_CTC_REVISION} {CTC_INPUT_PADDING}",
                runtime_identity("nemo"),
            )
        case "omnilingual-ctc-int8":
            return (f"{model} {OMNILINGUAL_CTC_REVISION} cpu",)
        case _:
            assert_never(model)


def _nvidia_gpu_names() -> list[str]:
    """Return NVIDIA GPU model names from ``/proc``, empty when unavailable.

    Reading ``/proc`` avoids importing torch or shelling out to ``nvidia-smi``
    just to fingerprint a run.
    """
    names: list[str] = []
    try:
        entries = sorted(_NVIDIA_PROC_ROOT.iterdir())
    except OSError:
        return names
    for entry in entries:
        try:
            text = (entry / "information").read_text(encoding="utf-8")
        except OSError:
            continue
        for line in text.splitlines():
            key, separator, value = line.partition(":")
            if separator and key.strip() == "Model":
                names.append(value.strip())
                break
    return names


def _cuda_is_available(provider: str) -> bool:
    """Return whether the configured provider would pick CUDA under ``auto``."""
    if provider in _ONNX_PROVIDERS:
        return _module_version("onnxruntime-gpu") is not None and bool(_nvidia_gpu_names())
    if provider in ("faster-whisper", "nemo"):
        return bool(_nvidia_gpu_names())
    return False


def resolve_device(device: str, provider: str) -> str:
    """Resolve an ASR device selector to the device that will actually be used.

    ``auto`` is not a device: the same ``auto`` setting means CPU on one host and
    CUDA on another, and those two produce different token probabilities. It is
    resolved here so the fingerprint records what ran, not what was requested.

    Args:
        device: Configured selector (``"auto"``, ``"cuda"``, ``"cpu"``).
        provider: ASR Backend Provider selector, which decides how ``auto`` resolves.

    Returns:
        ``"cpu"`` or ``"cuda"``.

    """
    if device != "auto":
        return device
    return "cuda" if _cuda_is_available(provider) else "cpu"


def accelerator_identity(device: str) -> str:
    """Return the identity of the accelerator a resolved device names.

    Args:
        device: A resolved device (``"cpu"`` or ``"cuda"``).

    Returns:
        ``"cpu"`` for the CPU path, otherwise the visible GPU models and the
        ``CUDA_VISIBLE_DEVICES`` mask that selects among them.

    """
    if device != "cuda":
        return "cpu"
    names = _nvidia_gpu_names() or ["unknown"]
    visible = host_environment().cuda_visible_devices
    return f"cuda[{';'.join(names)}]visible={visible}"


# MARK: Fingerprint
@dataclass(frozen=True)
class FingerprintComponents:
    """Every input that contributes to an ASR fingerprint.

    ``provider_settings`` holds only the knobs the configured ASR Backend
    Provider actually honours, as ordered name/value pairs. A knob the provider
    ignores is absent rather than present-and-null, so setting one costs nothing
    in hit rate.
    """

    cache_format_version: int
    backend_asr: str
    model_asr: str
    device: str
    runtime: str
    accelerator: str
    window_seconds: float
    overlap_seconds: float
    honours_prompt: bool
    provider_settings: tuple[tuple[str, str | float | None], ...] = ()


def fingerprint_components(
    settings: ServerSettings,
    *,
    honours_prompt: bool,
    window_seconds: float = DEFAULT_WINDOW_SECONDS,
    overlap_seconds: float = DEFAULT_OVERLAP_SECONDS,
    vad: VadSegmentationOptions | None = None,
) -> FingerprintComponents:
    """Return the fingerprint's inputs, for logging and for testing derivation.

    Args:
        settings: Server Startup Selection describing the configured backend.
        honours_prompt: Whether the ASR Backend Provider honours the prompt.
        window_seconds: ASR Windowing window length.
        overlap_seconds: ASR Windowing overlap length.
        vad: The VAD Segmentation options the adapter runs with; ``None`` takes
            the server's.

    Returns:
        Every input that contributes to the fingerprint.

    """
    provider = settings.backend_asr
    device = resolve_device(settings.asr_device, provider)
    return FingerprintComponents(
        cache_format_version=CACHE_FORMAT_VERSION,
        backend_asr=provider,
        model_asr=settings.model_asr,
        device=device,
        runtime=runtime_identity(provider, alignment_model=settings.asr_alignment_model),
        accelerator=accelerator_identity(device),
        window_seconds=window_seconds,
        overlap_seconds=overlap_seconds,
        honours_prompt=honours_prompt,
        provider_settings=(
            *(
                (name, getattr(settings, name))
                for name, honouring_providers in PREDICTION_AFFECTING_SETTINGS
                if provider in honouring_providers
            ),
            *_cuda_decoder_step_identity(settings, device),
            *_vad_segmentation_identity(
                settings, vad or VadSegmentationOptions.from_settings(settings)
            ),
        ),
    )


def _cuda_decoder_step_identity(
    settings: ServerSettings, device: str
) -> tuple[tuple[str, str], ...]:
    """Identify Canary's CUDA decoder step and retry rule; empty where they do not apply."""
    if settings.backend_asr != "onnx-canary-split" or device != "cuda":
        return ()
    step = settings.asr_cuda_decoder_step
    if step == "fp32-with-quantized-retry":
        step = f"{step} r{CANARY_DECODER_RETRY_REVISION} onnx-asr {_module_version('onnx-asr')}"
    return (("asr_cuda_decoder_step", step),)


def _vad_segmentation_identity(
    settings: ServerSettings, vad: VadSegmentationOptions
) -> tuple[tuple[str, str | float], ...]:
    """Identify the VAD Segmentation ASR Adapter; empty when it does not wrap the backend.

    Every Silero parameter is recorded, so Speech Spans found with different
    parameters never share a key.
    """
    if not vad.enabled:
        return ()
    parameters = settings.silero_parameters
    return (
        ("asr_vad", "enabled"),
        ("asr_vad_threshold", vad.threshold),
        ("asr_vad_speech_pad_ms", parameters.speech_pad_ms),
        ("asr_vad_max_span_seconds", parameters.max_span_seconds),
        ("asr_vad_merge_gap_seconds", parameters.merge_gap_seconds),
        ("asr_speech_segmenter", f"silero onnx-asr {_module_version('onnx-asr')}"),
        ("asr_speech_span_filter", f"r{SPEECH_SPAN_FILTER_REVISION}"),
    )


def asr_fingerprint(
    settings: ServerSettings,
    *,
    honours_prompt: bool,
    window_seconds: float = DEFAULT_WINDOW_SECONDS,
    overlap_seconds: float = DEFAULT_OVERLAP_SECONDS,
    vad: VadSegmentationOptions | None = None,
) -> str:
    """Return the digest of everything outside a request that can change a prediction.

    Args:
        settings: Server Startup Selection describing the configured backend.
        honours_prompt: Whether the ASR Backend Provider honours the prompt.
        window_seconds: ASR Windowing window length.
        overlap_seconds: ASR Windowing overlap length.
        vad: The VAD Segmentation options the adapter runs with, which a
            request can override; ``None`` takes the server's.

    Returns:
        A hex digest that changes whenever any contributing input changes.

    """
    components = fingerprint_components(
        settings,
        honours_prompt=honours_prompt,
        window_seconds=window_seconds,
        overlap_seconds=overlap_seconds,
        vad=vad,
    )
    payload = json.dumps(asdict(components), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.blake2b(payload, digest_size=16).hexdigest()


def window_cache_fingerprint(
    settings: ServerSettings, *, honours_prompt: bool, vad: VadSegmentationOptions | None = None
) -> str:
    """Return the fingerprint of the server's ASR Window Cache.

    Args:
        settings: Server Startup Selection.
        honours_prompt: Whether the ASR Backend Provider honours the prompt.
        vad: One request's VAD Segmentation options; ``None`` takes the server's.

    Returns:
        The digest :func:`asr_fingerprint` gives for the server's ASR Windowing.

    """
    return asr_fingerprint(
        settings,
        honours_prompt=honours_prompt,
        window_seconds=settings.asr_window_seconds,
        overlap_seconds=settings.asr_window_overlap_seconds,
        vad=vad,
    )


# MARK: Window Key
def window_key(
    pcm: bytes,
    *,
    fingerprint: str,
    language: str | None,
    prompt: str | None,
    language_key: str | None = None,
) -> str:
    """Return the cache key for one ASR Windowing window.

    ``prompt`` is only meaningful for a backend that honours it; callers pass
    ``None`` for one that does not, which gives independent per-window keys so a
    missing window stays local instead of invalidating its neighbours.

    Args:
        pcm: Canonical PCM bytes of the window (s16le mono 16 kHz).
        fingerprint: Digest from :func:`asr_fingerprint`.
        language: Language value as supplied by the request surface.
        prompt: Carried prompt, or ``None`` when the backend ignores it.
        language_key: Pre-resolved key form of the language, for a backend
            that reduces a locale to a base subtag and/or resolves an absent
            language to its own fallback (see ``coro/cache/adapter.py``'s
            ``CachingASRAdapter``, which derives this from the wrapped
            backend's ``fallback_language`` when it has one). ``None`` (the
            default) keeps today's plain :func:`normalise_language` form.

    Returns:
        A hex digest identifying this window under this configuration.

    """
    digest = hashlib.blake2b(digest_size=32)
    digest.update(fingerprint.encode("utf-8"))
    digest.update(b"\x00lang\x00")
    digest.update(
        (language_key if language_key is not None else normalise_language(language)).encode("utf-8")
    )
    digest.update(b"\x00prompt\x00")
    if prompt is not None:
        digest.update(prompt.encode("utf-8"))
    digest.update(b"\x00pcm\x00")
    digest.update(pcm)
    return digest.hexdigest()
