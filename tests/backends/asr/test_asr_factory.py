"""ASR Backend Adapter Factory dispatch.

Verifies the factory routes each ASR Backend Provider to its builder with the
right options from Server Startup Selection, rejects unknown providers, and
warns at startup when a provider-specific setting is configured for a provider
that ignores it. No real ASR model is loaded: the tests give the factory
in-memory provider builders.
"""

from __future__ import annotations

import logging

import pytest

from coro.backends.asr.factory import (
    build_asr_adapter,
    load_asr_adapter_builder,
    warn_ignored_asr_settings,
)
from coro.settings import ServerSettings
from support.fake_backend_builders import ConfiguredASR, load_configured_asr_builder
from support.speech_segmenter import FixedSpeechSegmenter


def _build(settings: ServerSettings) -> ConfiguredASR:
    adapter = build_asr_adapter(settings, load_builder=load_configured_asr_builder)
    assert isinstance(adapter, ConfiguredASR)
    return adapter


@pytest.mark.parametrize(
    ("provider", "module", "builder"),
    [
        ("faster-whisper", "coro.backends.asr.faster_whisper", "build_asr_adapter"),
        ("onnx-asr", "coro.backends.asr.onnx_asr", "build_onnx_asr_adapter"),
        (
            "onnx-parakeet-prompt",
            "coro.backends.asr.onnx_parakeet_prompt",
            "build_onnx_parakeet_prompt_adapter",
        ),
        (
            "onnx-canary-split",
            "coro.backends.asr.onnx_canary_split",
            "build_onnx_canary_split_adapter",
        ),
        ("onnx-genai", "coro.backends.asr.onnx_genai", "build_onnx_genai_adapter"),
        ("nemo", "coro.backends.asr.nemo", "build_nemo_asr_adapter"),
    ],
)
def test_each_provider_loads_its_own_builder(provider, module, builder):
    """Every ASR Backend Provider resolves to the builder of its own module."""
    loaded = load_asr_adapter_builder(provider)
    assert (loaded.__module__, loaded.__name__) == (module, builder)


def test_dispatches_to_faster_whisper():
    """The default faster-whisper provider routes to its builder."""
    settings = ServerSettings(backend_asr="faster-whisper", model_asr="m")

    assert _build(settings) == ConfiguredASR(
        provider="faster-whisper",
        model="m",
        options={
            "device": settings.asr_device,
            "compute_type": settings.asr_compute_type,
            "max_concurrency": settings.asr_max_concurrency,
            "max_queue_depth": settings.asr_max_queue_depth,
        },
    )


def test_dispatches_to_onnx_asr():
    """The onnx-asr provider routes to its builder without any VAD option."""
    settings = ServerSettings(backend_asr="onnx-asr", model_asr="m", asr_quantization="int8")

    assert _build(settings) == ConfiguredASR(
        provider="onnx-asr",
        model="m",
        options={
            "device": settings.asr_device,
            "quantization": "int8",
            "max_concurrency": settings.asr_max_concurrency,
            "max_queue_depth": settings.asr_max_queue_depth,
        },
    )


def test_dispatches_to_onnx_parakeet_prompt():
    """The onnx-parakeet-prompt provider routes to its builder with quantization."""
    settings = ServerSettings(
        backend_asr="onnx-parakeet-prompt", model_asr="m", asr_quantization="static_qdq_v3"
    )

    assert _build(settings) == ConfiguredASR(
        provider="onnx-parakeet-prompt",
        model="m",
        options={
            "device": settings.asr_device,
            "quantization": "static_qdq_v3",
            "max_queue_depth": settings.asr_max_queue_depth,
        },
    )


def _no_hf_token_in_env(monkeypatch):
    """Keep a developer's real CORO_HF_TOKEN/HF_TOKEN out of these assertions."""
    for name in ("CORO_HF_TOKEN", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        monkeypatch.delenv(name, raising=False)


def test_dispatches_to_onnx_canary_split(monkeypatch):
    """The onnx-canary-split provider routes to its builder with both quantization selectors."""
    _no_hf_token_in_env(monkeypatch)
    monkeypatch.setenv("CORO_ASR_ALIGNMENT_MODEL", "omnilingual-ctc-int8")
    settings = ServerSettings(
        backend_asr="onnx-canary-split",
        model_asr="m",
        asr_quantization="static_qdq_v3",
        asr_decoder_quantization="dynamic_v1_quint8",
        _env_file=None,
    )

    assert _build(settings) == ConfiguredASR(
        provider="onnx-canary-split",
        model="m",
        options={
            "device": settings.asr_device,
            "quantization": "static_qdq_v3",
            "decoder_quantization": "dynamic_v1_quint8",
            "alignment_model": "omnilingual-ctc-int8",
            "cuda_decoder_step": "fp32-with-quantized-retry",
            "max_concurrency": settings.asr_max_concurrency,
            "max_queue_depth": settings.asr_max_queue_depth,
            "hf_token": None,
            "fallback_language": settings.asr_fallback_language,
        },
    )


def test_dispatches_to_onnx_canary_split_with_hf_token(monkeypatch):
    """A configured ServerSettings.hf_token reaches the canary-split builder."""
    monkeypatch.setenv("CORO_HF_TOKEN", "secret-token")
    settings = ServerSettings(
        backend_asr="onnx-canary-split",
        model_asr="m",
        _env_file=None,
    )

    forwarded = _build(settings).options["hf_token"]
    assert forwarded == "secret-token"


def test_dispatches_to_onnx_genai():
    """The onnx-genai provider routes to its builder."""
    settings = ServerSettings(backend_asr="onnx-genai", model_asr="m")

    assert _build(settings) == ConfiguredASR(
        provider="onnx-genai",
        model="m",
        options={
            "device": settings.asr_device,
            "quantization": settings.asr_quantization,
            "max_queue_depth": settings.asr_max_queue_depth,
        },
    )


def test_dispatches_to_nemo():
    """The nemo provider routes to its builder without provider-specific knobs."""
    settings = ServerSettings(backend_asr="nemo", model_asr="m")

    assert _build(settings) == ConfiguredASR(
        provider="nemo",
        model="m",
        options={
            "device": settings.asr_device,
            "max_queue_depth": settings.asr_max_queue_depth,
        },
    )


def test_unknown_provider_raises():
    """An unknown ASR Backend Provider fails fast."""
    settings = ServerSettings(backend_asr="onnx-asr", model_asr="m")
    object.__setattr__(settings, "backend_asr", "bogus")
    with pytest.raises(ValueError, match="Unknown ASR backend provider"):
        build_asr_adapter(settings)


# ---------------------------------------------------------------------------
# Cross-provider setting leakage warnings
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("provider", "overrides", "expected"),
    [
        ("onnx-asr", {"asr_compute_type": "int8"}, ["asr_compute_type"]),
        ("onnx-genai", {"asr_compute_type": "int8"}, ["asr_compute_type"]),
        ("faster-whisper", {"asr_quantization": "int8"}, ["asr_quantization"]),
        ("onnx-genai", {"asr_quantization": "int8"}, ["asr_quantization"]),
        ("nemo", {"asr_quantization": "int8"}, ["asr_quantization"]),
        ("onnx-parakeet-prompt", {"asr_compute_type": "int8"}, ["asr_compute_type"]),
        (
            "onnx-asr",
            {"asr_decoder_quantization": "dynamic_v1_quint8"},
            ["asr_decoder_quantization"],
        ),
        (
            "onnx-parakeet-prompt",
            {"asr_decoder_quantization": "dynamic_v1_quint8"},
            ["asr_decoder_quantization"],
        ),
        ("faster-whisper", {"asr_onnx_vad": "enabled"}, ["asr_onnx_vad"]),
        ("faster-whisper", {"asr_onnx_vad_threshold": 0.4}, ["asr_onnx_vad_threshold"]),
        ("onnx-genai", {"asr_max_concurrency": 8}, ["asr_max_concurrency"]),
        ("onnx-parakeet-prompt", {"asr_max_concurrency": 8}, ["asr_max_concurrency"]),
    ],
)
def test_warns_when_a_setting_is_ignored_by_the_provider(provider, overrides, expected, caplog):
    """A knob set for a provider that ignores it is reported at startup."""
    settings = ServerSettings(backend_asr=provider, model_asr="m", **overrides)
    with caplog.at_level(logging.WARNING, logger="coro.backends.asr.factory"):
        ignored = warn_ignored_asr_settings(settings)

    assert ignored == expected
    assert f"CORO_{expected[0].upper()}" in caplog.text
    assert provider in caplog.text


@pytest.mark.parametrize(
    ("provider", "overrides"),
    [
        ("faster-whisper", {"asr_compute_type": "int8"}),
        ("onnx-asr", {"asr_quantization": "int8"}),
        ("onnx-parakeet-prompt", {"asr_quantization": "static_qdq_v3"}),
        ("onnx-canary-split", {"asr_quantization": "static_qdq_v3"}),
        ("onnx-canary-split", {"asr_decoder_quantization": "dynamic_v1_quint8"}),
        ("onnx-asr", {"asr_onnx_vad": "enabled", "asr_onnx_vad_threshold": 0.4}),
        ("onnx-asr", {"asr_max_concurrency": 8}),
        ("onnx-canary-split", {"asr_max_concurrency": 8}),
    ],
)
def test_no_warning_when_the_provider_honours_the_setting(provider, overrides):
    """Settings the selected provider actually honours are not reported."""
    settings = ServerSettings(backend_asr=provider, model_asr="m", **overrides)
    assert warn_ignored_asr_settings(settings) == []


def test_no_warning_for_unset_settings():
    """Leaving provider-specific knobs at their defaults is never reported."""
    settings = ServerSettings(backend_asr="onnx-asr", model_asr="m")
    assert warn_ignored_asr_settings(settings) == []


def test_no_warning_for_the_default_model_slugs_own_filled_settings():
    """A model slug's own quantization fill is never mistaken for an operator setting."""
    settings = ServerSettings(_env_file=None)  # default: canary-1b-v2 slug
    assert settings.asr_quantization == "static_qdq_v4_pct_excl"
    assert settings.asr_decoder_quantization == "dynamic_v1_quint8"
    assert warn_ignored_asr_settings(settings) == []


def test_slug_filled_quantization_is_not_warned_about_when_backend_asr_is_overridden(caplog):
    """An operator overriding backend_asr away from the default slug's own backend.

    asr_quantization/asr_decoder_quantization were filled by the slug, not by
    the operator, so no CORO_ASR_*QUANTIZATION warning should name a setting
    the operator never touched -- even though the newly-selected backend
    (onnx-asr) does not honour asr_decoder_quantization at all.
    """
    settings = ServerSettings(_env_file=None, backend_asr="onnx-asr")
    assert settings.asr_decoder_quantization == "dynamic_v1_quint8"  # slug-filled, unused here
    with caplog.at_level(logging.WARNING, logger="coro.backends.asr.factory"):
        ignored = warn_ignored_asr_settings(settings)
    assert ignored == []
    assert "asr_decoder_quantization" not in caplog.text


def test_build_emits_the_ignored_setting_warning(caplog):
    """The warning is emitted as part of building the adapter at startup."""
    settings = ServerSettings(backend_asr="onnx-asr", model_asr="m", asr_compute_type="int8")
    with caplog.at_level(logging.WARNING, logger="coro.backends.asr.factory"):
        _build(settings)

    assert "CORO_ASR_COMPUTE_TYPE" in caplog.text


# MARK: Speech Segmentation (ADR 0026)
@pytest.mark.parametrize(
    "overrides",
    [
        {"model_asr": "parakeet-tdt-0.6b-v3"},
        {"backend_asr": "onnx-asr", "model_asr": "m", "asr_onnx_vad": "enabled"},
    ],
)
def test_onnx_asr_with_speech_segmentation_gets_no_vad_option(overrides):
    settings = ServerSettings(_env_file=None, **overrides)

    options = _build(settings).options

    assert settings.asr_speech_segmentation == "enabled"
    assert set(options) == {"device", "quantization", "max_concurrency", "max_queue_depth"}


def test_the_canary_builder_gets_the_speech_segmenter_it_is_given():
    segmenter = FixedSpeechSegmenter([])
    settings = ServerSettings(_env_file=None, model_asr="canary-1b-v2")

    adapter = build_asr_adapter(
        settings, load_builder=load_configured_asr_builder, speech_segmenter=segmenter
    )

    assert isinstance(adapter, ConfiguredASR)
    assert adapter.options["speech_segmenter"] is segmenter


# MARK: Deprecated onnx-asr VAD aliases (#153, issue 04b)
def _build_logging(settings: ServerSettings, caplog) -> ConfiguredASR:
    with caplog.at_level(logging.WARNING, logger="coro.backends.asr.factory"):
        return _build(settings)


def test_on_onnx_asr_the_alias_builds_like_the_new_setting_and_logs_the_deprecation(caplog):
    alias = ServerSettings(
        _env_file=None, backend_asr="onnx-asr", model_asr="m", asr_onnx_vad="enabled"
    )
    new = ServerSettings(
        _env_file=None, backend_asr="onnx-asr", model_asr="m", asr_speech_segmentation="enabled"
    )

    assert _build_logging(alias, caplog) == _build(new)
    assert "CORO_ASR_ONNX_VAD is deprecated" in caplog.text
    assert "CORO_ASR_SPEECH_SEGMENTATION" in caplog.text


def test_the_alias_threshold_logs_its_own_deprecation(caplog):
    settings = ServerSettings(
        _env_file=None,
        model_asr="parakeet-tdt-0.6b-v3",
        asr_onnx_vad_threshold=0.3,
    )

    _build_logging(settings, caplog)

    assert settings.asr_speech_segmentation_threshold == pytest.approx(0.3, abs=1e-9)
    assert "CORO_ASR_ONNX_VAD_THRESHOLD is deprecated" in caplog.text


def test_the_new_setting_builds_without_a_deprecation(caplog):
    settings = ServerSettings(
        _env_file=None, backend_asr="onnx-asr", model_asr="m", asr_speech_segmentation="enabled"
    )

    _build_logging(settings, caplog)

    assert "deprecated" not in caplog.text


def test_when_both_are_set_the_new_setting_wins_and_the_warning_names_both(caplog):
    settings = ServerSettings(
        _env_file=None,
        backend_asr="onnx-asr",
        model_asr="m",
        asr_onnx_vad="enabled",
        asr_speech_segmentation="disabled",
    )

    _build_logging(settings, caplog)

    assert "CORO_ASR_ONNX_VAD and CORO_ASR_SPEECH_SEGMENTATION are both set" in caplog.text


@pytest.mark.parametrize(
    ("overrides", "provider"),
    [
        ({"model_asr": "whisper-large-v3"}, "faster-whisper"),
        ({"model_asr": "canary-1b-v2", "asr_speech_segmentation": "disabled"}, "onnx-canary-split"),
    ],
)
def test_on_other_backends_the_alias_is_ignored_with_a_warning(overrides, provider, caplog):
    settings = ServerSettings(_env_file=None, **overrides, asr_onnx_vad="enabled")

    assert _build_logging(settings, caplog).provider == provider
    assert settings.asr_speech_segmentation == "disabled"
    assert f"CORO_ASR_ONNX_VAD='enabled' is ignored by the '{provider}'" in caplog.text
    assert "deprecated" not in caplog.text


def test_the_speech_segmentation_threshold_is_honoured_by_every_backend():
    settings = ServerSettings(
        _env_file=None, model_asr="whisper-large-v3-turbo", asr_speech_segmentation_threshold=0.4
    )
    assert warn_ignored_asr_settings(settings) == []


# MARK: Batch decoding (#153, issue 05)
def test_the_batch_provider_table_matches_the_adapter_classes():
    from coro.backends.asr.factory import PROVIDER_DECODES_BATCH
    from coro.backends.asr.faster_whisper import FasterWhisperASRAdapter
    from coro.backends.asr.nemo import NemoASRAdapter
    from coro.backends.asr.onnx_asr import OnnxAsrASRAdapter
    from coro.backends.asr.onnx_canary_split import OnnxCanarySplitASRAdapter
    from coro.backends.asr.onnx_genai import OnnxGenaiASRAdapter
    from coro.backends.asr.onnx_parakeet_prompt import OnnxParakeetPromptASRAdapter

    providers = {
        "onnx-asr": OnnxAsrASRAdapter,
        "onnx-genai": OnnxGenaiASRAdapter,
        "nemo": NemoASRAdapter,
        "onnx-parakeet-prompt": OnnxParakeetPromptASRAdapter,
        "onnx-canary-split": OnnxCanarySplitASRAdapter,
        "faster-whisper": FasterWhisperASRAdapter,
    }

    implemented = {name for name, cls in providers.items() if hasattr(cls, "transcribe_pcm_batch")}
    assert implemented == PROVIDER_DECODES_BATCH
