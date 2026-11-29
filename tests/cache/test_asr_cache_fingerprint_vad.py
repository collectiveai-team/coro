"""VAD Segmentation separates window caches exactly when it changes the Speech Spans.

The VAD Segmentation ASR Adapter decodes only the Speech Spans that Silero
finds, so every Silero parameter it runs with is part of the fingerprint, and a
configuration without it keeps the key it had before VAD Segmentation existed.
"""

from __future__ import annotations

import pytest

from coro.cache.fingerprint import asr_fingerprint, fingerprint_components
from coro.settings import ServerSettings
from coro.settings.vad_segmentation import VadSegmentationOptions


def _slug_fingerprint(**overrides) -> str:
    settings = ServerSettings(_env_file=None, asr_device="cpu", **overrides)
    return asr_fingerprint(settings, honours_prompt=False)


@pytest.mark.parametrize(
    "overrides",
    [
        {"model_asr": "canary-1b-v2"},
        {"model_asr": "parakeet-tdt-0.6b-v3"},
        {"model_asr": "whisper-large-v3-turbo"},
    ],
)
def test_an_enabled_slug_default_matches_its_explicit_vad_segmentation(overrides):
    assert _slug_fingerprint(**overrides) == _slug_fingerprint(**overrides, asr_vad="enabled")


@pytest.mark.parametrize(
    ("overrides", "raw"),
    [
        (
            {"model_asr": "canary-1b-v2", "asr_vad": "disabled"},
            {
                "backend_asr": "onnx-canary-split",
                "model_asr": "collectiveai/canary-1b-v2-onnx-split-int8",
                "asr_quantization": "static_qdq_v4_pct_excl",
                "asr_decoder_quantization": "dynamic_v1_quint8",
            },
        ),
        (
            {"model_asr": "whisper-large-v3"},
            {"backend_asr": "faster-whisper", "model_asr": "large-v3"},
        ),
    ],
)
def test_a_disabled_slug_keeps_the_fingerprint_of_its_raw_configuration(overrides, raw):
    """canary-1b-v2 without VAD Segmentation keeps the key it had before issue 06b."""
    assert _slug_fingerprint(**overrides) == _slug_fingerprint(**raw)


def test_parakeet_records_every_tuned_silero_parameter():
    components = fingerprint_components(
        ServerSettings(_env_file=None, model_asr="parakeet-tdt-0.6b-v3"), honours_prompt=False
    )
    recorded = dict(components.provider_settings)

    assert "asr_onnx_vad" not in recorded
    assert recorded["asr_vad"] == "enabled"
    assert recorded["asr_vad_threshold"] == pytest.approx(0.35, abs=1e-9)
    assert recorded["asr_vad_speech_pad_ms"] == pytest.approx(300.0, abs=1e-9)
    assert recorded["asr_vad_max_span_seconds"] == pytest.approx(28.0, abs=1e-9)
    assert recorded["asr_vad_merge_gap_seconds"] == pytest.approx(2.0, abs=1e-9)


@pytest.mark.parametrize(
    "field",
    ["speech_pad_ms", "max_span_seconds", "merge_gap_seconds"],
)
def test_each_silero_parameter_separates_window_caches(field, monkeypatch):
    """Tuned and onnx-asr default Speech Spans never share a key."""
    from dataclasses import replace

    from coro.settings import selection

    tuned = _slug_fingerprint(model_asr="whisper-large-v3-turbo")
    slug = dict(selection.MODEL_SLUGS["whisper-large-v3-turbo"])
    slug["silero_parameters"] = replace(
        selection.TUNED_SILERO_PARAMETERS,
        **{field: getattr(selection.ONNX_ASR_SILERO_PARAMETERS, field)},
    )
    monkeypatch.setitem(selection.MODEL_SLUGS, "whisper-large-v3-turbo", slug)

    assert _slug_fingerprint(model_asr="whisper-large-v3-turbo") != tuned


@pytest.mark.parametrize(
    "overrides",
    [
        {"asr_onnx_vad": "enabled"},
        {"asr_onnx_vad": "enabled", "asr_onnx_vad_threshold": 0.35},
        {"asr_vad": "enabled"},
        {"asr_vad": "enabled", "asr_vad_threshold": 0.35},
    ],
)
def test_parakeet_has_one_key_however_vad_segmentation_is_set(overrides):
    raw = {"backend_asr": "onnx-asr", "model_asr": "nemo-parakeet-tdt-0.6b-v3"}

    assert _slug_fingerprint(**raw, **overrides) == _slug_fingerprint(
        model_asr="parakeet-tdt-0.6b-v3"
    )


def test_parakeet_keys_change_from_the_configuration_without_vad_segmentation():
    without = _slug_fingerprint(backend_asr="onnx-asr", model_asr="nemo-parakeet-tdt-0.6b-v3")
    assert _slug_fingerprint(model_asr="parakeet-tdt-0.6b-v3") != without


# MARK: VAD Segmentation ASR Adapter (#153, issue 04a)
def test_the_vad_segmentation_adapter_records_its_setting_threshold_and_onnx_asr_version():
    components = fingerprint_components(
        ServerSettings(
            _env_file=None,
            model_asr="whisper-large-v3-turbo",
            asr_vad="enabled",
            asr_vad_threshold=0.4,
        ),
        honours_prompt=True,
    )
    recorded = dict(components.provider_settings)

    assert recorded["asr_vad"] == "enabled"
    assert recorded["asr_vad_threshold"] == pytest.approx(0.4, abs=1e-9)
    assert recorded["asr_speech_segmenter"].startswith("silero onnx-asr ")


def test_the_vad_segmentation_threshold_separates_window_caches():
    def fingerprint(threshold: float) -> str:
        return _slug_fingerprint(
            model_asr="whisper-large-v3-turbo",
            asr_vad="enabled",
            asr_vad_threshold=threshold,
        )

    assert fingerprint(0.4) != fingerprint(0.5)


@pytest.mark.parametrize(
    "overrides",
    [
        {"model_asr": "whisper-large-v3"},
        {"model_asr": "canary-1b-v2", "asr_vad": "disabled"},
        {"model_asr": "parakeet-tdt-0.6b-v3", "asr_vad": "disabled"},
        {"backend_asr": "onnx-asr", "model_asr": "m"},
    ],
)
def test_no_vad_segmentation_key_without_the_vad_segmentation_adapter(overrides):
    components = fingerprint_components(
        ServerSettings(_env_file=None, asr_device="cpu", **overrides), honours_prompt=False
    )
    names = {name for name, _ in components.provider_settings}

    assert not names & {
        "asr_vad",
        "asr_vad_threshold",
        "asr_vad_speech_pad_ms",
        "asr_vad_max_span_seconds",
        "asr_vad_merge_gap_seconds",
        "asr_speech_segmenter",
    }


@pytest.mark.parametrize(
    ("overrides", "changes_key"),
    [
        ({"model_asr": "parakeet-tdt-0.6b-v3"}, True),
        ({"model_asr": "whisper-large-v3-turbo"}, True),
        ({"model_asr": "canary-1b-v2"}, True),
        ({"model_asr": "canary-1b-v2", "asr_vad": "disabled"}, False),
        ({"model_asr": "whisper-large-v3"}, False),
        ({"model_asr": "parakeet-tdt-0.6b-v3", "asr_vad": "disabled"}, False),
    ],
)
def test_the_speech_span_filter_rule_separates_only_segmented_window_caches(
    overrides, changes_key, monkeypatch
):
    import coro.cache.fingerprint as fingerprint

    before = _slug_fingerprint(**overrides)
    monkeypatch.setattr(fingerprint, "SPEECH_SPAN_FILTER_REVISION", "next")

    assert (_slug_fingerprint(**overrides) != before) == changes_key


def test_enabling_the_vad_segmentation_adapter_changes_the_fingerprint():
    assert _slug_fingerprint(model_asr="whisper-large-v3", asr_vad="enabled") != _slug_fingerprint(
        model_asr="whisper-large-v3"
    )


def test_a_request_override_keys_like_the_server_configuration_it_matches():
    whisper = {"model_asr": "whisper-large-v3"}
    request = VadSegmentationOptions(enabled=True, threshold=0.6)
    server = ServerSettings(_env_file=None, asr_device="cpu", **whisper)

    overridden = asr_fingerprint(server, honours_prompt=False, vad=request)

    assert overridden == _slug_fingerprint(**whisper, asr_vad="enabled", asr_vad_threshold=0.6)
    assert overridden != _slug_fingerprint(**whisper)
