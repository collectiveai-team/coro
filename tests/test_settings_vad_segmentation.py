"""VAD Segmentation setting resolution (ADR 0026)."""

from __future__ import annotations

from dataclasses import replace

import pytest
from pydantic import ValidationError

from coro.settings import MODEL_SLUGS, ServerSettings
from coro.settings.cli import build_settings_from_cli
from coro.settings.selection import TUNED_SILERO_PARAMETERS, SileroParameters


def _settings(**overrides) -> ServerSettings:
    return ServerSettings(_env_file=None, **overrides)


@pytest.mark.parametrize("slug", sorted(MODEL_SLUGS))
def test_auto_follows_the_model_slug(slug):
    settings = _settings(model_asr=slug)

    assert settings.asr_vad == MODEL_SLUGS[slug]["asr_vad"]


@pytest.mark.parametrize(
    ("slug", "expected"),
    [
        ("canary-1b-v2", "enabled"),
        ("parakeet-tdt-0.6b-v3", "enabled"),
        ("whisper-large-v3-turbo", "enabled"),
        ("whisper-large-v3", "disabled"),
    ],
)
def test_each_slug_resolves_to_its_decided_default(slug, expected):
    """The per-slug defaults of ADR 0026 (#153, AMI update)."""
    settings = _settings(model_asr=slug)

    assert settings.asr_vad == expected
    assert settings.silero_parameters == TUNED_SILERO_PARAMETERS
    assert settings.asr_vad_threshold == pytest.approx(0.35, abs=1e-9)


def test_the_tuned_parameters_are_those_of_variant_a():
    assert (
        SileroParameters(
            threshold=0.35, speech_pad_ms=300.0, max_span_seconds=28.0, merge_gap_seconds=2.0
        )
        == TUNED_SILERO_PARAMETERS
    )


def test_the_default_configuration_resolves_to_enabled():
    assert _settings().asr_vad == "enabled"


@pytest.mark.parametrize("backend", ["onnx-asr", "faster-whisper", "onnx-canary-split"])
def test_a_raw_model_with_vad_segmentation_gets_the_tuned_parameters(backend):
    settings = _settings(backend_asr=backend, model_asr="m", asr_vad="enabled")

    assert settings.silero_parameters == TUNED_SILERO_PARAMETERS


@pytest.mark.parametrize("slug", sorted(MODEL_SLUGS))
def test_an_explicit_threshold_overrides_only_the_slug_threshold(slug):
    settings = _settings(model_asr=slug, asr_vad_threshold=0.5)

    assert settings.silero_parameters == replace(TUNED_SILERO_PARAMETERS, threshold=0.5)
    assert settings.asr_vad_threshold == pytest.approx(0.5, abs=1e-9)


def test_an_explicit_threshold_from_env_overrides_the_slug_threshold(monkeypatch):
    monkeypatch.setenv("CORO_ASR_VAD_THRESHOLD", "0.6")

    settings = _settings(model_asr="parakeet-tdt-0.6b-v3")

    assert settings.silero_parameters.threshold == pytest.approx(0.6, abs=1e-9)
    assert settings.silero_parameters.speech_pad_ms == pytest.approx(300.0, abs=1e-9)


@pytest.mark.parametrize("backend", ["onnx-asr", "faster-whisper", "onnx-canary-split"])
def test_a_raw_model_resolves_auto_to_disabled(backend):
    settings = _settings(backend_asr=backend, model_asr="nemo-parakeet-tdt-0.6b-v3")

    assert settings.asr_vad == "disabled"


@pytest.mark.parametrize("slug", sorted(MODEL_SLUGS))
def test_an_explicit_value_overrides_the_slug_default(slug):
    """The oracle is the slug's own default: the explicit value is its opposite."""
    default = MODEL_SLUGS[slug]["asr_vad"]
    opposite = "disabled" if default == "enabled" else "enabled"

    settings = _settings(model_asr=slug, asr_vad=opposite)

    assert settings.asr_vad != default


def test_explicit_auto_follows_the_slug():
    settings = _settings(model_asr="parakeet-tdt-0.6b-v3", asr_vad="auto")

    assert settings.asr_vad == "enabled"


def test_settings_read_from_env(monkeypatch):
    monkeypatch.setenv("CORO_MODEL_ASR", "parakeet-tdt-0.6b-v3")
    monkeypatch.setenv("CORO_ASR_VAD", "disabled")
    monkeypatch.setenv("CORO_ASR_VAD_THRESHOLD", "0.3")
    settings = _settings()

    assert settings.asr_vad == "disabled"
    assert settings.asr_vad_threshold == pytest.approx(0.3, abs=1e-9)


@pytest.mark.parametrize("value", ["on", "true", ""])
def test_selector_is_strict(value: str):
    with pytest.raises(ValidationError):
        _settings(asr_vad=value)


# MARK: onnx-asr VAD aliases on Parakeet
def test_parakeet_resolves_to_enabled_at_its_slug_threshold():
    settings = _settings(model_asr="parakeet-tdt-0.6b-v3")

    assert settings.asr_vad == "enabled"
    assert settings.asr_vad_threshold == pytest.approx(0.35, abs=1e-9)


def test_explicit_onnx_vad_enables_vad_segmentation_for_a_raw_model():
    settings = _settings(backend_asr="onnx-asr", model_asr="m", asr_onnx_vad="enabled")

    assert settings.asr_vad == "enabled"


def test_explicit_onnx_vad_disables_the_parakeet_default_under_auto():
    settings = _settings(model_asr="parakeet-tdt-0.6b-v3", asr_onnx_vad="disabled")

    assert settings.asr_vad == "disabled"


def test_explicit_vad_segmentation_wins_over_explicit_onnx_vad():
    parakeet = {"model_asr": "parakeet-tdt-0.6b-v3", "asr_vad": "disabled"}

    with_alias = _settings(**parakeet, asr_onnx_vad="enabled")

    assert _resolved(with_alias) == _resolved(_settings(**parakeet))


def test_explicit_onnx_vad_threshold_sets_the_vad_segmentation_threshold():
    settings = _settings(model_asr="parakeet-tdt-0.6b-v3", asr_onnx_vad_threshold=0.4)

    assert settings.asr_vad_threshold == pytest.approx(0.4, abs=1e-9)


def test_explicit_vad_segmentation_threshold_wins_over_onnx_vad_threshold():
    settings = _settings(
        model_asr="parakeet-tdt-0.6b-v3",
        asr_onnx_vad_threshold=0.4,
        asr_vad_threshold=0.6,
    )

    assert settings.asr_vad_threshold == pytest.approx(0.6, abs=1e-9)


# MARK: Deprecated onnx-asr VAD aliases (#153, issue 04b)
def _resolved(settings: ServerSettings) -> tuple:
    return (settings.asr_vad, settings.asr_vad_threshold)


@pytest.mark.parametrize(
    ("alias", "new"),
    [
        ({"asr_onnx_vad": "enabled"}, {"asr_vad": "enabled"}),
        (
            {"asr_onnx_vad": "enabled", "asr_onnx_vad_threshold": 0.3},
            {"asr_vad": "enabled", "asr_vad_threshold": 0.3},
        ),
        ({"asr_onnx_vad": "disabled"}, {"asr_vad": "disabled"}),
    ],
)
def test_on_onnx_asr_the_alias_resolves_like_the_new_setting(alias, new):
    raw = {"backend_asr": "onnx-asr", "model_asr": "m"}

    assert _resolved(_settings(**raw, **alias)) == _resolved(_settings(**raw, **new))


@pytest.mark.parametrize(
    "overrides",
    [
        {"model_asr": "whisper-large-v3"},
        {"model_asr": "whisper-large-v3-turbo", "asr_vad": "disabled"},
        {"model_asr": "canary-1b-v2", "asr_vad": "disabled"},
    ],
)
def test_the_alias_does_not_turn_vad_segmentation_on_for_other_backends(overrides):
    settings = _settings(**overrides, asr_onnx_vad="enabled", asr_onnx_vad_threshold=0.3)

    assert settings.asr_vad == "disabled"
    assert settings.asr_vad_threshold == pytest.approx(0.35, abs=1e-9)


def test_the_new_threshold_wins_over_the_alias_threshold():
    settings = _settings(
        backend_asr="onnx-asr",
        model_asr="m",
        asr_onnx_vad="enabled",
        asr_onnx_vad_threshold=0.3,
        asr_vad_threshold=0.6,
    )

    assert settings.asr_vad_threshold == pytest.approx(0.6, abs=1e-9)


def test_the_aliases_read_from_env(monkeypatch):
    monkeypatch.setenv("CORO_ASR_ONNX_VAD", "enabled")
    monkeypatch.setenv("CORO_ASR_ONNX_VAD_THRESHOLD", "0.3")
    settings = _settings(backend_asr="onnx-asr", model_asr="m")

    assert _resolved(settings) == ("enabled", 0.3)


def test_the_alias_flags_resolve_like_the_new_flags(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    raw = ["--backend-asr", "onnx-asr", "--model-asr", "m"]

    alias = build_settings_from_cli(
        [*raw, "--asr-onnx-vad", "enabled", "--asr-onnx-vad-threshold", "0.3"]
    )
    new = build_settings_from_cli(
        [
            *raw,
            "--asr-vad",
            "enabled",
            "--asr-vad-threshold",
            "0.3",
        ]
    )

    assert _resolved(alias) == _resolved(new)
