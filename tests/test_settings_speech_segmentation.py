"""Speech Segmentation setting resolution (ADR 0026)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from coro.settings import MODEL_SLUGS, ServerSettings
from coro.settings.cli import build_settings_from_cli


def _settings(**overrides) -> ServerSettings:
    return ServerSettings(_env_file=None, **overrides)


@pytest.mark.parametrize("slug", sorted(MODEL_SLUGS))
def test_auto_follows_the_model_slug(slug):
    settings = _settings(model_asr=slug)

    assert settings.asr_speech_segmentation == MODEL_SLUGS[slug]["asr_speech_segmentation"]


def test_only_parakeet_defaults_to_enabled():
    enabled = {s for s, c in MODEL_SLUGS.items() if c["asr_speech_segmentation"] == "enabled"}

    assert enabled == {"parakeet-tdt-0.6b-v3"}


def test_the_default_configuration_resolves_to_disabled():
    assert _settings().asr_speech_segmentation == "disabled"


@pytest.mark.parametrize("backend", ["onnx-asr", "faster-whisper", "onnx-canary-split"])
def test_a_raw_model_resolves_auto_to_disabled(backend):
    settings = _settings(backend_asr=backend, model_asr="nemo-parakeet-tdt-0.6b-v3")

    assert settings.asr_speech_segmentation == "disabled"
    assert settings.asr_onnx_vad == "disabled"


@pytest.mark.parametrize("slug", sorted(MODEL_SLUGS))
def test_an_explicit_value_overrides_the_slug_default(slug):
    """The oracle is the slug's own default: the explicit value is its opposite."""
    default = MODEL_SLUGS[slug]["asr_speech_segmentation"]
    opposite = "disabled" if default == "enabled" else "enabled"

    settings = _settings(model_asr=slug, asr_speech_segmentation=opposite)

    assert settings.asr_speech_segmentation != default


def test_explicit_disabled_turns_off_onnx_asr_vad_for_parakeet():
    settings = _settings(model_asr="parakeet-tdt-0.6b-v3", asr_speech_segmentation="disabled")

    assert settings.asr_onnx_vad == "disabled"


def test_explicit_auto_follows_the_slug():
    settings = _settings(model_asr="parakeet-tdt-0.6b-v3", asr_speech_segmentation="auto")

    assert settings.asr_speech_segmentation == "enabled"


def test_settings_read_from_env(monkeypatch):
    monkeypatch.setenv("CORO_MODEL_ASR", "parakeet-tdt-0.6b-v3")
    monkeypatch.setenv("CORO_ASR_SPEECH_SEGMENTATION", "disabled")
    monkeypatch.setenv("CORO_ASR_SPEECH_SEGMENTATION_THRESHOLD", "0.3")
    settings = _settings()

    assert settings.asr_speech_segmentation == "disabled"
    assert settings.asr_speech_segmentation_threshold == pytest.approx(0.3, abs=1e-9)


@pytest.mark.parametrize("value", ["on", "true", ""])
def test_selector_is_strict(value: str):
    with pytest.raises(ValidationError):
        _settings(asr_speech_segmentation=value)


# MARK: onnx-asr VAD
def test_parakeet_turns_on_onnx_asr_vad_with_the_default_threshold():
    settings = _settings(model_asr="parakeet-tdt-0.6b-v3")

    assert (settings.asr_onnx_vad, settings.asr_onnx_vad_threshold) == ("enabled", 0.5)


def test_explicit_onnx_vad_enables_vad_for_a_raw_model_with_the_default_threshold():
    settings = _settings(backend_asr="onnx-asr", model_asr="m", asr_onnx_vad="enabled")

    assert settings.asr_speech_segmentation == "enabled"
    assert (settings.asr_onnx_vad, settings.asr_onnx_vad_threshold) == ("enabled", 0.5)


def test_explicit_onnx_vad_disables_the_parakeet_default_under_auto():
    settings = _settings(model_asr="parakeet-tdt-0.6b-v3", asr_onnx_vad="disabled")

    assert (settings.asr_speech_segmentation, settings.asr_onnx_vad) == ("disabled", "disabled")


def test_explicit_speech_segmentation_wins_over_explicit_onnx_vad():
    settings = _settings(
        model_asr="parakeet-tdt-0.6b-v3",
        asr_speech_segmentation="disabled",
        asr_onnx_vad="enabled",
    )

    assert (settings.asr_speech_segmentation, settings.asr_onnx_vad) == ("disabled", "disabled")


def test_explicit_onnx_vad_threshold_applies_when_speech_segmentation_enables_vad():
    settings = _settings(model_asr="parakeet-tdt-0.6b-v3", asr_onnx_vad_threshold=0.4)

    assert settings.asr_onnx_vad_threshold == pytest.approx(0.4, abs=1e-9)


def test_explicit_speech_segmentation_threshold_wins_over_onnx_vad_threshold():
    settings = _settings(
        model_asr="parakeet-tdt-0.6b-v3",
        asr_onnx_vad_threshold=0.4,
        asr_speech_segmentation_threshold=0.6,
    )

    assert settings.asr_onnx_vad_threshold == pytest.approx(0.6, abs=1e-9)


def test_onnx_vad_is_untouched_on_a_backend_without_onnx_asr_vad():
    settings = _settings(model_asr="whisper-large-v3-turbo", asr_speech_segmentation="enabled")

    assert (settings.asr_onnx_vad, settings.asr_onnx_vad_threshold) == ("disabled", None)


# MARK: Deprecated onnx-asr VAD aliases (#153, issue 04b)
def _resolved(settings: ServerSettings) -> tuple:
    return (
        settings.asr_speech_segmentation,
        settings.asr_speech_segmentation_threshold,
        settings.asr_onnx_vad,
        settings.asr_onnx_vad_threshold,
    )


@pytest.mark.parametrize(
    ("alias", "new"),
    [
        ({"asr_onnx_vad": "enabled"}, {"asr_speech_segmentation": "enabled"}),
        (
            {"asr_onnx_vad": "enabled", "asr_onnx_vad_threshold": 0.3},
            {"asr_speech_segmentation": "enabled", "asr_speech_segmentation_threshold": 0.3},
        ),
        ({"asr_onnx_vad": "disabled"}, {"asr_speech_segmentation": "disabled"}),
    ],
)
def test_on_onnx_asr_the_alias_resolves_like_the_new_setting(alias, new):
    raw = {"backend_asr": "onnx-asr", "model_asr": "m"}

    assert _resolved(_settings(**raw, **alias)) == _resolved(_settings(**raw, **new))


@pytest.mark.parametrize("slug", ["whisper-large-v3-turbo", "canary-1b-v2"])
def test_the_alias_does_not_turn_speech_segmentation_on_for_other_backends(slug):
    settings = _settings(model_asr=slug, asr_onnx_vad="enabled", asr_onnx_vad_threshold=0.3)

    assert settings.asr_speech_segmentation == "disabled"
    assert settings.asr_speech_segmentation_threshold == pytest.approx(0.5, abs=1e-9)


def test_the_new_threshold_wins_over_the_alias_threshold():
    settings = _settings(
        backend_asr="onnx-asr",
        model_asr="m",
        asr_onnx_vad="enabled",
        asr_onnx_vad_threshold=0.3,
        asr_speech_segmentation_threshold=0.6,
    )

    assert settings.asr_onnx_vad_threshold == pytest.approx(0.6, abs=1e-9)


def test_the_aliases_read_from_env(monkeypatch):
    monkeypatch.setenv("CORO_ASR_ONNX_VAD", "enabled")
    monkeypatch.setenv("CORO_ASR_ONNX_VAD_THRESHOLD", "0.3")
    settings = _settings(backend_asr="onnx-asr", model_asr="m")

    assert _resolved(settings) == ("enabled", 0.3, "enabled", 0.3)


def test_the_alias_flags_resolve_like_the_new_flags(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    raw = ["--backend-asr", "onnx-asr", "--model-asr", "m"]

    alias = build_settings_from_cli(
        [*raw, "--asr-onnx-vad", "enabled", "--asr-onnx-vad-threshold", "0.3"]
    )
    new = build_settings_from_cli(
        [
            *raw,
            "--asr-speech-segmentation",
            "enabled",
            "--asr-speech-segmentation-threshold",
            "0.3",
        ]
    )

    assert _resolved(alias) == _resolved(new)
