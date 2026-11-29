"""The deprecated onnx-asr VAD settings at the ASR Backend Adapter Factory (#153, issue 04b).

On onnx-asr each alias builds like the VAD Segmentation setting it stands for
and logs its deprecation; on every other backend it is ignored with a warning.
No real ASR model is loaded: the tests give the factory in-memory provider
builders.
"""

from __future__ import annotations

import logging

import pytest

from coro.backends.asr.factory import build_asr_adapter, warn_ignored_asr_settings
from coro.settings import ServerSettings
from support.fake_backend_builders import ConfiguredASR, load_configured_asr_builder


def _build(settings: ServerSettings) -> ConfiguredASR:
    adapter = build_asr_adapter(settings, load_builder=load_configured_asr_builder)
    assert isinstance(adapter, ConfiguredASR)
    return adapter


def _build_logging(settings: ServerSettings, caplog) -> ConfiguredASR:
    with caplog.at_level(logging.WARNING, logger="coro.backends.asr.factory"):
        return _build(settings)


def test_on_onnx_asr_the_alias_builds_like_the_new_setting_and_logs_the_deprecation(caplog):
    alias = ServerSettings(
        _env_file=None, backend_asr="onnx-asr", model_asr="m", asr_onnx_vad="enabled"
    )
    new = ServerSettings(_env_file=None, backend_asr="onnx-asr", model_asr="m", asr_vad="enabled")

    assert _build_logging(alias, caplog) == _build(new)
    assert "CORO_ASR_ONNX_VAD is deprecated" in caplog.text
    assert "CORO_ASR_VAD" in caplog.text


def test_the_alias_threshold_logs_its_own_deprecation(caplog):
    settings = ServerSettings(
        _env_file=None,
        model_asr="parakeet-tdt-0.6b-v3",
        asr_onnx_vad_threshold=0.3,
    )

    _build_logging(settings, caplog)

    assert settings.asr_vad_threshold == pytest.approx(0.3, abs=1e-9)
    assert "CORO_ASR_ONNX_VAD_THRESHOLD is deprecated" in caplog.text


def test_the_new_setting_builds_without_a_deprecation(caplog):
    settings = ServerSettings(
        _env_file=None, backend_asr="onnx-asr", model_asr="m", asr_vad="enabled"
    )

    _build_logging(settings, caplog)

    assert "deprecated" not in caplog.text


def test_when_both_are_set_the_new_setting_wins_and_the_warning_names_both(caplog):
    settings = ServerSettings(
        _env_file=None,
        backend_asr="onnx-asr",
        model_asr="m",
        asr_onnx_vad="enabled",
        asr_vad="disabled",
    )

    _build_logging(settings, caplog)

    assert "CORO_ASR_ONNX_VAD and CORO_ASR_VAD are both set" in caplog.text


@pytest.mark.parametrize(
    ("overrides", "provider"),
    [
        ({"model_asr": "whisper-large-v3"}, "faster-whisper"),
        ({"model_asr": "canary-1b-v2", "asr_vad": "disabled"}, "onnx-canary-split"),
    ],
)
def test_on_other_backends_the_alias_is_ignored_with_a_warning(overrides, provider, caplog):
    settings = ServerSettings(_env_file=None, **overrides, asr_onnx_vad="enabled")

    assert _build_logging(settings, caplog).provider == provider
    assert settings.asr_vad == "disabled"
    assert f"CORO_ASR_ONNX_VAD='enabled' is ignored by the '{provider}'" in caplog.text
    assert "deprecated" not in caplog.text


def test_the_vad_segmentation_threshold_is_honoured_by_every_backend():
    settings = ServerSettings(
        _env_file=None, model_asr="whisper-large-v3-turbo", asr_vad_threshold=0.4
    )
    assert warn_ignored_asr_settings(settings) == []
