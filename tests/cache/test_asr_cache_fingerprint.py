"""Key derivation includes everything that changes a prediction, and nothing else.

Two failure modes matter and they pull in opposite directions. Omitting a
prediction-affecting input serves a result the current configuration would not
produce — a correctness bug that looks like a model regression. Including an
input that only affects rendering destroys hit rate for nothing, which is the
whole point of the feature.

Derivation is a pure function, so both are asserted directly on it.
"""

from __future__ import annotations

import pytest

from coro.cache.fingerprint import (
    CACHE_FORMAT_VERSION,
    asr_fingerprint,
    fingerprint_components,
    runtime_identity,
    window_key,
)
from coro.cache.language_key import normalise_language
from coro.settings import ServerSettings
from coro.settings.vad_segmentation import VadSegmentationOptions

_PCM = b"\x01\x02" * 800


def _settings(**overrides) -> ServerSettings:
    """Default to a stable, non-slug backend/model pair.

    Most of this file's tests care about the fingerprint mechanism, not the
    model slug registry (ticket 06): defaulting to the raw-passthrough form
    keeps quantization fields at their own unset default (None) unless a
    test explicitly overrides one, exactly as before the default ASR Model
    Selection became a quantization-filling slug.
    """
    overrides.setdefault("backend_asr", "onnx-asr")
    overrides.setdefault("model_asr", "m")
    return ServerSettings(_env_file=None, **overrides)


def _fingerprint(**overrides) -> str:
    return asr_fingerprint(_settings(**overrides), honours_prompt=False)


# MARK: Fingerprint Inputs
def test_the_same_configuration_fingerprints_the_same():
    # The CPU runtime version is part of the key: 1.31.1 must not reuse
    # predictions cached under 1.31.0. Changed once in #153 issue 05, when the
    # onnx-asr VAD settings left the fingerprint.
    assert _fingerprint() == "16858ed9612ecb00d4c297009901bdf4"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("backend_asr", "faster-whisper"),
        ("model_asr", "openai/whisper-medium"),
    ],
)
def test_a_prediction_affecting_setting_changes_the_fingerprint(field, value):
    assert _fingerprint(**{field: value}) != _fingerprint()


def test_cpu_and_cuda_fingerprint_differently():
    """Measured: the two devices agree on text but diverge on token probabilities.

    Asserted as ``cpu`` against ``cuda`` rather than against ``auto``, because
    ``auto`` resolves to one of them and would coincide with it on that host.
    """
    assert _fingerprint(asr_device="cpu") != _fingerprint(asr_device="cuda")


def test_quantization_changes_the_fingerprint_for_the_backend_that_honours_it():
    assert _fingerprint(backend_asr="onnx-asr", asr_quantization="int8") != _fingerprint(
        backend_asr="onnx-asr"
    )


def test_decoder_quantization_changes_the_fingerprint_for_the_backend_that_honours_it():
    assert _fingerprint(
        backend_asr="onnx-canary-split", asr_decoder_quantization="dynamic_v1_quint8"
    ) != _fingerprint(backend_asr="onnx-canary-split")


def test_decoder_quantization_is_a_no_op_for_a_provider_that_ignores_it():
    """asr_decoder_quantization only affects onnx-canary-split's decoder_step.onnx."""
    assert _fingerprint(
        backend_asr="onnx-asr", asr_decoder_quantization="dynamic_v1_quint8"
    ) == _fingerprint(backend_asr="onnx-asr")


def test_the_onnx_vad_alias_changes_the_fingerprint_through_vad_segmentation():
    enabled = _fingerprint(backend_asr="onnx-asr", asr_onnx_vad="enabled")
    assert enabled != _fingerprint(backend_asr="onnx-asr")
    assert (
        _fingerprint(backend_asr="onnx-asr", asr_onnx_vad="enabled", asr_onnx_vad_threshold=0.7)
        != enabled
    )


def test_an_onnx_vad_alias_without_effect_does_not_change_the_fingerprint():
    """The aliases only feed asr_vad; a disabled one is not recorded."""
    assert _fingerprint(asr_onnx_vad="disabled", asr_onnx_vad_threshold=0.7) == _fingerprint()


def test_a_setting_the_provider_ignores_does_not_change_the_fingerprint():
    """A no-op knob must not cost a full recomputation of the file."""
    assert _fingerprint(backend_asr="onnx-asr", asr_compute_type="float16") == _fingerprint(
        backend_asr="onnx-asr"
    )


def test_only_canary_fingerprints_include_the_ctc_model_and_its_runtime():
    canary = runtime_identity("onnx-canary-split")
    assert "canary-ctc " in canary
    assert runtime_identity("nemo") in canary
    assert "canary-ctc " not in runtime_identity("onnx-asr")


def test_canary_fingerprints_on_every_device_include_the_word_loop_recovery_rule(monkeypatch):
    import coro.cache.fingerprint as fingerprint

    settings = {"backend_asr": "onnx-canary-split", "asr_device": "cpu"}
    before = _fingerprint(**settings)
    monkeypatch.setattr(fingerprint, "CANARY_WORD_LOOP_RECOVERY_REVISION", "next")

    assert _fingerprint(**settings) != before
    assert "word-loop-recovery " not in runtime_identity("onnx-asr")


@pytest.mark.parametrize(
    ("backend", "changes_key"),
    [("onnx-canary-split", True), ("onnx-asr", False), ("faster-whisper", False)],
)
def test_the_decode_cap_rule_separates_only_canary_window_caches(backend, changes_key, monkeypatch):
    """Per-item EOS and the decode cap change batched Canary outputs (#153, issue 13)."""
    import coro.cache.fingerprint as fingerprint

    settings = {"backend_asr": backend, "asr_device": "cpu"}
    before = _fingerprint(**settings)
    monkeypatch.setattr(fingerprint, "CANARY_DECODE_CAP_REVISION", "next")

    assert (_fingerprint(**settings) != before) == changes_key


@pytest.mark.parametrize(
    ("backend", "changes_key"), [("onnx-canary-split", True), ("onnx-asr", False)]
)
def test_alignment_model_separates_only_canary_window_caches(backend, changes_key):
    original = _fingerprint(backend_asr=backend)
    alternative = _fingerprint(backend_asr=backend, asr_alignment_model="omnilingual-ctc-int8")
    assert (original != alternative) == changes_key


def test_concurrency_settings_do_not_change_the_fingerprint():
    """ASR was measured deterministic under concurrency, so these cannot change output."""
    baseline = _fingerprint()
    assert _fingerprint(asr_max_concurrency=4) == baseline
    assert _fingerprint(asr_max_queue_depth=8) == baseline


def test_response_and_diarization_settings_do_not_change_the_fingerprint():
    """Changing only how results are rendered must still get a full hit."""
    assert _fingerprint(backend_diarization="nemo") == _fingerprint()


def test_the_windowing_geometry_changes_the_fingerprint():
    settings = _settings()
    assert asr_fingerprint(settings, honours_prompt=False, window_seconds=20.0) != asr_fingerprint(
        settings, honours_prompt=False
    )
    assert asr_fingerprint(settings, honours_prompt=False, overlap_seconds=5.0) != asr_fingerprint(
        settings, honours_prompt=False
    )


def test_the_prompt_capability_changes_the_fingerprint():
    """A backend that starts honouring prompts must invalidate, never reuse."""
    settings = _settings()
    assert asr_fingerprint(settings, honours_prompt=True) != asr_fingerprint(
        settings, honours_prompt=False
    )


def test_the_cache_format_version_is_part_of_the_fingerprint():
    components = fingerprint_components(_settings(), honours_prompt=False)
    assert components.cache_format_version == CACHE_FORMAT_VERSION


def test_the_fingerprint_records_a_resolved_device_never_auto():
    """`auto` is not a device: it means CPU on one host and CUDA on another."""
    components = fingerprint_components(_settings(asr_device="auto"), honours_prompt=False)
    assert components.device in {"cpu", "cuda"}


def test_the_fingerprint_records_runtime_and_accelerator_identity():
    """Determinism is not portable across either, so both must be recorded."""
    components = fingerprint_components(_settings(asr_device="cpu"), honours_prompt=False)
    assert components.runtime == runtime_identity(_settings().backend_asr)
    assert components.accelerator == "cpu"


def test_nemo_runtime_identity_covers_torch_and_nemo_toolkit():
    """The PyTorch backend's determinism rides on torch and nemo-toolkit."""
    identity = runtime_identity("nemo")
    assert "torch" in identity
    assert "nemo-toolkit" in identity


# MARK: Language Normalisation
@pytest.mark.parametrize(
    ("left", "right"),
    [("es", " es "), ("es", "ES"), ("es-AR", "es_ar"), (None, ""), (None, "   ")],
)
def test_equivalent_language_spellings_normalise_together(left, right):
    assert normalise_language(left) == normalise_language(right)


def test_distinct_languages_do_not_normalise_together():
    assert normalise_language("es") != normalise_language("en")


# MARK: Window Key
def _key(**overrides) -> str:
    kwargs = {"fingerprint": "fp", "language": "es", "prompt": None, **overrides}
    pcm = kwargs.pop("pcm", _PCM)
    return window_key(pcm, **kwargs)


def test_the_same_window_under_the_same_configuration_keys_the_same():
    # Pinned for the same reason as the fingerprint above.
    assert _key() == "bbede052a59ce646343f243ad5fc84f3e83d01ecff1ea0a5a04903265ee34508"


def test_different_audio_keys_differently():
    assert _key(pcm=_PCM + b"\x00\x00") != _key()


def test_a_different_language_keys_differently():
    assert _key(language="en") != _key()


def test_an_equivalent_language_spelling_keys_the_same():
    assert _key(language="ES") == _key(language="es")


def test_a_different_fingerprint_keys_differently():
    assert _key(fingerprint="other") != _key()


def test_a_prompt_keys_differently_when_it_is_supplied():
    assert _key(prompt="previous words") != _key(prompt=None)


def test_two_different_prompts_key_differently():
    assert _key(prompt="alpha") != _key(prompt="beta")


def test_cuda_decoder_step_changes_the_canary_fingerprint_on_cuda():
    canary = {"backend_asr": "onnx-canary-split", "asr_device": "cuda"}
    assert _fingerprint(**canary, asr_cuda_decoder_step="quantized") != _fingerprint(**canary)


def test_cuda_decoder_step_is_a_no_op_on_cpu():
    canary = {"backend_asr": "onnx-canary-split", "asr_device": "cpu"}
    assert _fingerprint(**canary, asr_cuda_decoder_step="quantized") == _fingerprint(**canary)


# MARK: VAD Segmentation (ADR 0026)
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


def test_vad_segmentation_disabled_records_no_key_of_its_own():
    components = fingerprint_components(_settings(), honours_prompt=False)
    names = [name for name, _ in components.provider_settings]

    assert names == ["asr_quantization"]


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
