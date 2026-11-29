"""Per-request VAD Segmentation overrides on the vendor endpoints.

The app starts with its real ASR Adapter stack and ASR Window Cache over an
in-memory backend adapter that hears one word 0.1 s into what it is given, and
an in-memory Speech Segmenter whose one Speech Span starts 0.5 s into a window.
A word at 0.6 s shows that VAD Segmentation ran; a word at 0.1 s that it did not.
"""

# botica: ignore-file[test-through-interface] -- requests go through the HTTP endpoints; the
# assertions read the in-memory backend adapter and Speech Segmenters this file builds

from __future__ import annotations

import json

import pytest
from starlette.testclient import TestClient

from coro.app import create_app
from coro.backends.asr import factory as asr_factory
from coro.backends.asr import silero_segmenter
from coro.core.models import TranscriptToken
from coro.settings import ServerSettings
from coro.settings.selection import SileroParameters
from support.adapters import RecordingASR
from support.factories import make_wav
from support.speech_segmenter import FixedSpeechSegmenter

UPLOAD = make_wav(frames=40000)
WHOLE_WINDOW_BYTES = 80000
SPAN = (8000, 24000)
SPAN_BYTES = 32000
WITH_VAD = [0.6]
WITHOUT_VAD = [0.1]
VAD_ON_BY_DEFAULT = "whisper-large-v3-turbo"
VAD_OFF_BY_DEFAULT = "whisper-large-v3"


@pytest.fixture
def backend(monkeypatch) -> RecordingASR:
    """Serve the ASR Backend Adapter Factory one RecordingASR."""
    asr = RecordingASR([TranscriptToken(start=0.1, end=0.4, text=" hola", probability=1.0)])
    monkeypatch.setattr(asr_factory, "build_asr_adapter", lambda settings, **options: asr)
    return asr


@pytest.fixture
def segmenters(monkeypatch) -> list[FixedSpeechSegmenter]:
    """Serve the Silero builder in-memory Speech Segmenters, keeping each one built."""
    built: list[FixedSpeechSegmenter] = []

    def build(device: str = "auto", *, parameters: SileroParameters) -> FixedSpeechSegmenter:
        built.append(FixedSpeechSegmenter([SPAN], threshold=parameters.threshold))
        return built[-1]

    monkeypatch.setattr(silero_segmenter, "build_silero_speech_segmenter", build)
    return built


@pytest.fixture
def client_for(tmp_path, backend, segmenters, undetectable_filesystem):
    """Start an app for a Model Slug, with the ASR Window Cache on and no warmup."""
    clients: list[TestClient] = []

    def start(model_asr: str) -> TestClient:
        settings = ServerSettings(
            _env_file=None,
            model_asr=model_asr,
            warmup="disabled",
            asr_cache="enabled",
            asr_cache_dir=str(tmp_path / "cache"),
        )
        clients.append(TestClient(create_app(settings)).__enter__())
        return clients[-1]

    yield start
    for client in clients:
        client.__exit__(None, None, None)


def _openai(client: TestClient, **fields: str):
    return client.post(
        "/v1/audio/transcriptions",
        files={"file": ("call.wav", UPLOAD, "audio/wav")},
        data={"response_format": "verbose_json", **fields},
    )


def _openai_starts(client: TestClient, **fields: str) -> list[float]:
    response = _openai(client, **fields)
    assert response.status_code == 200, response.text
    return [word["start"] for word in response.json()["words"]]


def _deepgram(client: TestClient, query: str):
    return client.post(f"/v1/listen{query}", content=UPLOAD, headers={"Content-Type": "audio/wav"})


def _websocket_starts(client: TestClient, query: str) -> list[float]:
    with client.websocket_connect(f"/v1/listen{query}") as ws:
        for _ in range(3):
            ws.send_bytes(b"\x00\x00" * 16000)
        ws.send_text(json.dumps({"type": "CloseStream"}))
        frames = [json.loads(ws.receive_text())]
        while frames[-1]["type"] != "Metadata":
            frames.append(json.loads(ws.receive_text()))
    return [frame["start"] for frame in frames if frame["type"] == "Results"]


class TestOverrideApplies:
    def test_without_overrides_the_server_setting_applies(self, client_for, backend):
        assert _openai_starts(client_for(VAD_ON_BY_DEFAULT)) == WITH_VAD
        assert backend.window_sizes == [SPAN_BYTES]

    def test_disabled_decodes_the_whole_window(self, client_for, backend):
        assert _openai_starts(client_for(VAD_ON_BY_DEFAULT), coro_vad="disabled") == WITHOUT_VAD
        assert backend.window_sizes == [WHOLE_WINDOW_BYTES]

    def test_an_override_does_not_change_later_requests(self, client_for, backend):
        client = client_for(VAD_ON_BY_DEFAULT)
        _openai_starts(client, coro_vad="disabled")

        assert _openai_starts(client) == WITH_VAD

    def test_enabled_loads_silero_on_the_first_request_that_asks(self, client_for, segmenters):
        client = client_for(VAD_OFF_BY_DEFAULT)
        assert _openai_starts(client) == WITHOUT_VAD
        assert segmenters == []

        assert _openai_starts(client, coro_vad="enabled") == WITH_VAD
        assert _openai_starts(client, coro_vad="enabled", coro_vad_threshold="0.6") == WITH_VAD
        assert len(segmenters) == 1

    def test_the_threshold_reaches_the_speech_segmenter(self, client_for, segmenters):
        _openai_starts(client_for(VAD_ON_BY_DEFAULT), coro_vad_threshold="0.6")

        assert [segmenter.threshold for segmenter in segmenters] == [0.35]
        assert segmenters[0].thresholds == [0.6]

    def test_deepgram_takes_the_overrides_as_query_parameters(self, client_for, backend):
        response = _deepgram(client_for(VAD_OFF_BY_DEFAULT), "?coro_vad=enabled")

        assert response.status_code == 200
        words = response.json()["results"]["channels"][0]["alternatives"][0]["words"]
        assert [word["start"] for word in words] == WITH_VAD

    def test_the_websocket_takes_coro_vad_as_a_query_parameter(self, client_for):
        starts = _websocket_starts(client_for(VAD_OFF_BY_DEFAULT), "?coro_vad=enabled")

        assert starts == WITH_VAD

    def test_the_websocket_takes_coro_vad_threshold_as_a_query_parameter(
        self, client_for, segmenters
    ):
        _websocket_starts(client_for(VAD_ON_BY_DEFAULT), "?coro_vad_threshold=0.5")

        assert segmenters[0].thresholds == [0.5]


class TestWindowCacheKeys:
    def test_each_threshold_has_its_own_entries(self, client_for, backend):
        client = client_for(VAD_ON_BY_DEFAULT)
        for threshold in ("0.6", "0.7", "0.6"):
            _openai_starts(client, coro_vad_threshold=threshold)

        assert len(backend.window_sizes) == 2

    def test_disabled_is_keyed_apart_from_the_server_setting(self, client_for, backend):
        client = client_for(VAD_ON_BY_DEFAULT)
        _openai_starts(client)
        _openai_starts(client, coro_vad="disabled")
        _openai_starts(client, coro_vad="disabled")

        assert backend.window_sizes == [SPAN_BYTES, WHOLE_WINDOW_BYTES]

    def test_a_request_without_overrides_keeps_the_server_keys(self, client_for, backend):
        client = client_for(VAD_ON_BY_DEFAULT)
        _openai_starts(client)
        _openai_starts(client, coro_vad_threshold="0.6")
        _openai_starts(client)
        _openai_starts(client, coro_vad="enabled", coro_vad_threshold="0.35")

        assert len(backend.window_sizes) == 2

    def test_the_threshold_does_not_split_keys_while_vad_is_off(self, client_for, backend):
        client = client_for(VAD_OFF_BY_DEFAULT)
        _openai_starts(client)
        _openai_starts(client, coro_vad_threshold="0.6")

        assert backend.window_sizes == [WHOLE_WINDOW_BYTES]


INVALID = [
    ({"coro_vad": "maybe"}, "coro_vad"),
    ({"coro_vad_threshold": "0"}, "coro_vad_threshold"),
    ({"coro_vad_threshold": "1"}, "coro_vad_threshold"),
]


class TestInvalidOverrides:
    @pytest.mark.parametrize(("fields", "param"), INVALID)
    def test_openai_returns_a_400_naming_the_parameter(self, client_for, backend, fields, param):
        response = _openai(client_for(VAD_ON_BY_DEFAULT), **fields)

        assert response.status_code == 400
        assert response.json()["error"]["param"] == param
        assert backend.window_sizes == []

    @pytest.mark.parametrize(("fields", "param"), INVALID)
    def test_deepgram_returns_a_400_naming_the_parameter(self, client_for, fields, param):
        query = "?" + "&".join(f"{name}={value}" for name, value in fields.items())

        response = _deepgram(client_for(VAD_ON_BY_DEFAULT), query)

        assert response.status_code == 400
        assert param in response.json()["err_msg"]

    @pytest.mark.parametrize(
        "query", ["?coro_vad=maybe", "?coro_vad_threshold=1.5", "?coro_vad_threshold=abc"]
    )
    def test_the_websocket_refuses_before_audio(self, client_for, query):
        with client_for(VAD_ON_BY_DEFAULT).websocket_connect(f"/v1/listen{query}") as ws:
            frame = json.loads(ws.receive_text())

        assert frame["type"] == "Error"
        assert frame["description"] == "Invalid VAD override"
