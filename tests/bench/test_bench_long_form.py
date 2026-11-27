"""Tests for the long-form Spanish workload materialiser.

Rows come from an in-memory source; audio goes through the real ffmpeg, which
CI installs as a runtime dependency.
"""

from __future__ import annotations

import gzip
import itertools
import json
import wave
from pathlib import Path

import pytest

from coro.bench.cli import parse_args
from coro.bench.cli_spanish import prepare_long_form_workload
from coro.bench.long_form import (
    LICENCES_NAME,
    LONG_FORM_PRESETS,
    MANIFEST_NAME,
    materialize_long_form_preset,
)
from coro.bench.long_form_sources import parse_session_segments
from support.long_form import fleurs_source, voxpopuli_source


def _manifest(out_dir: Path) -> dict:
    return json.loads((out_dir / MANIFEST_NAME).read_text(encoding="utf-8"))


def _wav_format(path: Path) -> tuple[int, int, int, int]:
    with wave.open(str(path), "rb") as handle:
        return (
            handle.getframerate(),
            handle.getnchannels(),
            handle.getsampwidth(),
            handle.getnframes(),
        )


def _gaps(item: dict) -> list[float]:
    segments = item["segments"]
    return [
        round(after["start_seconds"] - before["end_seconds"], 3)
        for before, after in itertools.pairwise(segments)
    ]


def test_presets_cover_both_sets_in_both_variants():
    assert LONG_FORM_PRESETS == (
        "read-wideband",
        "read-telephone",
        "continuous-wideband",
        "continuous-telephone",
    )


def test_unknown_preset_names_the_known_ones(tmp_path: Path):
    with pytest.raises(ValueError, match="read-wideband"):
        materialize_long_form_preset("read-radio", tmp_path, source=fleurs_source())


class TestReadSpeech:
    def test_materialisation_is_deterministic_from_the_seed(self, tmp_path: Path):
        first = materialize_long_form_preset(
            "read-wideband", tmp_path / "a", items=2, source=fleurs_source()
        )
        second = materialize_long_form_preset(
            "read-wideband", tmp_path / "b", items=2, source=fleurs_source()
        )

        assert _manifest(first)["items"] == _manifest(second)["items"]
        assert (first / "read-wideband-001.wav").read_bytes() == (
            second / "read-wideband-001.wav"
        ).read_bytes()

    def test_gaps_lie_within_the_seeded_range(self, tmp_path: Path):
        out_dir = materialize_long_form_preset(
            "read-wideband", tmp_path, items=2, source=fleurs_source()
        )

        gaps = [gap for item in _manifest(out_dir)["items"] for gap in _gaps(item)]
        assert len(gaps) == 10
        assert min(gaps) >= 0.3
        assert max(gaps) <= 1.0
        assert len(set(gaps)) > 1

    def test_items_use_one_reading_per_id_in_dataset_order(self, tmp_path: Path):
        out_dir = materialize_long_form_preset(
            "read-wideband", tmp_path, items=2, source=fleurs_source()
        )

        ids = [
            seg["source_item_id"]
            for item in _manifest(out_dir)["items"]
            for seg in item["segments"]
        ]
        assert ids == [f"f{index}" for index in range(12)]

    def test_items_reach_the_item_length(self, tmp_path: Path):
        out_dir = materialize_long_form_preset(
            "read-wideband", tmp_path, items=2, source=fleurs_source()
        )

        lengths = [item["audio_seconds"] for item in _manifest(out_dir)["items"]]
        assert [600 < length < 606 for length in lengths] == [True, True]


class TestContinuousSpeech:
    def test_segments_keep_their_original_offsets_within_a_run(self, tmp_path: Path):
        out_dir = materialize_long_form_preset(
            "continuous-wideband", tmp_path, items=2, source=voxpopuli_source()
        )

        first = _manifest(out_dir)["items"][0]["segments"]
        assert [seg["source_item_id"] for seg in first] == ["s1-0", "s1-1", "s1-2"]
        assert [seg["start_seconds"] for seg in first] == [0.0, 202.5, 403.0]
        assert [seg["source_start_seconds"] for seg in first] == [100.0, 302.5, 503.0]

    def test_runs_stop_at_other_splits_and_long_pauses(self, tmp_path: Path):
        out_dir = materialize_long_form_preset(
            "continuous-wideband", tmp_path, items=2, source=voxpopuli_source()
        )

        second = _manifest(out_dir)["items"][1]["segments"]
        assert [seg["source_item_id"] for seg in second] == ["s2-0", "s2-1", "s1-4", "s1-5"]
        run_gap = second[2]["start_seconds"] - second[1]["end_seconds"]
        assert 0.3 <= run_gap <= 1.0
        assert second[3]["start_seconds"] - second[2]["end_seconds"] == pytest.approx(
            1.25, abs=1e-3
        )

    def test_reference_stm_carries_one_line_per_segment(self, tmp_path: Path):
        out_dir = materialize_long_form_preset(
            "continuous-wideband", tmp_path, items=2, source=voxpopuli_source()
        )

        lines = (out_dir / "continuous-wideband-000.ref.stm").read_text().splitlines()
        assert lines[1].split(maxsplit=5)[3:] == ["202.500", "400.000", "texto de s1-1"]


class TestTelephoneVariant:
    def test_round_trip_keeps_length_and_rate(self, tmp_path: Path):
        wideband = materialize_long_form_preset(
            "continuous-wideband", tmp_path, items=2, source=voxpopuli_source()
        )
        telephone = materialize_long_form_preset(
            "continuous-telephone", tmp_path, items=2, source=voxpopuli_source()
        )

        assert _wav_format(telephone / "continuous-telephone-000.wav") == _wav_format(
            wideband / "continuous-wideband-000.wav"
        )

    def test_reference_times_match_the_wideband_item(self, tmp_path: Path):
        wideband = materialize_long_form_preset(
            "read-wideband", tmp_path, items=1, source=fleurs_source()
        )
        telephone = materialize_long_form_preset(
            "read-telephone", tmp_path, items=1, source=fleurs_source()
        )

        assert (telephone / "read-telephone-000.ref.stm").read_text().replace(
            "read-telephone-000", "ID"
        ) == (wideband / "read-wideband-000.ref.stm").read_text().replace("read-wideband-000", "ID")


class TestLicences:
    def test_read_speech_names_fleurs(self, tmp_path: Path):
        out_dir = materialize_long_form_preset(
            "read-wideband", tmp_path, items=1, source=fleurs_source()
        )

        licences = (out_dir / LICENCES_NAME).read_text(encoding="utf-8")
        assert "FLEURS (es_419, test split)" in licences
        assert "CC-BY-4.0" in licences
        assert "seed 153" in licences

    def test_continuous_speech_names_voxpopuli(self, tmp_path: Path):
        out_dir = materialize_long_form_preset(
            "continuous-telephone", tmp_path, items=2, source=voxpopuli_source()
        )

        licences = (out_dir / LICENCES_NAME).read_text(encoding="utf-8")
        assert "VoxPopuli (Spanish, ASR test split)" in licences
        assert "CC0-1.0" in licences
        assert "8 kHz mu-law" in licences


def test_materialised_preset_is_reused_without_a_source(tmp_path: Path):
    out_dir = materialize_long_form_preset(
        "read-wideband", tmp_path, items=1, source=fleurs_source()
    )

    assert materialize_long_form_preset("read-wideband", tmp_path, items=1, no_download=True) == (
        out_dir
    )


def test_cli_preset_selects_the_materialised_clips_dir(tmp_path: Path):
    out_dir = materialize_long_form_preset(
        "read-wideband", tmp_path, items=1, source=fleurs_source()
    )
    root = str(tmp_path)
    args = parse_args(
        [
            *("quality", "--long-form-preset", "read-wideband", "--long-form-root", root),
            *("--long-form-limit", "1", "--no-download"),
        ]
    )

    prepare_long_form_workload(args)

    assert args.clips_dir == out_dir


def test_voxpopuli_metadata_gives_hf_audio_ids_and_original_offsets():
    header = "id_|session_id|split|start_time|end_time|original_text\n"
    rows = [
        "es_20100615-21:30:17_23|20100615-0900-PLENARY-14|test|12.5|20.0|Señor Presidente\n",
        "es_20100615-21:30:17_24|20100615-0900-PLENARY-14|test|21.0|25.0| \n",
    ]
    metadata = gzip.compress((header + "".join(rows)).encode("utf-8"))

    segments = parse_session_segments(metadata)

    assert [(s.audio_id, s.split, s.start_seconds, s.end_seconds) for s in segments] == [
        ("20100615-0900-PLENARY-14-es_20100615-21:30:17_23", "test", 12.5, 20.0),
        ("20100615-0900-PLENARY-14-es_20100615-21:30:17_24", "test-untranscribed", 21.0, 25.0),
    ]
