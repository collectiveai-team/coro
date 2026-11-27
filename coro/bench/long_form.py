"""Long-form Spanish workload: about 600 s recordings for the dropped-words metric.

Two sets, each in a wideband and a telephone variant, so four presets:

- ``read-*``: FLEURS ``es_419`` test, one reading per FLEURS id, joined in
  dataset order with seeded gaps of 0.3 to 1.0 s.
- ``continuous-*``: VoxPopuli Spanish test, runs of consecutive segments of one
  session placed at their original offsets, so pauses inside a run come from
  the speakers (see ``bench.long_form_layout``).

The telephone variant passes every wideband item through an 8 kHz mu-law
channel and back to 16 kHz, and keeps its Reference STM times.

A materialised preset is a ``--clips-dir`` of ``(<item_id>.wav,
<item_id>.ref.stm)`` pairs plus ``long-form.json`` and ``LICENCES.md``. Item
ids start with the preset key, never with a ``bench.spanish`` corpus key, so
published-WER calibration ignores them.
"""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

from coro.bench.long_form_build import build_set_items, read_manifest_items, write_reference_stm
from coro.bench.long_form_sources import HfLongFormSource, LongFormSource
from coro.bench.models.long_form import LongFormItem, LongFormManifest, LongFormSet
from coro.bench.models.spanish import CorpusManifest, SpanishCorpus
from coro.bench.spanish import SPANISH_CORPORA
from coro.bench.utils.audio_clips import telephone_round_trip

SEED = 153
MANIFEST_NAME = "long-form.json"
LICENCES_NAME = "LICENCES.md"
VARIANTS = ("wideband", "telephone")

LONG_FORM_SETS: dict[str, LongFormSet] = {
    "read": LongFormSet(
        key="read",
        corpus="fleurs",
        layout="readings",
        items=6,
        item_seconds=600.0,
        description="FLEURS es_419 test read speech, one reading per id, seeded 0.3-1.0 s gaps.",
    ),
    "continuous": LongFormSet(
        key="continuous",
        corpus="voxpopuli",
        layout="sessions",
        items=6,
        item_seconds=600.0,
        description=(
            "VoxPopuli Spanish test continuous speech: consecutive segments of one "
            "session at their original offsets, runs joined with seeded 0.3-1.0 s gaps."
        ),
    ),
}

LONG_FORM_PRESETS: tuple[str, ...] = tuple(
    f"{set_key}-{variant}" for set_key in LONG_FORM_SETS for variant in VARIANTS
)

__all__ = [
    "LICENCES_NAME",
    "LONG_FORM_PRESETS",
    "LONG_FORM_SETS",
    "MANIFEST_NAME",
    "SEED",
    "materialize_long_form_preset",
    "render_licences",
]


def _split_preset(preset_key: str) -> tuple[LongFormSet, str]:
    set_key, _, variant = preset_key.rpartition("-")
    if set_key not in LONG_FORM_SETS or variant not in VARIANTS:
        known = ", ".join(LONG_FORM_PRESETS)
        raise ValueError(f"Unknown long-form preset {preset_key!r}; known presets: {known}")
    return LONG_FORM_SETS[set_key], variant


def _corpus_manifest(corpus: SpanishCorpus, requested: int, materialised: int) -> CorpusManifest:
    return CorpusManifest(
        key=corpus.key,
        name=corpus.name,
        role="long-form source",
        licence=corpus.licence,
        licence_url=corpus.licence_url,
        homepage=corpus.homepage,
        hf_dataset=corpus.hf_dataset,
        hf_config=corpus.hf_config,
        hf_split=corpus.hf_split,
        single_speaker=True,
        notes=corpus.notes,
        requested=requested,
        materialised=materialised,
    )


def render_licences(manifest: LongFormManifest) -> str:
    """Render the source licence record shipped beside a long-form preset."""
    block = manifest.source_corpus
    return "\n".join(
        [
            "# Long-form Spanish workload: source licences",
            "",
            f"Preset: `{manifest.preset}` ({manifest.variant}, seed {manifest.seed})",
            "",
            "| Source corpus | Licence | Source | Items |",
            "|---|---|---|---:|",
            f"| {block.name} | [{block.licence}]({block.licence_url}) | "
            f"[{block.hf_dataset}]({block.homepage}) | {len(manifest.items)} |",
            "",
            manifest.description,
            "",
            "The telephone variant passes each recording through an 8 kHz mu-law "
            "channel and back to 16 kHz.",
            "",
        ]
    )


def _manifest_is_current(path: Path, preset_key: str, items: int) -> bool:
    if not path.exists():
        return False
    manifest = json.loads(path.read_text(encoding="utf-8"))
    return (
        manifest.get("preset") == preset_key
        and manifest.get("seed") == SEED
        and manifest.get("items_requested") == items
    )


def _write_manifest(out_dir: Path, manifest: LongFormManifest) -> None:
    (out_dir / MANIFEST_NAME).write_text(
        json.dumps(asdict(manifest), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / LICENCES_NAME).write_text(render_licences(manifest), encoding="utf-8")


def _telephone_items(
    wideband_dir: Path, items: list[LongFormItem], preset_key: str, out_dir: Path
) -> list[LongFormItem]:
    """Write the telephone copy of every wideband item under its own item id."""
    out: list[LongFormItem] = []
    for index, item in enumerate(items):
        item_id = f"{preset_key}-{index:03d}"
        telephone_round_trip(wideband_dir / f"{item.item_id}.wav", out_dir / f"{item_id}.wav")
        write_reference_stm(item_id, item.segments, out_dir)
        out.append(replace(item, item_id=item_id))
    return out


def _build_items(
    preset_key: str, root: Path, count: int, source: LongFormSource | None
) -> list[LongFormItem]:
    """Build the items of one preset into ``root / preset_key``."""
    long_form_set, variant = _split_preset(preset_key)
    out_dir = root / preset_key
    out_dir.mkdir(parents=True, exist_ok=True)
    if variant == "wideband":
        corpus = SPANISH_CORPORA[long_form_set.corpus]
        return build_set_items(
            long_form_set, corpus, source or HfLongFormSource(), count, SEED, preset_key, out_dir
        )
    wideband_dir = materialize_long_form_preset(
        f"{long_form_set.key}-wideband", root, items=count, source=source
    )
    wideband = json.loads((wideband_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    return _telephone_items(
        wideband_dir, read_manifest_items(wideband["items"]), preset_key, out_dir
    )


def materialize_long_form_preset(
    preset_key: str,
    root: Path,
    *,
    items: int | None = None,
    no_download: bool = False,
    source: LongFormSource | None = None,
) -> Path:
    """Materialise a long-form preset and return its ``--clips-dir``.

    Idempotent: a preset whose manifest matches the seed and item count is
    reused. The telephone variant is built from the wideband variant of the
    same set, which is materialised first when missing.

    Args:
        preset_key: One of :data:`LONG_FORM_PRESETS`.
        root: Directory holding one subdirectory per materialised preset.
        items: Override the set's item count.
        no_download: Fail instead of fetching anything over the network.
        source: Where rows come from; the Hugging Face export by default.

    Returns:
        The clips directory for the preset.

    """
    long_form_set, variant = _split_preset(preset_key)
    count = items if items is not None else long_form_set.items
    out_dir = root / preset_key
    if _manifest_is_current(out_dir / MANIFEST_NAME, preset_key, count):
        return out_dir
    if no_download:
        raise RuntimeError(
            f"Long-form preset {preset_key!r} is not materialised under {out_dir} "
            "(and --no-download was set). Re-run without --no-download."
        )

    built = _build_items(preset_key, root, count, source)
    corpus = SPANISH_CORPORA[long_form_set.corpus]
    manifest = LongFormManifest(
        preset=preset_key,
        variant=variant,
        layout=long_form_set.layout,
        description=long_form_set.description,
        seed=SEED,
        items_requested=count,
        item_seconds=long_form_set.item_seconds,
        source_corpus=_corpus_manifest(corpus, count, sum(len(i.segments) for i in built)),
        items=built,
    )
    _write_manifest(out_dir, manifest)
    return out_dir
