# ASR + diarization benchmark leaderboard

Backend/model leaderboard for the full **transcription + diarization** pipeline,
produced with `coro-bench`. Use it to pick a backend; reproduce it on your
own data before trusting absolute numbers.

> **Read the caveats.** These runs are a **small AMI English sample** on one
> laptop GPU. They are a *relative* signal, not an absolute quality verdict —
> reproduce on data that matches your domain/language (the bench ships loaders
> for AMI, VoxConverse, and a public Spanish set; see *Reproduce* below).

## Hardware & setup

- GPU: **RTX 3070 Laptop (8 GB)**, CPU: loaded laptop CPU.
- Diarization: **NeMo Sortformer** (`nvidia/diar_streaming_sortformer_4spk-v2`,
  CC-BY-4.0 — see the README *Model licensing* table).
- Pipeline: `full-memory`. ASR precision: **fp16** on GPU, **fp32** on CPU.
- `--reps 2`; quality scored from rep 1, performance averaged across reps.

> **RTFx numbers are only comparable within a table.** Every table below is
> labelled with its clip length, diarization state and device, because those
> three conditions move RTFx by more than an order of magnitude — see
> [Reading the throughput tables](#reading-the-throughput-tables).

## Metrics

- **ORC-WER** — speaker-agnostic word error (meeteval greedy ORC-WER); *norm* =
  punctuation stripped + whitespace collapsed. **Lower is better.** This is the
  headline ASR-quality number.
- **DER** — Diarization Error Rate (meeteval `md_eval_22`, i.e. NIST
  `md-eval-22.pl`). **Lower is better.** Only meaningful when diarization is on and
  the reference is multi-speaker. Full scoring protocol:

  | | value |
  |---|---|
  | collar | **0 s** |
  | overlapping speech | **scored** (`regions="all"`) |
  | UEM | none — the whole recording is scored |
  | reference | AMI manual annotation XML, rebased per clip |
  | hypothesis | the **ASR response segments**, speaker-stamped |
  | audio | `{meeting}.Mix-Headset.wav` (the AMI *IHM* condition) |

  **This number is not comparable to published diarization DER**, for two reasons,
  both being tracked. First, the hypothesis timeline comes from ASR segment spans
  rather than from the diarizer, and those spans tile the audio with no silence and
  no overlap — so missed-speech and false-alarm are dominated by ASR segmentation
  and barely move when the diarization model changes. Second, the reference is
  derived from AMI's manual annotation, whose segment boundaries are looser than
  the forced-alignment RTTMs that model cards score against. To compare a
  diarization model against a published figure, score the diarizer's own timeline
  (`coro-bench-diar`, with `--collar 0` for AMI) against a forced-alignment
  reference instead.

  **Do not read the miss / false-alarm split as a property of the model.** Measured
  on identical Sortformer timelines, the same 8 AMI clips give
  false-alarm ÷ missed-detection = 0.26 against this reference and 2.33 against a
  forced-alignment reference. The two disagree about whether the diarizer
  over-detects or under-detects speech. Post-processing parameters — padding,
  minimum durations — are selected from exactly that ratio, so a decomposition
  taken here can select a parameter set that is wrong in sign.
- **WDER** — Word Diarization Error Rate: speaker errors over the words present in
  both transcripts, under MeetEval's cpWER speaker assignment. **Lower is better.**
  Two lanes: `wder` charges an abstention (`-1`, no diarizer coverage) as an error;
  `wder_claimed` excludes abstentions and so measures precision on the labels the
  system actually asserts.

  **A WDER number is meaningless without stating which wire surface produced it.**
  `/v1/audio/transcriptions` returns `diarized_json`, which has no per-word field,
  so the scorer falls back to `segments[].speaker` — a duration-weighted *majority*
  summary. Scoring that surface makes WDER look better while measuring something
  weaker, because the majority label inherits a speaker for words the diarizer never
  covered. Measured on one server, both surfaces, identical audio and identical ASR
  output (6697 scored words, 4638 correct, 2059 substitutions in both):

  | surface | flag | `wder` | `wder_claimed` | abstentions |
  |---|---|---|---|---|
  | `diarized_json` segments summary | *(default)* | 0.1607 | 0.1597 | 8 |
  | `/v1/listen` per-word speakers | `--deepgram` | 0.1786 | **0.1525** | 206 |

  The summary surface reports a *lower total* `wder` and a *higher* error rate on the
  labels it actually claims. **Use `coro-bench quality --deepgram` to measure per-word
  attribution**; the default flag measures the segment summary. See ADR 0014.
- Dropped words: reference words in runs of 8 or more consecutive deletions,
  from a `kaldialign` alignment of the whole Reference STM text against the whole
  Hypothesis STM text on the Normalized Metric Lane (ADR 0011). A run marks a
  stretch of speech the model skipped. `dropped_words` and `dropped_runs` are
  summed over Workload Items and shown next to cpWER in the Normalized Metric Lane
  table. Divide `dropped_words` by the reference word count (cpWER `length`) for a
  rate. Code: `coro/bench/dropped_words.py`.
- **RTFx** — audio seconds ÷ processing wall seconds. **Higher is faster**
  (10× = 10 s of audio per 1 s of compute).
- **Peak VRAM / host RAM** — peak resident during inference (per server process).

## Reading the throughput tables

RTFx is a property of a *measurement*, not of a model. Three conditions change
it by more than an order of magnitude, and every table in this repo now names
all three:

| Condition | Effect on RTFx |
|---|---|
| **Clip length** | Per-request fixed cost (upload, decode, model entry) is amortised over the audio. On 60 s clips it dominates; on 600 s clips it is negligible. This alone explains most of the gap between the 60 s GPU table below and the long-form README table. |
| **Diarization on/off** | RTFx is measured end-to-end over the **Transcription Pipeline**, so a diarization-on number includes Sortformer. Measured cost of turning it on: **5.03× → 3.84×** (−24%) for the default backend on CPU. |
| **Device** | CPU vs GPU, and for `onnx-asr` also the execution provider. |

Two tables in this repo previously disagreed by ~18× on parakeet GPU RTFx
(README `~120×` vs the 6.7× below) with nothing recording why. They were not
measuring the same thing: the README figure is **long-form, ASR-only**, the
table below is **60 s clips with diarization on**. Neither figure is
reproducible from artifacts committed to this repo, so both are now labelled as
historical; the CPU tables below were re-measured for this document and their
artifacts are described in [Measured defaults](#measured-defaults-cpu).

## Leaderboard — GPU, 60 s clips, diarization on *(historical, not reproducible)*

Sample: **5 AMI clips** (`ES2004a`, `IB4001`, `IN1001`, `IS1009a`, `TS3003a`;
60 s each, 300 s total). Sorted by quality (best first). Short clips plus
diarization make these the *lowest* RTFx conditions in this document.

| Backend / model | norm ORC-WER ↓ | DER ↓ | RTFx (GPU) ↑ | Peak VRAM | Peak host RAM |
|---|---:|---:|---:|---:|---:|
| **faster-whisper `large-v3-turbo`** | **0.398** | **0.278** | 18.5× | ~3.0 GB | ~3.0 GB |
| onnx-asr `parakeet-tdt-0.6b-v3` | 0.439 | 0.352 | 6.7× | ~0.8 GB † | ~5.5 GB |
| faster-whisper `small` | 0.452 | 0.371 | **31.1×** | ~1.5 GB | ~3.0 GB |
| faster-whisper `medium` | 0.496 | 0.372 | 16.0× | ~2.8 GB | ~2.9 GB |

† Parakeet VRAM is per-process and **under-reports** onnxruntime's CUDA
allocations; treat it as a lower bound. Its lower RTFx and higher host RAM here
reflect onnx-asr's per-request overhead on short clips — its offline-batched
throughput on long audio is much higher.

**Highlights**
- **`large-v3-turbo` wins on both WER and DER**, fits in ~3 GB VRAM, is
  multilingual, and is the most *robust* — it held up on the hard `IN1001` clip
  where `small`/`medium` collapsed (~0.98 norm ORC-WER).
- `medium` scored *worse* than `small` on this sample — driven by the
  pathological clips; another reason not to over-read a small sample.

## Leaderboard — CPU, 60 s clips, diarization off *(historical, not reproducible)*

Sample: **2 AMI clips** (`IB4001`, `IN1001`; 120 s). int8. Diarization off, so
ORC-WER is still valid but DER/cpWER are not reported. WER here is **not**
comparable to the 5-clip GPU table above.

| Backend / model (int8, CPU) | norm ORC-WER ↓ | RTFx (CPU) ↑ | Peak host RAM |
|---|---:|---:|---:|
| **onnx-asr `parakeet-tdt-0.6b-v3`** | **0.424** | **8.2×** | ~2.1 GB |
| faster-whisper `small` | 0.576 | 2.8× | ~1.5 GB |

## Measured defaults (CPU)

The tables in this section back the current **Server Startup Selection**
defaults. Unlike the historical tables above, every number here comes from one
documented `coro-bench all` run per row.

**Conditions.** `full-memory` pipeline, `CORO_ASR_DEVICE=cpu`, diarization off
unless stated, `--reps 1`, one 600 s-clip **Workload Set** per lane. Server
VRAM delta was 0 on every run — these are **CPU-Only Runs** in substance even
where the harness labels the **Observed Hardware Profile** `cpu+gpu` (an
unrelated process was using the GPU). Absolute WER is inflated on both AMI
lanes: AMI `Mix-Headset` is hard far-field/overlap audio, and the normalizer
strips punctuation only (it does not case-fold or expand numbers). Compare
*within* a column.

### ASR Model Selection — English, AMI

4 × 600 s AMI clips (`IB4001` ×2, `IN1001` ×2; 40 min), diarization off.

| Backend / **ASR Model Selection** | norm ORC-WER ↓ | RTFx ↑ | Loaded PSS | Peak PSS |
|---|---:|---:|---:|---:|
| **onnx-asr `nemo-parakeet-tdt-0.6b-v3`** (default) | **0.5141** | **5.03×** | **2.73 GB** | **3.31 GB** |
| faster-whisper `openai/whisper-medium` | 0.5159 | 0.58× | 3.78 GB | 5.30 GB |

### ASR Model Selection — Spanish, FLEURS

60 × FLEURS `es_419` test utterances (11.9 min, CC-BY-4.0), single-speaker, so
WER only.

| Backend / **ASR Model Selection** | norm WER ↓ | RTFx ↑ | Loaded PSS | Peak PSS |
|---|---:|---:|---:|---:|
| **onnx-asr `nemo-parakeet-tdt-0.6b-v3`** (default) | **0.0579** | **5.06×** | **2.73 GB** | **2.89 GB** |
| faster-whisper `openai/whisper-medium` | 0.0757 | 0.57× | 3.75 GB | 4.07 GB |

**Parakeet is the CPU pick, and the Spanish pick.** English meeting quality is a
wash (−0.2 pp, within noise) but Spanish WER drops **23% relative** and
throughput is **~8.8× higher** at ~1 GB less resident memory. Measured Spanish
WER is above parakeet's published 3.45% FLEURS figure; the normalizer here does
not case-fold, and this measurement predates the **ASR Windowing** overlap fix.

### Quantization: int8 is a memory tool, not a speed tool

Same two lanes, default backend, `CORO_ASR_QUANTIZATION=int8` versus unset.

| Lane | precision | norm WER ↓ | RTFx ↑ | Loaded PSS |
|---|---|---:|---:|---:|
| AMI | fp32 *(default)* | **0.5141** | 5.03× | 2.73 GB |
| AMI | int8 | 0.5318 | 5.06× | **1.65 GB** |
| FLEURS es | fp32 *(default)* | **0.0579** | **5.06×** | 2.73 GB |
| FLEURS es | int8 | 0.0612 | 4.88× | **1.27 GB** |

int8 bought **no throughput** (+0.6% on AMI, −3.6% on Spanish — both inside
run-to-run noise) and cost **3–6% relative WER**, while saving **1.1–1.5 GB** of
resident memory. That is the expected shape for an encoder-heavy transducer:
it is compute-bound, so `DynamicQuantizeLinear` overhead is pure loss, and the
reference host has no VNNI to recover it. Set `CORO_ASR_QUANTIZATION=int8` only
to fit a memory budget, never to go faster.

### Canary default (INT8/INT8): combined quantization + auto-LID gate

`onnx-canary-split` (Canary-1b-v2) is the **default ASR Model Selection** as of
ADR 0019, replacing `onnx-asr`/`parakeet-tdt-0.6b-v3` to fix uncontrollable
per-frame language switching (45 English function-word intrusions across 8/48
windows on this same corpus with the old default; zero with forced-language
Canary — `.scratch/issue-64-language-constrained-asr/findings.md`). The
accepted INT8 encoder and INT8 decoder were each validated against fp32
separately; this table is their first **combined**, single-process,
interleaved measurement, plus the sticky auto-LID arm the new default actually
serves requests through when no `language` is given.

**Corpus.** The standing 48-window mTEDx Spanish longform gate
(`mtedx-HLIJkmy3vy8`, 1341.8 s / 22.4 min, `.tmp/mtedx-drift`), 30 s / 2 s ASR
Windowing. **Method.** Three arms interleaved window-by-window in one process
(not run one arm to completion then the next) so thermal drift hits all arms
equally, via `ASRWindowing._run_window` directly (the same per-window
reconciliation/prompt-carry unit every real pipeline path uses). Host:
`rocinante`, AVX2-class CPU (no VNNI), 16 cores, single process pinned to no
particular core set. Run 2026-09-09, wall-stats log:
`.tmp/logs/mtedx-gate/2026-09-09T17-20-48_wall-stats.log` (peak RSS 7.43 GB for
all three arms' adapters resident simultaneously — not a per-arm figure;
20m31s total wall for all three arms combined). Script:
`.tmp/run_mtedx_gate_canary_default.py`.

| arm | norm cpWER ↓ | RTFx ↑ | LID hit count |
|---|---:|---:|---:|
| fp32/fp32, forced `es` (reference) | 0.0513 | 2.20× | n/a (forced) |
| **INT8/INT8, forced `es`** (default, explicit language) | **0.0526** | **4.45×** | n/a (forced) |
| **INT8/INT8, sticky auto-LID** (default, no language) | **0.0526** | 4.36× | 48/48 detected `es`, 0 misses |

**Thresholds (from the PRD invariants) — both pass:**
- Arm 2 (INT8/INT8 forced) norm cpWER within ±0.002 of 0.0529: **0.0526, Δ=0.0003 — pass.**
- Arm 3 (auto-LID) transcript identical to arm 2 on every window where LID said `es`: **pass** — LID resolved `es` on window 1 (sticky: one detection call fixes the language for the whole request; the pipeline never re-runs detection once resolved) and held it for all 48 windows, and arm 2's and arm 3's full reconciled hypotheses are **byte-identical**.
- Arm 3 detected `es` on all 48 windows: **pass**, 0 misses — no window's decode used any language other than `es`.

**Reading this table.** INT8/INT8 both *reduces* cpWER slightly versus fp32/fp32 on this corpus (0.0526 vs 0.0513 is within run-to-run noise at this scale — 3 fewer or more correct words moves it) while **doubling RTFx** (2.20× → 4.45×), because both quantizations were independently accepted for being small-but-real wins, not neutral trades — unlike `parakeet-tdt-0.6b-v3`'s `int8`, which is a pure memory-for-WER trade with no throughput gain (see above). Auto-LID's per-request one-time detection cost (~55 ms probed in isolation, ticket 01) is invisible at this scale: 4.45× vs 4.36× RTFx (int8-es vs int8-auto) is one extra encoder pass on window 1 amortised over 22.4 minutes of audio, not a per-window tax.

### Diarization Model Selection: Sortformer v2.1 was **not** adopted

A/B over 8 × 600 s AMI clips (80 min, 6 meetings), **ASR Model Selection held
constant**, `CORO_DIARIZATION_DEVICE=cpu`.

| **Diarization Model Selection** | DER ↓ | cpWER ↓ | norm cpWER ↓ | RTFx ↑ |
|---|---:|---:|---:|---:|
| **`nvidia/diar_streaming_sortformer_4spk-v2`** (default) | **0.6218** | **0.6573** | **0.5575** | **3.6–3.8×** |
| `nvidia/diar_streaming_sortformer_4spk-v2.1` | 0.6237 | 0.6599 | 0.5623 | 3.1× |

v2.1's model card reports −38% relative DER on AMI SDM. **That did not
reproduce here.** v2.1 won 5 of 8 clips and lost 3, the pooled result is
marginally *worse* on all three quality metrics, and it ran ~15% slower. The
default therefore stays on v2.

The likely reason is measurement sensitivity, not a claim that v2.1 is a bad
model: in this pipeline the hypothesis speaker turns are derived from ASR
segment spans, so missed-speech (11.24%) and false-alarm (44.19%) are
*identical* across both arms and only the speaker-error term moves (6.75% v2 vs
6.94% v2.1). DER here is dominated by segmentation, which no diarization model
can change. Re-run this A/B after word-level speaker assignment and Sortformer
post-processing tuning land, when DER can actually discriminate.

### Diarization by default: stays off

Decided explicitly rather than by omission. `CORO_BACKEND_DIARIZATION` remains
`none`, so the out-of-the-box server is an **ASR-Only Server**. Measured cost of
switching it on for the default backend on CPU: **5.03× → 3.84× RTFx** (−24%)
and roughly **+1 GB** peak **Process-Tree PSS**, plus a ~500 MB model download
on first start. Against that, streaming Sortformer caps at 4 speakers — a
default that silently mis-attributes 5-speaker audio is worse than a default
that does not claim to attribute at all — and the DER this pipeline currently
produces (0.62) is not a result worth shipping as the default experience.
Revisit once speaker attribution improves. Turning it on is one setting:
`CORO_BACKEND_DIARIZATION=nemo`.

## Other backends

- **onnx-asr `whisper-*`** — *not recommended.* onnx-asr decodes Whisper as
  VAD-chunked 30 s windows (greedy, no long-form context / temperature
  fallback). On `IB4001` it scored ~0.43 norm ORC-WER (vs faster-whisper small's
  0.31) and ran at **~0.33× RT** even on GPU. Use **faster-whisper** for Whisper
  models. (onnx-asr's strength is Parakeet.)
- **onnx-genai `nemotron-…` (streaming)** — a cache-aware **streaming** model for
  low-latency real-time use, not batch throughput (~10× GPU, impractical on CPU).
  Not re-run in this matrix; see the README *Benchmarks* section.

## Suggestions for the end user

- **Default (and the CPU / Spanish pick):** onnx-asr
  `nemo-parakeet-tdt-0.6b-v3` at **fp32** — ~8.8× the throughput of
  `whisper-medium` on CPU, 23% lower Spanish WER, ~1 GB less resident memory.
  Nothing to configure.
- **Best English meeting quality (GPU):** faster-whisper `large-v3-turbo` — best
  WER + DER in the 60 s GPU table, multilingual, ~3 GB VRAM.
- **Max GPU throughput:** faster-whisper `small` (~31× RTFx) when speed matters
  more than the last few WER points.
- **Tight memory budget:** add `CORO_ASR_QUANTIZATION=int8` — it saves
  1.1–1.5 GB but does **not** make the default backend faster and costs 3–6%
  relative WER.
- **Lowest VRAM:** parakeet (but watch host RAM) or faster-whisper `small`.
- **Real-time / streaming:** onnx-genai `nemotron` (cache-aware streaming).
- **Avoid:** running Whisper through the onnx-asr backend — slower and less
  accurate than faster-whisper.

## Reproduce

```bash
# 1) Build clips (gold AMI references):
python -m coro.bench.utils.make_ami_clip IB4001 \
  --ami-root ./amicorpus --start 180 --duration 60 --out-dir clips

# 2) Start a server (pick the backend/model/device), wait for /health ready:
CORO_BACKEND_ASR=faster-whisper CORO_MODEL_ASR=openai/whisper-large-v3-turbo \
CORO_ASR_DEVICE=cuda CORO_ASR_COMPUTE_TYPE=float16 \
CORO_BACKEND_DIARIZATION=nemo CORO_PIPELINE=full-memory \
  coro serve --port 8123

# 3) Run the full benchmark (quality + performance):
coro-bench all --clips-dir clips --server-url http://127.0.0.1:8123 \
  --server-pid <PID> --reps 2 --out-dir run

# 4) (optional) side-by-side ref/hyp alignment viz:
python -m coro.bench.utils.visualize_quality run --alignment tcp cp
```

Other dataset loaders: `make_rttm_clip` (VoxConverse / diarization-only DER).

## Spanish workload set

The Spanish **Workload Set** is built entirely from freely-licensed public
corpora and is wired in as a named preset, the same way the AMI presets are:

| Corpus | Config / split | Licence | Role |
|---|---|---|---|
| [VoxPopuli](https://huggingface.co/datasets/facebook/voxpopuli) | `es` / `test` | [CC0-1.0](https://creativecommons.org/publicdomain/zero/1.0/) | primary |
| [FLEURS](https://huggingface.co/datasets/google/fleurs) | `es_419` / `test` | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) | calibration |
| [Multilingual LibriSpeech](https://huggingface.co/datasets/facebook/multilingual_librispeech) | `spanish` / `test` | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) | calibration |

```bash
coro-bench quality --spanish-preset calibration --spanish-fetch-plan   # cost first
coro-bench quality --spanish-preset all --server-url http://127.0.0.1:8123 --out-dir run
```

Fetching reads the Hugging Face Parquet index and downloads whole row groups
only until the requested item count is met, so a clean checkout reproduces the
same items in the same order. Each materialised preset directory carries a
`LICENCES.md` and a `corpora.json` recording the licence, source dataset and
per-item provenance.

Row group size is the fetch granularity, and it differs sharply per corpus:
MLS ships ~100-row groups (~6 MB), while VoxPopuli and FLEURS ship one very
large group each. Expect roughly **655 MB** (VoxPopuli), **703 MB** (FLEURS) and
**6 MB** (MLS) on first fetch, regardless of item count; everything is cached
afterwards. Always run `--spanish-fetch-plan` first — it reads footers only.

> **Spanish measures WER only.** All three corpora are single-speaker, so the
> Spanish workload set yields **no meaningful DER**. Diarization quality is
> measured on **AMI**, and all diarization decisions remain AMI-driven.

> **Common Voice was removed.** It moved off its previous free distribution
> channel in late 2025 and is no longer reproducibly fetchable; the
> `make_common_voice_clips` utility has been deleted rather than left as a dead
> end.

> **Self-generated references are quarantined.** A **Reference STM** that lives
> under a `benchmark/groundtruth/` tree, or that is named like a **Hypothesis
> STM** (`*.hyp.stm`), is rejected by `coro-bench` (exit code 4). Earlier Spanish
> figures were scored against the system's own output and are void; delete any
> such local tree.

### Long-form Spanish workload

Four presets of 6 Workload Items of about 600 s each, built with seed 153:

| Preset | Source | Layout |
|---|---|---|
| `read-wideband` | FLEURS `es_419` test (CC-BY-4.0) | one reading per FLEURS id, in dataset order, seeded gaps of 0.3 to 1.0 s |
| `continuous-wideband` | VoxPopuli `es` test (CC0-1.0) | consecutive test segments of one session at their original offsets |
| `read-telephone`, `continuous-telephone` | the wideband item | 8 kHz mu-law round trip, back to 16 kHz, same length and Reference STM times |

```bash
coro-bench quality --long-form-preset read-telephone --server-url http://127.0.0.1:8123 --out-dir run
```

The Hugging Face VoxPopuli rows carry neither the session id nor the offsets.
They come from the upstream metadata
`https://dl.fbaipublicfiles.com/voxpopuli/annotations/asr/asr_es.tsv.gz` (about
12 MB, no audio), whose `session_id`, `id_`, `start_time` and `end_time` columns
give the session and the offsets of every segment. A run of consecutive test
segments ends at a segment of another split or of no transcript, or at a pause
over 10 s. The longest such run in the test split lasts 298 s, so no session
gives 600 s on its own: each `continuous-*` item joins the longest runs with
seeded gaps of 0.3 to 1.0 s, and pauses inside a run come from the speakers.

Each preset directory holds `(<item>.wav, <item>.ref.stm)` pairs, `long-form.json`
(source id, offset and text of every clip) and `LICENCES.md`. The telephone
preset builds the wideband preset of its set first. Item ids start with the
preset key, so published-WER calibration ignores them.

### Canary decoder step on CUDA

ADR 0019 records `CORO_ASR_CUDA_DECODER_STEP`. Run of `.tmp/ami/vram_probe.py` on
2026-11-28: RTX 3070 Laptop 8 GB, `canary-1b-v2` defaults, AMI `ES2002a_0_600`
and `ES2003b_0_600` after `telephone_round_trip` (1200 s), process VRAM from
`nvidia-smi` every 0.2 s. The third row loads the INT8 step on CUDA, which no
setting selects.

| Decoder step | VRAM after load | Peak VRAM | Wall |
|---|---:|---:|---:|
| `quantized` | 3582 MiB | 6026 MiB | 178.8 s |
| `fp32-with-quantized-retry` | 4776 MiB | 6786 MiB | 92.6 s |
| fp32, INT8 step on CUDA | 4734 MiB | 6960 MiB | 100.1 s |

### Speech Segmentation per Model Slug

The per-slug defaults of `CORO_ASR_SPEECH_SEGMENTATION` (ADR 0026, #153) come
from two telephone sets (8 kHz mu-law round trip), 30 s / 2 s ASR Windowing,
on an RTX 3070 Laptop 8 GB:

- FLEURS long-form: `es_419` test readings joined with 0.3–1.0 s gaps, 6 items
  of about 600 s, 7243 reference words, Spanish.
- AMI: 8 meeting clips of 600 s (`ES2002a_0_600` … `ES2005b_0_600`), 10319
  reference words, English.

Dropped words are reference words in deletion runs of 8 or more on the
Normalized Metric Lane. Silero parameters: threshold 0.35, padding 300 ms,
Speech Spans up to 28 s, merge gaps up to 2 s.

| Model Slug | Set | WER off → on | Dropped words off → on | RTFx off → on |
|---|---|---:|---:|---:|
| `canary-1b-v2` | FLEURS | 0.109 → 0.067 | 318 → 0 | 18 → 27 |
| `canary-1b-v2` | AMI | 0.275 → 0.278 | 450 → 484 | 26 → 15 |
| `parakeet-tdt-0.6b-v3` | FLEURS | 0.201 → 0.081 | 513 → 58 | 133 → 88 |
| `parakeet-tdt-0.6b-v3` | AMI | 0.199 → 0.199 | 439 → 539 | 132 → 84 |
| `whisper-large-v3-turbo` | FLEURS | 0.071 → 0.060 | 73 → 8 | 31 → 21 |
| `whisper-large-v3-turbo` | AMI | 0.262 → 0.273 | 481 → 469 | 25 → 27 |

With onnx-asr's default Silero parameters (threshold 0.5, padding 30 ms),
Silero left 19.9% of AMI reference speech outside its Speech Spans; the
parameters above leave 2.8%. `whisper-large-v3` is not measured and stays off.

### Published-WER calibration

`fleurs` and `mls` are calibration sets: their aggregate **normalized ORC-WER**
is compared against the published figure for the configured **ASR Model
Selection**. Registered figures:

| Model | FLEURS `es` | MLS `es` | Source |
|---|---:|---:|---|
| `openai/whisper-small` | 5.6% | 7.8% | [Whisper paper](https://arxiv.org/abs/2212.04356), Tables 13 / 10 |
| `openai/whisper-medium` | 3.6% | 5.3% | same |
| `openai/whisper-large` | 3.5% | 5.4% | same |
| `openai/whisper-large-v2` | 3.0% | 4.2% | same |
| `nvidia/parakeet-tdt-0.6b-v3` | 3.45% | 4.39% | [model card](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) |

(`tiny`/`base` are registered too.) A deviation beyond `--calibration-margin`
— default **0.10 absolute WER points, two-sided** — fails the run with exit
code 3, because matching an external figure is the only end-to-end proof that
decoding, ASR windowing, STM conversion, normalization and scoring are free of
systematic error. Treat a large deviation as a harness bug until proven
otherwise. Pass `--no-calibration` to report without failing.

The margin is wide, and **not yet recalibrated**. It was set against a
normalized lane that only stripped ASCII punctuation, so casing and Spanish
punctuation (`¿`, `¡`, `—`) inflated the measured figure. ADR 0011 has since
replaced that lane with the Basic Text Normalizer, which lowercases and maps
every symbol and punctuation category to spaces — so the band can only need to
shrink, but nobody has measured by how much. Tighten it from a real run against
the calibration corpora, not by estimate. Models with no registered figure
report `unregistered` and do not fail the run — inventing a target would defeat
the purpose of the check.

Results are written to `<out-dir>/quality/calibration.json`.

### Reproducing *Measured defaults (CPU)*

Same four steps, with these conditions per row:

- **AMI lane** — 8 × 600 s clips via `make_ami_clip` at
  `IB4001@0`, `IB4001@900`, `IN1001@0`, `IN1001@1200`, `ES2002b@300`,
  `ES2004a@300`, `IS1009a@300`, `TS3003a@300`. The ASR and quantization tables
  use the first four; the diarization A/B uses all eight.
- **Spanish lane** — 60 utterances from the FLEURS `es_419` **test** split
  (CC-BY-4.0), each transcoded to 16 kHz mono WAV with its
  `raw_transcription` as a single-speaker reference STM — the same
  `(<stem>.wav, <stem>.ref.stm)` shape `--spanish-preset fleurs` produces.
- **Server** — `CORO_ASR_DEVICE=cpu`, `CORO_PIPELINE=full-memory`,
  `CORO_BACKEND_DIARIZATION=none` except in the diarization A/B, where it is
  `nemo` with `CORO_DIARIZATION_DEVICE=cpu` and `CORO_MODEL_DIARIZATION` set to
  the arm under test. `--reps 1`.
- **Loaded PSS** is the harness's `baseline_pss_kb` (server with models
  resident, before the request); **Peak PSS** is `peak_pss_kb`.
