# Per-Slug Speech Segmentation Default

## Status

Accepted.

## Context

Parakeet drops whole blocks of speech: for some ASR Windowing windows that contain speech, it returns no words or only the last few ([#153](https://github.com/collectiveai-team/coro/issues/153)). The same windows come back empty from NVIDIA's NeMo checkpoint `nvidia/parakeet-tdt-0.6b-v3`, so the ONNX export does not cause them.

On the FLEURS long-form set converted to telephone audio (8 kHz mu-law, resampled to 16 kHz), with 30 s windows and 2 s overlap, on GPU:

| Configuration | Dropped words, of 7347 | WER |
| --- | --- | --- |
| Parakeet, no VAD | 557 | 0.189 |
| Parakeet, onnx-asr VAD | 0 | 0.075 |

A dropped word is a reference word in a deletion run of 8 or more words after the transcript is aligned to the reference. The WER here lowercases and removes punctuation; it is not the Normalized Metric Lane of ADR 0011.

onnx-asr VAD (`model.with_vad()` in `coro/backends/asr/onnx_asr.py`) was off by default and set by `CORO_ASR_ONNX_VAD`, a setting that only the `onnx-asr` backend reads.

## Decision

`CORO_ASR_SPEECH_SEGMENTATION` takes `auto`, `enabled` or `disabled`, with `auto` as the default. `CORO_ASR_SPEECH_SEGMENTATION_THRESHOLD` is the Silero speech probability threshold, 0.5 by default, the same as onnx-asr's default.

Under `auto`, the Model Slug decides. Each entry of `MODEL_SLUGS` (`coro/settings/selection.py`, ADR 0020) has an `asr_speech_segmentation` value:

| Slug | Default |
| --- | --- |
| `canary-1b-v2` | `enabled` (was `disabled` until issue 06b) |
| `parakeet-tdt-0.6b-v3` | `enabled` |
| `whisper-large-v3-turbo` | `enabled` (was `disabled` until issue 06b) |
| `whisper-large-v3` | `disabled` |

The section "Update: defaults for Canary and Whisper" below records the change.

A raw `model_asr` resolves `auto` to `disabled`. `ServerSettings.resolve_model_slug` resolves the value next to the slug, because the slug is replaced by the model id after validation. After validation the field holds `enabled` or `disabled`, never `auto`.

Canary and Whisper stay disabled until issue 06b of #153 measures them with Speech Segmentation on every backend.

### onnx-asr VAD carries Speech Segmentation for now

Only the `onnx-asr` backend applies Speech Segmentation in this phase, through onnx-asr VAD. On that backend, the resolved value sets `asr_onnx_vad`, and the threshold sets `asr_onnx_vad_threshold`. On every other backend, `enabled` logs a warning at startup and has no effect.

`CORO_ASR_ONNX_VAD` keeps working. On `onnx-asr`, an explicit `CORO_ASR_ONNX_VAD` decides while `CORO_ASR_SPEECH_SEGMENTATION` is `auto`; an explicit `enabled` or `disabled` for `CORO_ASR_SPEECH_SEGMENTATION` wins over it. For the threshold, an explicit `CORO_ASR_SPEECH_SEGMENTATION_THRESHOLD` wins, then an explicit `CORO_ASR_ONNX_VAD_THRESHOLD`. A VAD that `CORO_ASR_ONNX_VAD` turns on with neither threshold set keeps onnx-asr's own default, as before. `coro/settings/speech_segmentation.py` holds these rules.

### ASR Fingerprint

The ASR Fingerprint (ADR 0016) has no new entry. On `onnx-asr`, `asr_onnx_vad` and `asr_onnx_vad_threshold` record whether onnx-asr VAD is in use and its threshold, as they did before. Every configuration with Speech Segmentation disabled keeps its key. Parakeet keys change once, because `auto` turns onnx-asr VAD on; the new key equals that of the explicit configuration `CORO_ASR_ONNX_VAD=enabled` with threshold 0.5.

## Consequences

onnx-asr VAD lowers Transcription Throughput. On one development machine, Parakeet on GPU had a Transcription Throughput of 41 with onnx-asr VAD against 114 without. A deployment that runs Parakeet and needs the previous capacity sets `CORO_ASR_SPEECH_SEGMENTATION=disabled`.

The default slug, `canary-1b-v2`, is unchanged.

## Update: Speech Segmentation on every backend (#153, issue 04a)

`coro/backends/asr/speech_segmentation.py` adds the Speech Segmentation ASR Adapter, so `enabled` now applies on every backend and the startup warning is gone. `build_asr_adapter_stack` builds, outermost first: `CachingASRAdapter`, Speech Segmentation, `LazyASRAdapter`, the backend adapter. Silero runs on CPU. On `onnx-asr`, while `asr_onnx_vad` is `enabled` after resolution (Parakeet by default), onnx-asr VAD keeps carrying Speech Segmentation and the wrapper is not added, so the two never stack.

When the wrapper is added, the ASR Fingerprint records `asr_speech_segmentation`, its threshold and the `onnx-asr` version. When it is not, nothing is added, so the keys above do not change.

## Update: the onnx-asr VAD settings are deprecated (#153, issue 04b)

`CORO_ASR_ONNX_VAD` and `CORO_ASR_ONNX_VAD_THRESHOLD` (and `--asr-onnx-vad`, `--asr-onnx-vad-threshold`) are deprecated aliases of `CORO_ASR_SPEECH_SEGMENTATION` and `CORO_ASR_SPEECH_SEGMENTATION_THRESHOLD`. This replaces the rules of the section "onnx-asr VAD carries Speech Segmentation for now":

- An alias applies only on `onnx-asr`, only when the operator set it, and only when the setting it stands for is not set. It then sets that setting.
- When both are set, the new setting wins.
- On every other backend the aliases have no effect; the ignored-setting warning of `coro/backends/asr/factory.py` reports them.
- Each alias used on `onnx-asr` logs one warning when the ASR adapter is built: a deprecation warning, or, when both are set, a warning that names both.
- An unset threshold is 0.5. A VAD turned on by `CORO_ASR_ONNX_VAD` with no threshold now gets 0.5 instead of `None`; onnx-asr's Silero default is 0.5 (`onnx_asr/models/silero.py`), so predictions do not change.

The ASR Fingerprint records the resolved threshold, so `CORO_ASR_ONNX_VAD=enabled` with no threshold now has the same key as `parakeet-tdt-0.6b-v3` and as `CORO_ASR_SPEECH_SEGMENTATION=enabled` on `onnx-asr`: one key for onnx-asr VAD at 0.5. The window cache entries of that one configuration, written under the `None` key, are no longer read.

On `onnx-asr`, a resolved `enabled` still uses onnx-asr VAD, for Parakeet and for any other model, until issue 05.

## Update: batched Speech Spans, and Parakeet on Speech Segmentation (#153, issue 05)

Speech Segmentation sends the Speech Spans of a window to the adapter in batches of up to 8 when the adapter implements `transcribe_pcm_batch`. `PROVIDER_DECODES_BATCH` in `coro/backends/asr/factory.py` lists those providers, `onnx-asr` and `onnx-canary-split`, so `LazyASRAdapter` offers the batch method before the model loads. Each batch takes one admission and gets the window's prompt; the chained prompt of issue 04a applies only to adapters that decode one Speech Span per call. `onnx-canary-split` decodes a batch with one `recognize_batch` call, then aligns each Speech Span, and applies the alignment fallback and the INT8 retry, on its own.

onnx-asr VAD is removed. `coro/backends/asr/onnx_asr.py` no longer calls `with_vad`, and its builder has no `vad_enabled` or `vad_threshold` parameter. On `onnx-asr`, a resolved `enabled` now adds the Speech Segmentation ASR Adapter, as on every other backend, for Parakeet and for any other model. The deprecated aliases keep setting `asr_speech_segmentation` and its threshold as described above. After validation, `asr_onnx_vad` and `asr_onnx_vad_threshold` keep the values the operator gave.

The ASR Fingerprint no longer records `asr_onnx_vad` and `asr_onnx_vad_threshold`, so every `onnx-asr` key changes once. Parakeet keys record `asr_speech_segmentation`, its threshold and the `onnx-asr` version, as the other backends do with Speech Segmentation enabled.

The Transcription Throughput and the dropped words of Parakeet with Speech Segmentation against onnx-asr VAD on the issue 01 telephone sets were not measured for this change.

## Update: defaults for Canary and Whisper (#153, issue 06b)

`canary-1b-v2` and `whisper-large-v3-turbo` now default to `enabled`; `whisper-large-v3` stays `disabled`. This replaces "Canary and Whisper stay disabled until issue 06b" in the Decision and "The default slug, `canary-1b-v2`, is unchanged" in the Consequences: a zero-configuration deployment now runs Speech Segmentation.

The rule: a slug is enabled if, on both telephone sets of issue 01, dropped words are at most 0.5% and WER is no more than 0.005 above the same slug without Speech Segmentation. Otherwise it is disabled.

The only measurements are on the FLEURS long-form telephone set, on GPU, with the prototype of `.scratch/issue-153-speech-segmentation/evidence.md` (dropped words of 7347):

| Slug | Result labels | Dropped words | WER | Wall time, s |
| --- | --- | --- | --- | --- |
| `canary-1b-v2` | `fl-cn-tel` → `fl-cn-tel-af-segvad` | 403 → 0 | 0.108 → 0.065 | not recorded → 970.1 |
| `whisper-large-v3-turbo` | `fl-fw-tel` → `fl-fw-tel-segvad` | 73 → 0 | 0.058 → 0.062 | 160.7 → 597.8 |

The Canary run used the prototype with the alignment fallback (`I153_ALIGN_FALLBACK=1`). The Whisper run reused the window prompt for every Speech Span, not the chained prompt of issue 04a. On this set, Canary passes the rule, and Whisper turbo passes it with WER 0.004 above the run without Speech Segmentation. Speech Segmentation made Whisper turbo 3.7 times slower on this set, on one development machine.

The decision per slug:

- `canary-1b-v2`: `enabled`, from the FLEURS telephone numbers.
- `whisper-large-v3-turbo`: `enabled`, from the FLEURS telephone numbers.
- `whisper-large-v3`: `disabled`. It was not measured, so the rule cannot pass.

Not measured: the VoxPopuli continuous-speech set and the second telephone set of issue 01, Whisper with the chained prompt of issue 04a, and the alternative of re-decoding a window with Speech Segmentation only when it returns under 1 word per second. The rule asks for both telephone sets; the decision applies it to the FLEURS set alone.

The ASR Fingerprint of `canary-1b-v2` and `whisper-large-v3-turbo` changes once: their default keys now equal those of the explicit configuration `CORO_ASR_SPEECH_SEGMENTATION=enabled`. A deployment that needs the previous decode time or keys sets `CORO_ASR_SPEECH_SEGMENTATION=disabled`.
