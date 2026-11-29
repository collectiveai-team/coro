# Per-Slug VAD Segmentation Default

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

`CORO_ASR_VAD` takes `auto`, `enabled` or `disabled`, with `auto` as the default. `CORO_ASR_VAD_THRESHOLD` is the Silero speech probability threshold, 0.5 by default, the same as onnx-asr's default.

Under `auto`, the Model Slug decides. Each entry of `MODEL_SLUGS` (`coro/settings/selection.py`, ADR 0020) has an `asr_vad` value:

| Slug | Default | Silero parameters |
| --- | --- | --- |
| `canary-1b-v2` | `enabled` (`enabled` from issue 06b, `disabled` from the AMI update until the span and decode fixes) | tuned |
| `parakeet-tdt-0.6b-v3` | `enabled` | tuned |
| `whisper-large-v3-turbo` | `enabled` (was `disabled` until issue 06b) | tuned |
| `whisper-large-v3` | `disabled` | tuned |

The sections "Update: defaults for Canary and Whisper", "Update: Silero parameters for meetings, and defaults after AMI" and "Update: Canary on VAD Segmentation after the span and decode fixes" below record the changes. The tuned Silero parameters are threshold 0.35, padding 300 ms, maximum Speech Span 28 s and merge gap 2 s.

A raw `model_asr` resolves `auto` to `disabled`. `ServerSettings.resolve_model_slug` resolves the value next to the slug, because the slug is replaced by the model id after validation. After validation the field holds `enabled` or `disabled`, never `auto`.

Canary and Whisper stay disabled until issue 06b of #153 measures them with VAD Segmentation on every backend.

### onnx-asr VAD carries VAD Segmentation for now

Only the `onnx-asr` backend applies VAD Segmentation in this phase, through onnx-asr VAD. On that backend, the resolved value sets `asr_onnx_vad`, and the threshold sets `asr_onnx_vad_threshold`. On every other backend, `enabled` logs a warning at startup and has no effect.

`CORO_ASR_ONNX_VAD` keeps working. On `onnx-asr`, an explicit `CORO_ASR_ONNX_VAD` decides while `CORO_ASR_VAD` is `auto`; an explicit `enabled` or `disabled` for `CORO_ASR_VAD` wins over it. For the threshold, an explicit `CORO_ASR_VAD_THRESHOLD` wins, then an explicit `CORO_ASR_ONNX_VAD_THRESHOLD`. A VAD that `CORO_ASR_ONNX_VAD` turns on with neither threshold set keeps onnx-asr's own default, as before. `coro/settings/vad_segmentation.py` holds these rules.

### ASR Fingerprint

The ASR Fingerprint (ADR 0016) has no new entry. On `onnx-asr`, `asr_onnx_vad` and `asr_onnx_vad_threshold` record whether onnx-asr VAD is in use and its threshold, as they did before. Every configuration with VAD Segmentation disabled keeps its key. Parakeet keys change once, because `auto` turns onnx-asr VAD on; the new key equals that of the explicit configuration `CORO_ASR_ONNX_VAD=enabled` with threshold 0.5.

## Consequences

onnx-asr VAD lowers Transcription Throughput. On one development machine, Parakeet on GPU had a Transcription Throughput of 41 with onnx-asr VAD against 114 without. A deployment that runs Parakeet and needs the previous capacity sets `CORO_ASR_VAD=disabled`.

The default slug, `canary-1b-v2`, is unchanged.

## Update: VAD Segmentation on every backend (#153, issue 04a)

`coro/backends/asr/vad_segmentation.py` adds the VAD Segmentation ASR Adapter, so `enabled` now applies on every backend and the startup warning is gone. `build_asr_adapter_stack` builds, outermost first: `CachingASRAdapter`, VAD Segmentation, `LazyASRAdapter`, the backend adapter. Silero runs on CPU. On `onnx-asr`, while `asr_onnx_vad` is `enabled` after resolution (Parakeet by default), onnx-asr VAD keeps carrying VAD Segmentation and the wrapper is not added, so the two never stack.

When the wrapper is added, the ASR Fingerprint records `asr_vad`, its threshold and the `onnx-asr` version. When it is not, nothing is added, so the keys above do not change.

## Update: the onnx-asr VAD settings are deprecated (#153, issue 04b)

`CORO_ASR_ONNX_VAD` and `CORO_ASR_ONNX_VAD_THRESHOLD` (and `--asr-onnx-vad`, `--asr-onnx-vad-threshold`) are deprecated aliases of `CORO_ASR_VAD` and `CORO_ASR_VAD_THRESHOLD`. This replaces the rules of the section "onnx-asr VAD carries VAD Segmentation for now":

- An alias applies only on `onnx-asr`, only when the operator set it, and only when the setting it stands for is not set. It then sets that setting.
- When both are set, the new setting wins.
- On every other backend the aliases have no effect; the ignored-setting warning of `coro/backends/asr/factory.py` reports them.
- Each alias used on `onnx-asr` logs one warning when the ASR adapter is built: a deprecation warning, or, when both are set, a warning that names both.
- An unset threshold is 0.5. A VAD turned on by `CORO_ASR_ONNX_VAD` with no threshold now gets 0.5 instead of `None`; onnx-asr's Silero default is 0.5 (`onnx_asr/models/silero.py`), so predictions do not change.

The ASR Fingerprint records the resolved threshold, so `CORO_ASR_ONNX_VAD=enabled` with no threshold now has the same key as `parakeet-tdt-0.6b-v3` and as `CORO_ASR_VAD=enabled` on `onnx-asr`: one key for onnx-asr VAD at 0.5. The window cache entries of that one configuration, written under the `None` key, are no longer read.

On `onnx-asr`, a resolved `enabled` still uses onnx-asr VAD, for Parakeet and for any other model, until issue 05.

## Update: batched Speech Spans, and Parakeet on VAD Segmentation (#153, issue 05)

VAD Segmentation sends the Speech Spans of a window to the adapter in batches of up to 8 when the adapter implements `transcribe_pcm_batch`. `PROVIDER_DECODES_BATCH` in `coro/backends/asr/factory.py` lists those providers, `onnx-asr` and `onnx-canary-split`, so `LazyASRAdapter` offers the batch method before the model loads. Each batch takes one admission and gets the window's prompt; the chained prompt of issue 04a applies only to adapters that decode one Speech Span per call. `onnx-canary-split` decodes a batch with one `recognize_batch` call, then aligns each Speech Span, and applies the alignment fallback and the INT8 retry, on its own.

onnx-asr VAD is removed. `coro/backends/asr/onnx_asr.py` no longer calls `with_vad`, and its builder has no `vad_enabled` or `vad_threshold` parameter. On `onnx-asr`, a resolved `enabled` now adds the VAD Segmentation ASR Adapter, as on every other backend, for Parakeet and for any other model. The deprecated aliases keep setting `asr_vad` and its threshold as described above. After validation, `asr_onnx_vad` and `asr_onnx_vad_threshold` keep the values the operator gave.

The ASR Fingerprint no longer records `asr_onnx_vad` and `asr_onnx_vad_threshold`, so every `onnx-asr` key changes once. Parakeet keys record `asr_vad`, its threshold and the `onnx-asr` version, as the other backends do with VAD Segmentation enabled.

The Transcription Throughput and the dropped words of Parakeet with VAD Segmentation against onnx-asr VAD on the issue 01 telephone sets were not measured for this change.

## Update: defaults for Canary and Whisper (#153, issue 06b)

`canary-1b-v2` and `whisper-large-v3-turbo` now default to `enabled`; `whisper-large-v3` stays `disabled`. This replaces "Canary and Whisper stay disabled until issue 06b" in the Decision and "The default slug, `canary-1b-v2`, is unchanged" in the Consequences: a zero-configuration deployment now runs VAD Segmentation.

The rule: a slug is enabled if, on both telephone sets of issue 01, dropped words are at most 0.5% and WER is no more than 0.005 above the same slug without VAD Segmentation. Otherwise it is disabled.

The only measurements are on the FLEURS long-form telephone set, on GPU, with the prototype of `.scratch/issue-153-speech-segmentation/evidence.md` (dropped words of 7347):

| Slug | Result labels | Dropped words | WER | Wall time, s |
| --- | --- | --- | --- | --- |
| `canary-1b-v2` | `fl-cn-tel` → `fl-cn-tel-af-segvad` | 403 → 0 | 0.108 → 0.065 | not recorded → 970.1 |
| `whisper-large-v3-turbo` | `fl-fw-tel` → `fl-fw-tel-segvad` | 73 → 0 | 0.058 → 0.062 | 160.7 → 597.8 |

The Canary run used the prototype with the alignment fallback (`I153_ALIGN_FALLBACK=1`). The Whisper run reused the window prompt for every Speech Span, not the chained prompt of issue 04a. On this set, Canary passes the rule, and Whisper turbo passes it with WER 0.004 above the run without VAD Segmentation. VAD Segmentation made Whisper turbo 3.7 times slower on this set, on one development machine.

The decision per slug:

- `canary-1b-v2`: `enabled`, from the FLEURS telephone numbers.
- `whisper-large-v3-turbo`: `enabled`, from the FLEURS telephone numbers.
- `whisper-large-v3`: `disabled`. It was not measured, so the rule cannot pass.

Not measured: the VoxPopuli continuous-speech set and the second telephone set of issue 01, Whisper with the chained prompt of issue 04a, and the alternative of re-decoding a window with VAD Segmentation only when it returns under 1 word per second. The rule asks for both telephone sets; the decision applies it to the FLEURS set alone.

The ASR Fingerprint of `canary-1b-v2` and `whisper-large-v3-turbo` changes once: their default keys now equal those of the explicit configuration `CORO_ASR_VAD=enabled`. A deployment that needs the previous decode time or keys sets `CORO_ASR_VAD=disabled`.

## Update: Silero parameters for meetings, and defaults after AMI (#153)

On 8 AMI English meetings of 600 s (10319 reference words), Silero at onnx-asr's defaults (threshold 0.5, padding 30 ms, minimum silence 100 ms, maximum Speech Span 20 s) cut each 30 s window into a median of 10 Speech Spans of 1.3 s and left 19.9% of the reference speech outside its Speech Spans. On the FLEURS long-form set the median was 7 Speech Spans of 2.7 s. With those parameters VAD Segmentation raised the AMI WER of every slug measured, for example Parakeet on telephone audio from 0.199 to 0.235.

Silero parameters are now configurable. `SileroParameters` in `coro/settings/selection.py` holds the threshold, the padding, the maximum Speech Span and the merge gap; `coro/backends/asr/silero_segmenter.py` passes the first three to onnx-asr's `segment_batch` and then merges consecutive Speech Spans separated by at most the merge gap, as long as the merged Speech Span is no longer than the maximum Speech Span. onnx-asr's minimum silence (100 ms) and minimum speech (250 ms) are unchanged.

The tuned parameters, variant A of the evidence, are threshold 0.35, padding 300 ms, maximum Speech Span 28 s and merge gap 2 s. They leave 2.8% of the AMI reference speech outside Speech Spans, against 19.9%. Each entry of `MODEL_SLUGS` has a `silero_parameters` value; every slug uses the tuned parameters, so an operator who enables VAD Segmentation on a slug that defaults to `disabled` gets them too. A raw `model_asr` with VAD Segmentation enabled also uses the tuned parameters, because they gave a lower WER than onnx-asr's defaults on both corpora for Parakeet and Whisper turbo. `CORO_ASR_VAD_THRESHOLD`, when set, replaces the threshold of the slug and keeps its other parameters; when it is not set, the slug's threshold applies, and the setting holds that value after validation. This replaces the threshold default of 0.5 in the Decision.

Telephone audio, WER / dropped words / Transcription Throughput (RTFx), on one development machine with an RTX 3070 Laptop GPU. AMI: 8 clips, 10319 words, English. FLEURS long-form: 6 items, 7243 words, Spanish. "seg" is VAD Segmentation with onnx-asr's Silero defaults, "A" with the tuned parameters, "B" decodes the whole window and decodes it again with VAD Segmentation only when it returns under 1 word per second of Speech Span time. `.scratch/issue-153-speech-segmentation/evidence.md` records the runs.

| Model | Mode | FLEURS | AMI |
| --- | --- | --- | --- |
| parakeet | no VAD Segmentation | 0.201 / 513 / 133 | 0.199 / 439 / 132 |
| parakeet | seg | 0.087 / 0 / 66 | 0.235 / 612 / 65 |
| parakeet | A | 0.081 / 58 / 74 | 0.199 / 539 / 43 |
| parakeet | B | 0.168 / 349 / 84 | 0.199 / 439 / 57 |
| canary | no VAD Segmentation | 0.109 / 318 / 18 | 0.275 / 450 / 26 |
| canary | seg | 0.079 / 0 / 26 | 0.303 / 526 / 22 |
| canary | A | not run | first clip took 2691 s, run stopped |
| canary | B | 0.104 / 273 / 17 | 0.275 / 450 / 24 |
| whisper-turbo | no VAD Segmentation | 0.071 / 73 / 31 | 0.262 / 481 / 25 |
| whisper-turbo | seg | 0.078 / 0 / 10 | 0.310 / 460 / 6 |
| whisper-turbo | A | 0.060 / 8 / 22 | 0.271 / 469 / 23 |
| whisper-turbo | B | 0.071 / 73 / 28 | 0.277 / 481 / 23 |

The decision per slug:

- `parakeet-tdt-0.6b-v3`: `enabled` with the tuned parameters. FLEURS WER goes from 0.201 to 0.081 and AMI WER stays at 0.199. Transcription Throughput goes from 133 to 74 on FLEURS and from 132 to 43 on AMI.
- `whisper-large-v3-turbo`: `enabled` with the tuned parameters. FLEURS WER goes from 0.071 to 0.060 and dropped words from 73 to 8; AMI WER goes from 0.262 to 0.271, an increase of 0.009 that this decision accepts for the FLEURS gain. Transcription Throughput goes from 31 to 22 on FLEURS and from 25 to 23 on AMI.
- `canary-1b-v2`: `disabled`. This reverts the issue 06b decision for Canary. With the tuned parameters the first AMI clip took 2691 s: on Speech Spans of up to 28 s the Canary decoder ran on to its limit of 1024 tokens (`max_sequence_length`), and the CPU INT8 retries decoded those Speech Spans again. Canary stays disabled until a cap on decode length makes the tuned parameters safe and A is measured on AMI and FLEURS.
- `whisper-large-v3`: `disabled`. It was not measured.

Variant B is rejected: it decoded again 5 of 133 FLEURS windows for Parakeet, 1 for Canary and none of 171 AMI windows for Parakeet, so it kept most of the dropped words that VAD Segmentation removes.

The default slug, `canary-1b-v2`, again runs without VAD Segmentation, and its ASR Fingerprint returns to the key it had before issue 06b.

When the VAD Segmentation ASR Adapter wraps the backend, the ASR Fingerprint records every Silero parameter: `asr_vad_threshold`, `asr_vad_speech_pad_ms`, `asr_vad_max_span_seconds` and `asr_vad_merge_gap_seconds`, next to `asr_vad` and the `onnx-asr` version. Speech Spans found with tuned and with default parameters never share a key. The keys of Parakeet and Whisper turbo with VAD Segmentation change once. Configurations with VAD Segmentation disabled keep their keys.

## Update: Canary on VAD Segmentation after the span and decode fixes (#153)

Commit `76a468a` drops invalid Silero Speech Spans and caps the Canary decode length per item. With those fixes, variant A was measured for Canary on both telephone sets, on GPU, on the development machine of the previous section (run3 of `.scratch/issue-153-speech-segmentation/evidence.md`). WER / dropped words / Transcription Throughput (RTFx), without VAD Segmentation → with the tuned parameters:

| Model | FLEURS | AMI |
| --- | --- | --- |
| canary | 0.109 / 318 / 18 → 0.067 / 0 / 27 | 0.275 / 450 / 26 → 0.278 / 484 / 15 |
| parakeet | A: 0.081 / 58 | A: 0.199 / 539 |
| whisper-turbo | A: 0.060 / 8 | A: 0.273 / 469 |

Parakeet and Whisper turbo in run3 match their variant A rows of the previous section, so the fixes did not change their transcripts.

`canary-1b-v2` now defaults to `enabled` with the tuned parameters. This replaces the `disabled` decision for Canary in the previous section. FLEURS WER goes from 0.109 to 0.067 and dropped words from 318 to 0. AMI WER goes from 0.275 to 0.278, 0.003 above the run without VAD Segmentation, within the 0.005 of the issue 06b rule. AMI Transcription Throughput goes from 26 to 15, and FLEURS from 18 to 27.

The absolute limit of the issue 06b rule, dropped words at most 0.5%, cannot hold on AMI for any slug: without VAD Segmentation the slugs already drop 4.2% to 4.7% of the AMI reference words, because the references contain overlapping speech. On AMI the dropped words are compared with the same slug without VAD Segmentation: 450 → 484 for Canary.

The default slug, `canary-1b-v2`, runs VAD Segmentation again, and its default ASR Fingerprint equals that of the explicit configuration `CORO_ASR_VAD=enabled`. A deployment that needs the previous Transcription Throughput or keys sets `CORO_ASR_VAD=disabled`.

## Update: named VAD Segmentation

This ADR and the code first called the feature Speech Segmentation, with the settings `CORO_ASR_SPEECH_SEGMENTATION` and `CORO_ASR_SPEECH_SEGMENTATION_THRESHOLD`. Before any release, the feature became VAD Segmentation and the settings `CORO_ASR_VAD` and `CORO_ASR_VAD_THRESHOLD`, with no alias for the old names. `CORO_ASR_ONNX_VAD` and `CORO_ASR_ONNX_VAD_THRESHOLD` stay deprecated aliases of the new settings. The Speech Segmenter port and the Speech Span keep their names: they name the detector and the range it finds.

## Update: per-request VAD Segmentation overrides

`POST /v1/audio/transcriptions` (form fields), `POST /v1/listen` and `WebSocket /v1/listen` (query parameters) accept `coro_vad` (`enabled` or `disabled`) and `coro_vad_threshold` (between 0 and 1 exclusive), next to the ASR Windowing overrides of #152. A request that leaves them out gets `CORO_ASR_VAD` and `CORO_ASR_VAD_THRESHOLD`. A request changes only the threshold; the padding, the maximum Speech Span and the merge gap stay the Model Slug's.

The shared ASR Adapter stack does not change. `coro/backends/asr/vad_request_stack.py` builds, for a request whose options change the tokens, an adapter of its own: the shared backend adapter, wrapped by VAD Segmentation with the request's threshold when it is enabled, then by an ASR Window Cache over the shared store. Every threshold shares one Silero model, through `SpeechSegmenter.with_threshold`. On a server with VAD Segmentation disabled, Silero loads on the first request that enables it.

That request's ASR Window Cache uses the ASR Fingerprint of the server configuration with the request's options, so its keys equal those of a server started with the same `CORO_ASR_VAD` and `CORO_ASR_VAD_THRESHOLD`. A request whose options match the server's, or that sets only a threshold while VAD Segmentation is off, keeps the server's keys. Server Warmup, `/metrics` and admission are unchanged: every request reaches the same backend adapter.
