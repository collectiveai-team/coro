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
| `canary-1b-v2` | `disabled` |
| `parakeet-tdt-0.6b-v3` | `enabled` |
| `whisper-large-v3-turbo` | `disabled` |
| `whisper-large-v3` | `disabled` |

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
