<p align="center">
  <img src="https://raw.githubusercontent.com/collectiveai-team/coro/main/assets/coro-logo.png" alt="Coro — OpenAI- and Deepgram-compatible ASR + speaker diarization" style="width:600px; max-width:100%; height:auto;" />
</p>

<p align="center">
  <em>Self-hosted speech-to-text that knows who said what — speaks both the OpenAI and Deepgram API contracts.</em>
</p>

<p align="center">
  <a href="https://github.com/collectiveai-team/coro/releases"><img alt="Release" src="https://img.shields.io/github/v/release/collectiveai-team/coro?logo=github" /></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white" alt="Python 3.12"></a>
  <a href="https://platform.openai.com/docs/api-reference/audio"><img src="https://img.shields.io/badge/API-OpenAI--compatible-412991?logo=openai&logoColor=white" alt="OpenAI-compatible API"></a>
  <a href="https://developers.deepgram.com/reference/speech-to-text-api/listen"><img src="https://img.shields.io/badge/API-Deepgram--compatible-13EF93?logo=deepgram&logoColor=black" alt="Deepgram-compatible API"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
</p>

---

**Source Code**: [https://github.com/collectiveai-team/coro](https://github.com/collectiveai-team/coro)

---

Coro is an embedded ASR + speaker-diarization server that speaks **two industry
API contracts natively** — OpenAI's and Deepgram's. Point the official `openai`
SDK *or* the official `deepgram-sdk` at it and get back typed transcripts that
know *who* said *what*, no custom schema package needed.

Each provider gets its own endpoint implementing that provider's own contract.
Coro never bolts one vendor's data onto another vendor's format:

| you already use | point it at | and you get |
|---|---|---|
| `openai` SDK | `POST /v1/audio/transcriptions` | `Transcription` / `TranscriptionVerbose` / `TranscriptionDiarized`, plus OpenAI-exact SSE |
| `deepgram-sdk` | `POST /v1/listen` | `ListenV1Response` — **a speaker on every word** |
| `deepgram-sdk` | `WebSocket /v1/listen` | live `Results` / `Metadata` frames |

Responses are validated against both vendors' own published SDK types in CI, so
"compatible" is asserted rather than asserted-in-prose.

The name nods to *coro* (Spanish for "chorus") — many voices, transcribed and
attributed to who spoke them.

The key features are:
- **Two native API contracts** — OpenAI *and* Deepgram, each on its own endpoint with its own request shape, defaults and error format; neither is an approximation of the other
- **OpenAI-compatible API** — drop-in `/v1/audio/transcriptions`; clients reuse the official `openai` SDK types (`Transcription` / `TranscriptionVerbose` / `TranscriptionDiarized`) with no custom schema
- **Deepgram-compatible API** — drop-in `POST /v1/listen` and `WebSocket /v1/listen`; the only way to get **per-word speaker labels**, since no OpenAI type has a slot for one
- **Audio *and* video input** — uploads are decoded through ffmpeg, so any container it supports works: audio (`.wav`, `.mp3`, `.m4a`, `.flac`, `.ogg`, …) and video (`.mp4`, `.mkv`, `.mov`, `.webm`, …); the audio track is extracted to 16 kHz mono PCM automatically — same endpoint, same response shapes
- **Pluggable diarization backends** — pick per deployment: NVIDIA NeMo Sortformer (streaming-capable, **≤ 4 speakers**) or pyannote community-1 (batch/whole-file, **handles > 4 speakers**); both attribute every segment to a speaker (`diarized_json`), so you get *who spoke, when, and what*
- **Pluggable ASR backends, picked by slug** — Canary-1b-v2 INT8/INT8 (the default — forces the request language or auto-detects it once per recording and holds it, never switches mid-file), Parakeet (fastest on CPU *and* GPU, strongest raw Spanish WER, but per-frame language switching it cannot be told not to do), Faster-Whisper (best English meeting accuracy, multilingual), or onnx-genai Nemotron (real-time streaming) — `--model-asr canary-1b-v2 | parakeet-tdt-0.6b-v3 | whisper-large-v3-turbo | whisper-large-v3`
- **Two transcription pipelines** — `full-memory` (default) decodes and holds the whole recording in RAM for lowest latency on short/medium clips; `streaming` streams 1 s PCM chunks off disk and spills the growing transcript to a per-request on-disk store, trading a little latency for **flat host RAM on arbitrarily long audio**. Select with `CORO_PIPELINE` / `--pipeline` — see [the pipeline comparison](#two-transcription-pipelines-full-memory-vs-streaming)
- **Streaming both ways** — OpenAI-exact SSE (`transcript.text.delta` / `transcript.text.done` / `[DONE]`) with `stream=true`, *and* a Deepgram-compatible WebSocket at `/v1/listen` that pushes `Results` frames as audio arrives
- **Flat-memory long audio** — the streaming pipeline spills the transcript to disk so host RSS stays flat from 11 s to multi-hour recordings
- **CPU & GPU** — mutually-exclusive `cpu` / `cuda` extras carry the matching `onnxruntime` wheels; multilingual on either
- **Offline transcription** — `coro run FILE` transcribes a local file with no server and no upload, so a multi-gigabyte recording never goes through a socket; your input file is never touched — see [Command-line interface](#command-line-interface)
- **ASR window cache** — opt-in, content-addressed reuse of per-window results, so re-running the same audio skips the model entirely (30 min of audio: 392.8 s → 0.31 s on CPU). Stores digests and tokens, never audio — see [ASR window cache](#asr-window-cache)
- **Run it your way** — ephemeral `uvx`, a standalone `uv tool install` command, or a full `uv sync` dev checkout

## Quickstart

Run the server without installing it into a project, straight from the repo,
using `uvx` (the alias for `uv tool run`). Pick the hardware extra that matches
your machine:

```bash
# CPU-only
uvx --from "coro-asr[cpu]" coro serve --port 8000

# NVIDIA GPU
uvx --from "coro-asr[cuda]" coro serve --port 8000
```

`uvx` builds a throwaway isolated environment and launches the `coro` command —
no `uv sync`/`uv run` and nothing added to your current project. The server now
speaks both the OpenAI and Deepgram transcription contracts at
`http://127.0.0.1:8000/v1`.

Then write a tiny client with the official `openai` SDK, pointing `base_url` at
your Coro server (`api_key` is required by the SDK but ignored by Coro):

```bash
pip install "openai>=2.0.0"     # or: uv pip install "openai>=2.0.0"
```

```python
from openai import OpenAI

# Point the OpenAI client at your Coro server instead of api.openai.com.
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="not-needed")

with open("audio.wav", "rb") as f:
    result = client.audio.transcriptions.create(
        file=f,
        model="whisper-1",  # accepted but ignored; server uses its backend
        response_format="diarized_json",  # json | verbose_json | diarized_json
    )

print(result.text)
for segment in result.segments:  # who spoke, when, and what
    print(f"[{segment.start:.2f}-{segment.end:.2f}] {segment.speaker}: {segment.text}")
```

> **`segments[].speaker` is a summary, not a guarantee.** Segment boundaries come
> from sentence punctuation, never from a speaker change, so a segment can span a
> speaker turn. Its `speaker` is the **duration-weighted majority** of its own
> words — the right label for display, the wrong one to treat as exact for every
> word inside it. For per-word truth use `POST /v1/listen`, which carries a
> speaker on every word; `diarized_json` has no per-word slot. The JSON *shape*
> is unchanged, so no schema diff will flag this. See ADR 0014.

Or hit the endpoint directly with `curl` (the same OpenAI multipart contract):

```bash
curl http://127.0.0.1:8000/v1/audio/transcriptions \
  -F file=@audio.wav \
  -F model=whisper-1 \
  -F response_format=diarized_json
```

That's the whole integration — because Coro returns standard OpenAI shapes, the
SDK parses the response into typed objects with no custom schema. See
[Client integration](#client-integration) for streaming (SSE) and the full
format ↔ type mapping.

## Standalone install

To run Coro as a server (not hack on it), install it as an isolated CLI tool
with `uv tool install`. This puts `coro` and `coro-bench` on your `PATH` —
no clone, no project environment. Pick the hardware extra that matches your
machine (`cpu` / `cuda` are mutually exclusive):

```bash
uv tool install "coro-asr[cpu]"    # CPU-only
uv tool install "coro-asr[cuda]"   # NVIDIA GPU
```

Then run the server directly (no `uv run`):

```bash
coro serve --port 8000
```

Upgrade with `uv tool upgrade coro`; uninstall with `uv tool uninstall coro`.
For a throwaway run without installing at all, use `uvx` (see
[Quickstart](#quickstart)). On a GPU host the `coro-asr[cuda]` build still needs the
`libcublas.so.12` loader-path fix — see [GPU on a bare host](#gpu-on-a-bare-host).

## Run with Docker

Prebuilt images are published to GHCR with `-cpu` / `-gpu` flavour suffixes
(`latest`, the release version, and `sha-…` tags). The image entrypoint is
`coro` and its default command is `serve`, so anything you append replaces that
command and must start with a subcommand. The server binds `0.0.0.0:8000`
inside the container.

```bash
# CPU — no ASR flags needed, the default is already Canary-1b-v2 INT8/INT8
docker run --rm -p 8000:8000 \
  ghcr.io/collectiveai-team/coro:latest-cpu \
  serve --asr-device cpu --backend-diarization nemo

# NVIDIA GPU (needs the NVIDIA Container Toolkit)
docker run --rm --gpus all -p 8000:8000 \
  ghcr.io/collectiveai-team/coro:latest-gpu \
  serve --backend-diarization nemo
```

The `--backend-diarization nemo` flag turns on Sortformer speaker labels; omit it
for an ASR-only server. The diarizer device defaults to `auto` (GPU when one is
available), so you only need `--diarization-device` to pin it explicitly.

Cache downloaded model weights across runs by mounting a Hugging Face cache
volume (avoids re-downloading on every container start):

```bash
docker run --rm -p 8000:8000 \
  -v coro-hf-cache:/root/.cache/huggingface \
  ghcr.io/collectiveai-team/coro:latest-cpu serve --port 8000
```

To build the image yourself instead of pulling, pass the matching
`CORE_IMAGE` / `EXTRA` build args (see the [Dockerfile](Dockerfile)):

```bash
# CPU
docker build -t coro:cpu \
  --build-arg CORE_IMAGE=ubuntu:noble --build-arg EXTRA=cpu .

# NVIDIA GPU
docker build -t coro:gpu \
  --build-arg CORE_IMAGE=nvidia/cuda:13.0.3-base-ubuntu24.04 \
  --build-arg EXTRA=cuda .
```

## Run several replicas (Kubernetes and others)

A coro process loads its models once and serves requests synchronously: the
response, SSE stream or WebSocket stays on the connection that sent the audio.
To serve more load, run more replicas behind a load balancer.
[coro-k8s](https://github.com/collectiveai-team/coro-k8s) has a Helm chart that
does what this section describes, and a Prefect flow for offline batches with
callbacks. What each replica needs:

- One server process per container. Do not add uvicorn workers: each worker
  loads the models again. On GPU, one replica per GPU.
- A CPU limit. With `CORO_ASR_MAX_CONCURRENCY=0` (the default) the permit count
  is sized from the cores the process may use, its CPU affinity capped by the
  container CPU limit, so a pod with `limits.cpu: 4` on a 64-core node sizes
  for 4 cores, not 64. Set the value explicitly to override it.
- A startup probe on `GET /health`. The port opens only after the models are
  loaded and Server Warmup has run (ADR 0003), which can take minutes on a cold
  model cache, so give the probe a long `failureThreshold`. `ready` in the body
  is `true` once the port is open.
- A model cache that outlives the pod. Mount a volume at
  `/root/.cache/huggingface` (or set `HF_HOME`), shared or pre-filled, so a new
  replica does not download the weights again.
- Disk for the spill directory. The `streaming` pipeline and the live socket
  write to `CORO_TRANSCRIPT_SPILL_DIR`; use a disk-backed volume (an
  `emptyDir` without `medium: Memory`) with a size limit.
- Rate limits at the edge. The per-client limits are counted per process
  (ADR 0024), so with N replicas a client gets N budgets. Enforce a global
  limit in the ingress or gateway, and set `FORWARDED_ALLOW_IPS` to the proxy
  address so coro sees the real client IP.
- Timeouts for long requests. A long upload holds its connection for the whole
  transcription: raise the proxy read timeout and body size limit, and enable
  WebSocket upgrades if the live socket is used. A batch client inside the
  cluster can call the Service directly and skip the ingress.
- A grace period on shutdown. On `SIGTERM` uvicorn stops accepting connections
  and waits for the requests in flight; set `terminationGracePeriodSeconds`
  above the longest transcription you expect, or scale-downs cut them.
- Autoscaling on queued work. `GET /metrics` publishes the ASR admission state
  in the Prometheus format (ADR 0025). Scaling on `coro_asr_inferences_queued`,
  or on `(coro_asr_inferences_in_flight + coro_asr_inferences_queued) /
  coro_asr_inference_permits`, adds replicas when work waits rather than only
  when CPU is busy. Requests rejected at capacity get `Retry-After`; a client
  that retries on a new connection can land on another replica.
- An authenticating proxy. coro has no authentication of its own.

## Command-line interface

`coro` takes a subcommand. There is no bare invocation — see
[ADR 0017](docs/adr/0017-cli-subcommands.md).

| Command | What it does |
|---------|--------------|
| `coro serve` | Start the HTTP transcription server. |
| `coro run FILE` | Transcribe a local file with no server and no upload. |
| `coro bench …` | Benchmark tooling (the same as `coro-bench`). |

`coro serve` and `coro run` share one flag vocabulary, so anything you can
configure on the server you can configure on an offline run.

### Transcribe a local file: `coro run`

```bash
coro run recording.m4a                          # JSON to stdout
coro run recording.m4a -o transcript.json       # …or to a file
coro run recording.m4a --backend-diarization nemo --language es
```

It runs the pipeline **in-process, directly against the path** — no server, no
port, and nothing pushed through a socket, which matters once a recording is
measured in gigabytes. Your input file is never modified or removed. Output is
rendered by the same code the transcription endpoint uses, so it is byte-for-byte
what the server would return for the same file and `--response-format` (default
`diarized_json`).

If a server is already running with a warm model, point at it **explicitly**:

```bash
coro run recording.m4a --server-url http://127.0.0.1:8000
```

Coro never probes for a listening server: a command that changed behaviour
depending on what happened to be bound to a port would not be reproducible. An
attached run is governed by that server's configuration, so the local flags are
ignored — and the run reports which configuration actually produced the result:

```
coro run: mode=in-process pipeline=full-memory asr=onnx-canary-split:collectiveai/canary-1b-v2-onnx-split-int8 \
  diarization=none cache=enabled windows=65 hits=65 misses=0
```

## ASR window cache

Transcribing the same recording twice costs the same full ASR pass twice, even
when nothing that affects the result has changed. Enable the cache and the
second run skips the model entirely:

```bash
coro run recording.m4a --asr-cache enabled       # or CORO_ASR_CACHE=enabled
coro serve --asr-cache enabled
```

Measured on 30 minutes of audio, CPU (`parakeet-tdt-0.6b-v3`, the default at
measurement time — not re-measured against the current `canary-1b-v2`
default, which pays one detection load per run under auto-LID; see
[ADR 0019](docs/adr/0019-canary-default-asr.md)):

| | Cold | Fully cached |
|---|---|---|
| Wall time | 392.8 s | **0.31 s** |

The floor is ffmpeg decode, which is paid on every re-run: 0.38 s, or 0.1% of
the cold run. A fully-cached offline run never loads the model at all.

**What it stores.** Per-window transcript tokens and digests. Never audio, never
decoded PCM — a few megabytes per hour of audio.

**What still hits.** Each window is keyed on its canonical PCM (post-decode,
post-resample), so the same audio in a different container, at a different
declared sample rate, or under a different filename hits the same entry.
Changing `response_format`, `stream`, `diarize`, `temperature` or the
concurrency settings still hits too — none of them can change what the model
returns. Changing the backend, model, quantization, VAD settings, device or
runtime version does *not* hit: those are all fingerprinted, so an upgrade can
never serve you results the new build would not produce.

**Settings.**

| Setting | Default | Notes |
|---------|---------|-------|
| `CORO_ASR_CACHE` | `disabled` | Off by default — it introduces disk growth. |
| `CORO_ASR_CACHE_DIR` | user cache dir | Must be on real disk; a tmpfs path is rejected at startup. |
| `CORO_ASR_CACHE_MAX_MB` | `1024` | Size cap; least-recently-used entries are evicted on write. `0` disables. |
| `CORO_ASR_CACHE_TTL_DAYS` | `30` | Expiry, applied on lookup. `0` disables. |

Each window is committed as it completes, so a long run that dies part-way keeps
everything it already transcribed and the next attempt resumes from there. There
is no per-request cache control: neither vendor API has one, and adding it would
break the fidelity those endpoints are held to. Design notes and the evidence
behind them are in [ADR 0016](docs/adr/0016-asr-window-cache.md).

## Configuration

Coro can be configured two equivalent ways — use whichever fits your
deployment, or mix both:

- **Environment variables** — `CORO_`-prefixed (host, port, backends, devices,
  etc.).
- **CLI flags** — every setting is also a `--kebab-case` flag, auto-derived
  from `ServerSettings` via pydantic-settings. Run `coro serve --help` to list them.

Each `ServerSettings` field maps to both forms, e.g. `backend_asr` →
`CORO_BACKEND_ASR` (env) or `--backend-asr` (CLI). Precedence is **CLI flags >
environment variables > defaults**. See `coro/settings/server.py` for the full list.

```bash
# Env vars (add CORO_BACKEND_DIARIZATION to enable speaker labels; omit for ASR-only)
# CORO_MODEL_ASR here is a Model Slug -- it resolves backend + model + quantization
# together; the default is already canary-1b-v2, this just makes it explicit.
CORO_MODEL_ASR=canary-1b-v2 \
  CORO_ASR_DEVICE=cuda CORO_BACKEND_DIARIZATION=nemo \
  coro serve --port 8000

# Equivalent CLI flags
coro serve --model-asr canary-1b-v2 \
  --asr-device cuda --backend-diarization nemo --port 8000
```

The diarizer device defaults to `auto` (GPU when available); add
`--diarization-device` only to pin it. Drop `--backend-diarization` for an
ASR-only server, or swap `nemo` → `pyannote` (`--pipeline full-memory`, needs
`--extra diar-pyannote` and an HF token) for > 4 speakers — see
[Diarization backends](#diarization-backends).

### Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET`  | `/health` | Readiness / capability status. |
| `GET`  | `/metrics` | Prometheus metrics: readiness, ASR admission (permits, in flight, queued, rejected) and process metrics; OpenMetrics on request. See ADR 0025. |
| `POST` | `/v1/audio/transcriptions` | OpenAI-compatible transcription (multipart). |
| `POST` | `/v1/listen` | Deepgram-compatible transcription (raw body); per-word speakers. |
| `WS`   | `/v1/listen` | Deepgram-compatible live transcription; `Results` frames as windows complete. |

`response_format` accepts `json`, `verbose_json`, and `diarized_json`. With
`stream=true` the endpoint emits OpenAI-exact SSE
(`transcript.text.delta` / `transcript.text.done` / `[DONE]`).

For a **speaker on every word**, use the Deepgram-native `POST /v1/listen`
below — no OpenAI type has a slot for one.

### API docs and contracts

| Method | Path | Description |
|--------|------|-------------|
| `GET`  | `/docs` | Scalar API reference — both contracts behind one document picker. |
| `GET`  | `/openapi.json` | OpenAPI 3.1 contract for the request/response surface. |
| `GET`  | `/asyncapi.json` | AsyncAPI 3.0 contract for the SSE stream and the `/v1/listen` socket. |

Both documents are generated from the code — OpenAPI by FastAPI from the routes,
AsyncAPI from the same types the SSE writer and the WebSocket handler serialise
— so neither is hand-maintained and neither is committed to the repo. The
socket is published only as AsyncAPI, because OpenAPI cannot describe one. CI exports both, lints
them with `redocly`, and fails a PR that breaks the REST contract. Swagger UI
and ReDoc are switched off: Scalar is the only renderer that can show the
event-driven contract alongside the REST one. See
[ADR 0013](docs/adr/0013-published-api-contracts.md).

## Two transcription pipelines (full-memory vs streaming)

Coro ships two interchangeable pipelines behind the same OpenAI endpoint and
response shapes; switch between them with `CORO_PIPELINE` / `--pipeline`
(default `full-memory`). They differ only in *how* the audio and transcript are
held in memory — the wire format you get back is identical.

- **`full-memory` (default)** — ffmpeg decodes the upload to PCM **once, in
  full**, and the pipeline holds the entire signal plus the accumulated
  tokens/segments/words in RAM. Simplest and lowest-latency for short to medium
  clips, but **host RAM grows ~linearly with recording length**, so it is not
  suited to unbounded audio. It is the only pipeline that works with the
  whole-file `pyannote` diarizer.
- **`streaming`** — ffmpeg streams 1 s PCM chunks off disk instead of buffering
  the whole recording, and the growing transcript spills to a per-request
  on-disk SQLite (WAL) store instead of Python lists. Consumed over **SSE
  (`stream=true`)** it keeps **flat peak host RSS, independent of recording
  length** (11 s ≈ 58 min ≈ multi-hour): only bounded working buffers stay
  resident and the final `transcript.text.done` frame is rendered straight from
  the store one segment/word at a time. This is the **only** pipeline that can
  diarize live as audio arrives, and it requires a streaming-capable backend
  (NeMo Sortformer for diarization).

| | `full-memory` | `streaming` |
|---|---|---|
| Audio decode | whole recording at once | 1 s PCM chunks off disk |
| Transcript storage | in-RAM Python lists | per-request on-disk SQLite (WAL) |
| Host RAM vs length | grows ~linearly | **flat** (over SSE) |
| Live/incremental output | ❌ (one final response) | ✅ over SSE |
| Diarization backends | `nemo` *or* `pyannote` | `nemo` only (Sortformer) |
| Best for | short/medium clips, > 4-speaker pyannote | long/unbounded audio |

The spill directory needs to be on real disk, and that is handled for you: at
startup the server picks the system temp dir when it is real disk, otherwise a
directory under your cache dir, because `/tmp` is tmpfs (RAM-backed) on most
Linux distributions and spilling there would defeat the spill. Override it with
`CORO_TRANSCRIPT_SPILL_DIR`; pointing it at a RAM-backed path fails startup
rather than silently costing you the flat-RAM property. See
[Benchmarks](#benchmarks) for the measured memory behaviour.

## ASR backends

The ASR backend is pluggable behind a single adapter contract. The simplest
selector is a **Model Slug** — `CORO_MODEL_ASR` / `--model-asr` alone resolves
backend, model and quantization together (`canary-1b-v2` | `parakeet-tdt-0.6b-v3`
| `whisper-large-v3-turbo` | `whisper-large-v3`); `CORO_BACKEND_ASR` +
`CORO_MODEL_ASR` still work as a raw id/path pair for anything not registered
as a slug. Pick the device with `CORO_ASR_DEVICE` (`auto` | `cpu` | `cuda`).
See [ADR 0019](docs/adr/0019-canary-default-asr.md) and
[ADR 0020](docs/adr/0020-model-slug-registry.md).

| Backend (`CORO_BACKEND_ASR`) | Slug (`CORO_MODEL_ASR`) | Runtime | Notes |
|---|---|---|---|
| `onnx-canary-split` | `canary-1b-v2` | onnxruntime | **Default.** NVIDIA Canary-1b-v2, INT8 encoder + INT8 decoder. Forces the request `language` when given; otherwise detects it once per request/connection with its own LID and holds it (never switches mid-recording) — see [ASR language handling](#asr-language-handling). Fetched from `collectiveai/canary-1b-v2-onnx-split-int8` (CC-BY-4.0, ≈1.29 GB). |
| `onnx-asr` | `parakeet-tdt-0.6b-v3` | onnxruntime | NeMo Parakeet; fastest of the four on both CPU and GPU, strongest raw Spanish WER — but does **implicit per-frame language identification with no way to constrain it**, which is why it is no longer the default (ADR 0019). Offline (batched) → very high GPU throughput. Leave `CORO_ASR_QUANTIZATION` unset (fp32) — `int8` saves memory but does *not* go faster here. |
| `faster-whisper` | `whisper-large-v3-turbo`, `whisper-large-v3` | CTranslate2 | Best English meeting accuracy; multilingual. `CORO_ASR_COMPUTE_TYPE` = `int8` (CPU) / `float16` (GPU). |
| `onnx-genai` | _(no slug — raw model id)_ `onnx-community/nemotron-3.5-asr-streaming-0.6b-onnx-int4` | onnxruntime-genai | NVIDIA Nemotron **cache-aware streaming**; 40 locales. Built for low-latency real-time, not batch throughput. Timestamps are 560 ms-resolution. GPU strongly recommended; with the default `CORO_ASR_DEVICE=auto` it uses CUDA when onnxruntime offers it (the GPU image) and CPU otherwise (up to v1.5.0 `auto` ran on CPU even in the GPU image, ~5× slower). |

### ASR language handling

With **Canary-1b-v2** (the default), every decode runs in an explicitly
resolved language, in this precedence order:

1. **A request `language`** always wins — normalised to a base subtag
   (`es-US` → `es`) and checked against the languages this checkpoint actually
   supports; an unsupported one is a `400` naming the supported set, never a
   silent fallback or a `500`.
2. **No request language** → auto-detected once per request/connection from
   the audio itself (Canary's own language-ID probe) and held for every later
   window — never re-evaluated mid-recording. `verbose_json.language` (and the
   Deepgram live socket's closing metadata) reports what was actually used.
3. **Detection never succeeds** (not observed in testing, but handled) → falls
   back to `CORO_ASR_FALLBACK_LANGUAGE` (default `en`).

This is deliberately **not** what `parakeet-tdt-0.6b-v3` does: that backend
identifies language per audio frame with no override, which on
single-language recordings can drift mid-file — measured at 45 English
function-word intrusions across 8 of 48 windows on a 22-minute Spanish
recording (see [docs/benchmark.md](docs/benchmark.md#canary-default-int8int8-combined-quantization--auto-lid-gate)).
That uncontrollable drift, not Canary's throughput, is why the default moved.

### Recommended configuration

Each setting below is shown as an env var; the equivalent CLI flag is the
`--kebab-case` form (e.g. `--model-asr canary-1b-v2`).

The default (`canary-1b-v2`, INT8 encoder + INT8 decoder) is already the
recommended configuration on both CPU and GPU for language-stable
transcription — you only need the settings below to move off it.

**GPU (`--extra cuda`):**
```bash
CORO_ASR_DEVICE=cuda
```
Or as a CLI flag:
```bash
coro serve --asr-device cuda --port 8000
```

**CPU (`--extra cpu`):** nothing to set — the default selection is already the
CPU pick. Combined INT8/INT8 measured on the 48-window mTEDx Spanish gate:
**RTFx 4.45×** (forced language) vs fp32/fp32's 2.20× — roughly **double the
throughput** — with norm cpWER within run-to-run noise of the fp32 reference
(0.0526 vs 0.0513). Full numbers:
[docs/benchmark.md](docs/benchmark.md#canary-default-int8int8-combined-quantization--auto-lid-gate).

**Want raw throughput over language stability instead?** `--model-asr
parakeet-tdt-0.6b-v3` — measured against `faster-whisper` +
`openai/whisper-medium` on the same host: **~8.8× the throughput**, **23%
lower Spanish WER**, ~1 GB less resident memory, and English meeting WER
within noise. Accept its per-frame language switching risk on single-language
audio, or force a language client-side per request (it has no forced-language
mode of its own).

> **Do not reach for `int8` on the `parakeet-tdt-0.6b-v3` slug for speed.** For
> that transducer architecture int8 measured **no throughput gain** (+0.6% /
> −3.6% across two workload sets — inside noise) and cost 3–6% relative WER.
> Its real benefit there is memory: it drops the resident server from ~2.7 GB
> to ~1.3–1.7 GB. This does **not** apply to the default `canary-1b-v2` slug,
> whose encoder and decoder INT8 selectors are real throughput wins and ship
> as that slug's own defaults (see above). Full numbers:
> [docs/benchmark.md](docs/benchmark.md#quantization-int8-is-a-memory-tool-not-a-speed-tool).

**Streaming on long audio:** set `CORO_PIPELINE=streaming` so the per-request
transcript spills to disk and host RSS stays flat regardless of recording
length; the spill directory defaults to real disk automatically. Consume the
result over SSE (`stream=true`).

## Diarization backends

Diarization is **optional** (default `none` — an ASR-only server is valid) and
pluggable behind a single `DiarizationAdapter` contract, dispatched by a
per-capability Backend Adapter Factory (see ADR 0007). Select it with
`CORO_BACKEND_DIARIZATION` + `CORO_MODEL_DIARIZATION`; pick the device with
`CORO_DIARIZATION_DEVICE` (`auto` | `cpu` | `cuda`).

> **Off by default is a deliberate choice, not an oversight.** Turning
> Sortformer on costs ~24% throughput and ~1 GB of resident memory, adds a
> ~500 MB download on first start, and caps the server at 4 speakers — so it is
> opt-in rather than a default that could silently mis-attribute 5-speaker
> audio. Enabling it is one setting: `CORO_BACKEND_DIARIZATION=nemo`. Rationale
> and numbers: [docs/benchmark.md](docs/benchmark.md#diarization-by-default-stays-off).

| Backend (`CORO_BACKEND_DIARIZATION`) | Default model | Model licence | Speakers | Streaming | Gated / token | Install |
|---|---|---|---|---|---|---|
| `nemo` | `nvidia/diar_streaming_sortformer_4spk-v2` | CC-BY-4.0 | **≤ 4** (4-speaker Sortformer) | ✅ works with `CORO_PIPELINE=streaming` | no | core install |
| `pyannote` | `pyannote/speaker-diarization-community-1` | CC-BY-4.0 | **unbounded** — handles **> 4** | ❌ batch/whole-file only | **yes — Hugging Face token required** | `--extra diar-pyannote` |

**Which to pick:**

- **NeMo Sortformer** — choose for ≤ 4 speakers and/or when you need the
  **streaming pipeline** (Sortformer is the only streaming-capable backend). The
  `diar_streaming_sortformer_4spk-v2` model is **designed for at most 4
  speakers**; on meetings with more than 4 distinct speakers it will collapse the
  extras and DER degrades.
- **pyannote community-1** — choose when a recording may contain **more than 4
  speakers**. It clusters speakers over the **whole file**, so it is **batch-only**
  and is rejected at startup if you select `CORO_PIPELINE=streaming` (use
  `full-memory`). The model is **gated**: you must accept its conditions on the
  Hugging Face model page and provide a token.

### Model licensing

`coro-asr` itself is MIT (see [`LICENSE`](LICENSE)), but **model weights carry
their own licences** and you are responsible for complying with them. Every
diarization model this project names:

| Model | Licence | Commercial use | Used by `coro-asr` |
|---|---|---|---|
| [`nvidia/diar_streaming_sortformer_4spk-v2`](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2) (streaming Sortformer) | **CC-BY-4.0** | ✅ permitted, with attribution | ✅ default for `--backend-diarization nemo` |
| [`nvidia/diar_sortformer_4spk-v1`](https://huggingface.co/nvidia/diar_sortformer_4spk-v1) (batch Sortformer) | **CC-BY-NC-4.0 — non-commercial only** | ❌ **not permitted** | ❌ never a default; named here only as the earlier, offline-only Sortformer |
| [`pyannote/speaker-diarization-community-1`](https://huggingface.co/pyannote/speaker-diarization-community-1) | **CC-BY-4.0** (gated — accept conditions + token) | ✅ permitted, with attribution | ✅ default for `--backend-diarization pyannote` |

The NeMo backend accepts any Sortformer checkpoint via `CORO_MODEL_DIARIZATION`,
so `nvidia/diar_sortformer_4spk-v1` *will* load if you ask for it explicitly —
but it is **CC-BY-NC-4.0**, so doing so makes your deployment non-commercial.
Leave `CORO_MODEL_DIARIZATION` unset to get the permissively licensed streaming
default. When adding a new diarization model to this project, add its licence to
the table above.

### NeMo Sortformer setup (default, no token)

Sortformer ships with the **core install** — no extra dependency, no Hugging
Face token. Just turn the backend on; the default model
(`nvidia/diar_streaming_sortformer_4spk-v2`) is selected automatically and
downloaded on first run.

```bash
# Batch (full-memory pipeline, the default) — env-var form
CORO_BACKEND_DIARIZATION=nemo coro serve --port 8000
# equivalent CLI form:
coro serve --backend-diarization nemo --port 8000
```

Combine with an ASR Model Selection and pin the device as usual (the ASR
backend defaults to `canary-1b-v2`, so no ASR flags are needed unless you want
a different one):

```bash
coro serve --port 8000 \
  --backend-diarization nemo --diarization-device cuda
```

Sortformer is the **only streaming-capable** backend. To diarize live as audio
arrives, switch the pipeline to `streaming` (optionally tune the latency tier):

```bash
coro serve --port 8000 \
  --backend-diarization nemo \
  --pipeline streaming \
  --diarization-latency very-high   # very-high | high | low | ultra-low
```

Either way, request `response_format=diarized_json` to get per-segment speaker
labels back, or `POST /v1/listen?diarize=true` for per-*word* labels.
Sortformer handles **≤ 4 speakers**; for more, use pyannote below.

#### Sortformer post-processing (optional, see ADR 0010)

Sortformer's raw speaker-activity predictions go through a threshold-based
post-processing step (onset/offset/padding/min-duration). Left unset, coro
uses NeMo's own unconfigured baseline — no smoothing, no padding. Set
`CORO_DIARIZATION_POSTPROCESSING` to one of NeMo's own published presets, or
to a path to a custom YAML in the same schema, to override it:

```bash
coro serve --backend-diarization nemo --diarization-postprocessing dihard3-dev
coro serve --backend-diarization nemo --diarization-postprocessing none  # explicit baseline
```

| Preset | Optimized on | Target scoring collar | NVIDIA's domain description |
|---|---|---|---|
| `dihard3-dev` | DIHARD III dev split | 0 s | Diverse, challenging recordings across many conditions |
| `callhome-part1` | CALLHOME (NIST SRE 2000 Disc8) | 0.25 s | Telephone conversations |

**Neither preset is a coro recommendation.** They are NVIDIA's own published
values for two specific domains; whether either is a good fit for *your*
deployment's audio depends on how close your traffic is to one of those
domains — coro does not know that, and does not compute or tune numbers
against any benchmark on your behalf. If you have a representative sample of
your own traffic to validate against, supply your own YAML in the same
`parameters:` schema instead.

**The target collar is part of the parameter set, not a footnote.** Zero-collar
scoring rewards boundary precision and near-zero padding; collar-tolerant
scoring rewards generous padding and aggressive short-segment deletion. Scoring
a set against the collar it was not tuned for measures the mismatch, not the
model. `coro-bench-diar` therefore defaults to `--postprocessing auto`, which
picks the preset matching its `--collar`; pass an explicit preset name to
override, or `none` for NeMo's baseline.

**If you A/B the presets yourself, record which reference you scored against.**
Which preset wins depends on whether the model is missing speech or inventing
it, and that split is a property of the reference as much as of the model — two
defensible references for the same corpus can agree on total DER while
disagreeing about the direction of the error. A ranking that holds under only
one reference is not yet a reason to change a default.

##### Speaker-count gate

When post-processing is enabled it is applied only when the estimated speaker
count is at or below `CORO_DIARIZATION_POSTPROCESSING_MAX_SPEAKERS` (default
`4`); above it, that recording falls back to NeMo's baseline. NVIDIA's own v2
results show these thresholds improve DER for four or fewer speakers and
consistently *degrade* it at five or more, because short-segment deletion
removes the brief, fragmentary evidence the model has for the extra speakers —
so applying them unconditionally makes the worst case worse.

**This gate cannot fire on any currently shipped Sortformer revision.** They
are all 4-speaker models emitting a `T x 4` activity matrix, so the estimate
can never exceed 4. It is implemented now so the behaviour is already correct
if a >4-speaker Diarization Model Selection is configured later, and the
ceiling is a setting rather than a constant for the same reason.

### pyannote setup (gated model + token)

1. Install the optional dependency (kept out of the core install):

   ```bash
   uv sync --extra cpu --extra diar-pyannote   # or: --extra cuda --extra diar-pyannote
   ```

2. Accept the user conditions for
   [`pyannote/speaker-diarization-community-1`](https://huggingface.co/pyannote/speaker-diarization-community-1)
   on Hugging Face, then provide a token. Any of these is read (and the value is
   masked in logs); `.env` is loaded automatically:

   ```bash
   # .env (auto-loaded), or any of these env vars:
   HF_TOKEN=hf_xxx                 # standard HF name
   HUGGING_FACE_HUB_TOKEN=hf_xxx   # standard HF name
   CORO_HF_TOKEN=hf_xxx            # coro-namespaced
   ```

3. Run with the full-memory pipeline:

   ```bash
   CORO_BACKEND_DIARIZATION=pyannote CORO_PIPELINE=full-memory coro serve --port 8000
   # equivalent CLI: coro serve --backend-diarization pyannote --pipeline full-memory
   ```

> Without a valid token (or before accepting the model conditions) the pyannote
> pipeline fails to load at startup with an actionable error.

### Client rate limits

Two per-client-IP limits protect a shared server from one abusive client. A
client over either limit is **rejected, not queued**, with HTTP `429` and a
`Retry-After` header (in the OpenAI or Deepgram error shape, per route). Both
apply to every entry point and pipeline: REST, SSE (`stream=true`), Deepgram
REST, and the live WebSocket, all drawing from one budget per client.

- **Requests per minute** (`CORO_RATE_LIMIT_REQUESTS_PER_MINUTE`, default `60`):
  a burst that refills evenly. A WebSocket counts once, at connect, where an
  over-limit client gets a plain HTTP `429` instead of an open socket.
- **Audio minutes per hour** (`CORO_RATE_LIMIT_AUDIO_MINUTES_PER_HOUR`, default
  `0` = off): uploads are measured with `ffprobe` before any transcription, so a
  rejected upload costs no CPU. One upload longer than the whole budget is
  admitted once when the budget is full and leaves it in debt. A WebSocket is
  charged as audio arrives; when it runs out the server sends an `Error` frame
  and closes with `1008`. Needs `ffprobe` on `PATH` (the Docker image ships it
  with `ffmpeg`); the server refuses to start with the limit enabled and no
  `ffprobe`.

```bash
coro serve --rate-limit-requests-per-minute 120 --rate-limit-audio-minutes-per-hour 600
```

Counters live in memory per server process: several uvicorn workers or
replicas each count separately. Behind a reverse proxy, the client IP comes
from `X-Forwarded-For` only when uvicorn trusts the proxy; it trusts
`127.0.0.1` by default, so a proxy elsewhere (another container, another host)
needs `FORWARDED_ALLOW_IPS=<proxy address>` or every client counts as the
proxy. See ADR 0024.

### Settings reference

Every setting below is available as both an environment variable and a CLI
flag (CLI flags take precedence). Source of truth: `coro/settings/server.py`.

| Env var | CLI flag | Default | Description |
|---|---|---|---|
| `CORO_HOST` | `--host` | `0.0.0.0` | Bind host. |
| `CORO_PORT` | `--port` | `8000` | Bind port. |
| `CORO_CORS_ORIGINS` | `--cors-origins` | `["*"]` | Allowed CORS origins. |
| `CORO_PIPELINE` | `--pipeline` | `full-memory` | Transcription pipeline selector (`full-memory` \| `streaming`). |
| `CORO_BACKEND_ASR` | `--backend-asr` | _(derived from `CORO_MODEL_ASR`'s slug)_ | ASR backend provider (`faster-whisper` \| `onnx-asr` \| `onnx-genai` \| `onnx-canary-split`). Only needed explicitly alongside a non-slug `CORO_MODEL_ASR`. |
| `CORO_MODEL_ASR` | `--model-asr` | `canary-1b-v2` | ASR model selection — a **Model Slug** (`canary-1b-v2` \| `parakeet-tdt-0.6b-v3` \| `whisper-large-v3-turbo` \| `whisper-large-v3`) or a raw model id/path for an explicit `CORO_BACKEND_ASR`. |
| `CORO_ASR_DEVICE` | `--asr-device` | `auto` | ASR device (`auto` \| `cuda` \| `cpu`). |
| `CORO_ASR_COMPUTE_TYPE` | `--asr-compute-type` | `default` | Faster-Whisper compute type (ignored by every other backend). |
| `CORO_ASR_QUANTIZATION` | `--asr-quantization` | _(slug-derived; `static_qdq_v4_pct_excl` for the default `canary-1b-v2`)_ | Encoder quantization (e.g. `int8` for `onnx-asr`); ignored by `faster-whisper`. Explicit `fp32` turns a slug's own default back off. |
| `CORO_ASR_DECODER_QUANTIZATION` | `--asr-decoder-quantization` | _(slug-derived; `dynamic_v1_quint8` for the default `canary-1b-v2`)_ | `onnx-canary-split` decoder quantization; ignored by every other backend. Explicit `fp32` turns it off independently of `CORO_ASR_QUANTIZATION`. |
| `CORO_ASR_CUDA_DECODER_STEP` | `--asr-cuda-decoder-step` | `fp32-with-quantized-retry` | `onnx-canary-split` decoder step when it runs on CUDA; ignored on CPU. The default decodes with the fp32 step and decodes a window again with the `CORO_ASR_DECODER_QUANTIZATION` step on CPU when CTC alignment rejects it, it repeats a phrase, or 5 s of its speech has no aligned word. The fp32 step is faster on CUDA and needs more VRAM; `quantized` decodes with the INT8 step, as on CPU. Measurements: [docs/benchmark.md](docs/benchmark.md#canary-decoder-step-on-cuda). |
| `CORO_ASR_ALIGNMENT_MODEL` | `--asr-alignment-model` | `canary-nemo` | Canary word alignment: `canary-nemo` (6.36 GB download, 2.5 GB temporary disk at startup) or `omnilingual-ctc-int8` (365 MB download, CPU only). |
| `CORO_ASR_FALLBACK_LANGUAGE` | `--asr-fallback-language` | `en` | Language used when a request gives none and detection (where available) never yields one. |
| `CORO_ASR_VAD` | `--asr-vad` | `auto` | VAD Segmentation (`auto` \| `enabled` \| `disabled`). `auto` follows the Model Slug: `enabled` for `canary-1b-v2` (the default slug), `parakeet-tdt-0.6b-v3` and `whisper-large-v3-turbo`; `disabled` for `whisper-large-v3` and a raw model id. It applies to every backend: Silero, on CPU, finds the Speech Spans of each ASR Windowing window, and the ASR model decodes them. Silero uses threshold 0.35, padding 300 ms and Speech Spans of up to 28 s, and merges Speech Spans separated by up to 2 s; a raw model id with `enabled` uses the same parameters. `onnx-asr` and `onnx-canary-split` decode up to 8 Speech Spans per call, one admission per call; the other backends decode one Speech Span per call. It lowers Transcription Throughput; set `CORO_ASR_VAD=disabled` to turn it off. A request can override it with `coro_vad`. When enabled, the ASR Window Cache keys change. See ADR 0026 and [docs/benchmark.md](docs/benchmark.md#vad-segmentation-per-model-slug). |
| `CORO_ASR_VAD_THRESHOLD` | `--asr-vad-threshold` | _(slug)_ | Silero speech probability threshold for VAD Segmentation. When unset, the Model Slug's threshold applies: 0.35 for every slug and for a raw model id. When set, it replaces only the threshold; the padding, the maximum Speech Span and the merge gap stay. A request can override it with `coro_vad_threshold`. |
| `CORO_ASR_ONNX_VAD` | `--asr-onnx-vad` | _(unset)_ | Deprecated: use `CORO_ASR_VAD`. On `onnx-asr`, when set and `CORO_ASR_VAD` is not, it sets that setting and logs a deprecation warning; when both are set, `CORO_ASR_VAD` wins. Other backends ignore it and log a warning. |
| `CORO_ASR_ONNX_VAD_THRESHOLD` | `--asr-onnx-vad-threshold` | _(unset)_ | Deprecated: use `CORO_ASR_VAD_THRESHOLD`. Same rules as `CORO_ASR_ONNX_VAD`. |
| `CORO_ASR_WINDOW_SECONDS` | `--asr-window-seconds` | `30.0` | ASR Windowing window length in seconds. A request can override it with `coro_window_seconds`. |
| `CORO_ASR_WINDOW_OVERLAP_SECONDS` | `--asr-window-overlap-seconds` | `2.0` | Overlap between consecutive windows in seconds; must be shorter than the window. A request can override it with `coro_overlap_seconds`. |
| `CORO_ASR_MAX_CONCURRENCY` | `--asr-max-concurrency` | `0` _(auto)_ | Max ASR inference calls running at once; `0` auto-sizes from the cores the process may use: its CPU affinity, capped by a container CPU limit. Ignored by `onnx-genai`, which always serialises. |
| `CORO_ASR_MAX_QUEUE_DEPTH` | `--asr-max-queue-depth` | `32` | Max ASR calls allowed to queue for a slot; beyond this the request gets HTTP 429 + `Retry-After` instead of waiting indefinitely. |
| `CORO_RATE_LIMIT_REQUESTS_PER_MINUTE` | `--rate-limit-requests-per-minute` | `60` | Transcription requests one client IP may start per minute (REST, SSE, WebSocket connects); beyond it HTTP 429 + `Retry-After`. `0` disables. See [Client rate limits](#client-rate-limits). |
| `CORO_RATE_LIMIT_AUDIO_MINUTES_PER_HOUR` | `--rate-limit-audio-minutes-per-hour` | `0` _(off)_ | Minutes of audio one client IP may submit per hour, measured with `ffprobe` before processing; WebSocket streams are charged as audio arrives. Requires `ffprobe` when enabled. |
| `CORO_BACKEND_DIARIZATION` | `--backend-diarization` | `none` | Diarization backend provider (`none` \| `nemo` \| `pyannote`). |
| `CORO_MODEL_DIARIZATION` | `--model-diarization` | _(unset)_ | Diarization model; defaults to `nvidia/diar_streaming_sortformer_4spk-v2` (`nemo`) or `pyannote/speaker-diarization-community-1` (`pyannote`). |
| `CORO_DIARIZATION_DEVICE` | `--diarization-device` | `auto` | Diarization device (`auto` \| `cuda` \| `cpu`). |
| `CORO_DIARIZATION_LATENCY` | `--diarization-latency` | `very-high` | Streaming Sortformer latency tier (`very-high` \| `high` \| `low` \| `ultra-low`); `nemo` streaming only. |
| `CORO_DIARIZATION_POSTPROCESSING` | `--diarization-postprocessing` | _(unset)_ | Sortformer post-processing preset (`dihard3-dev` \| `callhome-part1`), a path to a custom YAML, or `none` for NeMo's baseline; `nemo` only, see below. |
| `CORO_DIARIZATION_POSTPROCESSING_MAX_SPEAKERS` | `--diarization-postprocessing-max-speakers` | `4` | Speaker-count ceiling above which post-processing is bypassed; `nemo` only, see above. No effect on 4-speaker models. |
| `CORO_HF_TOKEN` | `--CORO-HF-TOKEN` | _(unset)_ | Hugging Face token for gated diarization models (e.g. pyannote community-1). Also read from `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` (and matching `--HF-TOKEN` flags) and `.env`; masked in logs. |
| `CORO_TRANSCRIPT_SPILL_DIR` | `--transcript-spill-dir` | _(first real-disk default)_ | Streaming transcript spill dir, also used for the live WebSocket's audio backlog. Unset resolves to the system temp dir, or the cache dir when temp is tmpfs. A RAM-backed value is rejected at startup. |
| `CORO_WARMUP` | `--warmup` | `enabled` | Run warmup against the warmup audio asset at startup (`enabled` \| `disabled`). |
| `CORO_LOG_LEVEL` | `--log-level` | `info` | Log level (CLI use only). |
| `CORO_SSL_CERTFILE` | `--ssl-certfile` | _(unset)_ | TLS certificate file path. |
| `CORO_SSL_KEYFILE` | `--ssl-keyfile` | _(unset)_ | TLS private key file path. |

## Benchmarks

> **Picking a backend?** See the full **[leaderboard →
> docs/benchmark.md](docs/benchmark.md)** (WER, DER, RTFx, VRAM and RAM across
> backends, with reproduction commands). TL;DR: the **default**
> (`canary-1b-v2`, INT8/INT8) is the pick whenever a recording is
> single-language and you cannot tolerate mid-file language drift;
> `parakeet-tdt-0.6b-v3` is the raw-throughput/Spanish-WER pick when that risk
> is acceptable; **faster-whisper `large-v3-turbo`** is the best
> English-meeting GPU option; **faster-whisper `small`** for max GPU
> throughput; **nemotron** for real-time streaming. Don't run Whisper through
> the onnx-asr backend (slower and less accurate than faster-whisper). The
> table below predates the Canary default and only compares the earlier
> `onnx-asr`/faster-whisper/onnx-genai three-way split — see [Canary default
> (INT8/INT8)](docs/benchmark.md#canary-default-int8int8-combined-quantization--auto-lid-gate)
> for Canary's own numbers.

The table below is a separate, ASR-only view (diarization off).

Long-form English meetings from AMI (`Mix-Headset`, far-field, overlapping
speech), diarization off, on an RTX 3070 Laptop (8 GB) and a loaded laptop CPU.
**RTFx** = audio ÷ processing time (higher is faster). **Quality** =
normalized ORC-WER, lower is better. (Absolute WER is high because AMI
`Mix-Headset` is a hard far-field/overlap benchmark; treat the numbers as a
*relative* comparison.)

> **Why this table's RTFx differs from
> [docs/benchmark.md](docs/benchmark.md#reading-the-throughput-tables).** RTFx is
> a property of the measurement, not the model, and the two documents measure
> different things: this table is **long-form (10 min+) audio with diarization
> off**, the leaderboard's headline tables are **60 s clips with diarization
> on**. Short clips do not amortise per-request cost and diarization is included
> in the pipeline timing, which is most of the ~18× gap that used to sit
> unexplained between the `~120×` below and the leaderboard's `6.7×`.

| Backend / model | precision | RTFx (CPU) | RTFx (GPU) | ORC-WER (norm) |
|---|---|---:|---:|---:|
| **onnx-asr `parakeet-tdt-0.6b-v3`** | fp32 | **5.0×** | **~120×** ‡ | 51–57% |
| faster-whisper `whisper-medium` | int8/fp16 | 0.6× | ~20× ‡ | 52–53% |
| onnx-genai `nemotron-…-int4` | int4 streaming | ~0.4× (impractical) | ~10× ‡ | 44–57% |

‡ **GPU figures are historical and were not reproduced** by the current
benchmark program — no artifacts for them exist in this repo. The CPU column and
the WER column were re-measured on 40 min of AMI clips plus 12 min of Spanish
FLEURS; `whisper-medium`'s CPU RTFx was previously listed as `1.3×` and measured
**0.58×**. See [Measured defaults
(CPU)](docs/benchmark.md#measured-defaults-cpu).

Memory footprint — **baseline** (peak, model + runtime, short clip):

| Backend / model | CPU RAM | GPU VRAM |
|---|---|---|
| onnx-asr `parakeet-tdt-0.6b-v3` | ~2.7 GB (fp32) / ~1.3–1.7 GB (int8) | ~3.6 GB (fp32) / ~0.6 GB (int8) |
| faster-whisper `whisper-medium` | ~3.8 GB (default compute type) | ~2.3 GB (fp16) |
| onnx-genai `nemotron-…-int4` | ~1.0 GB | ~1.4 GB |

**Memory is not just the model on long audio.** The default **full-memory**
pipeline decodes and holds the entire PCM plus the accumulated
tokens/segments/words, so **host RAM grows ~linearly with recording length**.
The **streaming** pipeline (`CORO_PIPELINE=streaming`) streams 1 s PCM chunks
from disk instead of buffering the whole recording, and spills the growing
transcript to a per-request on-disk SQLite (WAL) store instead of Python lists.

When consumed over **SSE (`stream=true`)**, the streaming pipeline keeps
**flat peak host RSS, independent of recording length** (11 s ≈ 58 min ≈
multi-hour): finalized segments and raw words live on disk during the stream,
only bounded working buffers stay resident, and the final
`transcript.text.done` frame is rendered straight from the store one
segment/word at a time (never materialised). The wire format is unchanged.

| Consumption | host RSS vs. length |
|---|---|
| streaming + `stream=true` (SSE) | **flat** (bounded working set + on-disk store) |
| streaming, non-SSE `transcribe()` | flat steady-state, one O(length) peak when the single response dict is built |
| full-memory | grows ~linearly with length |

Notes:
- The on-disk store **must live on real disk** for the flat-RSS property, and
  the default now guarantees that: startup picks the system temp dir when it is
  real disk and a cache directory when it is tmpfs (RAM-backed, as `/tmp` is on
  most Linux distributions). An explicit RAM-backed `CORO_TRANSCRIPT_SPILL_DIR`
  fails startup instead of silently keeping the transcript in memory.
- The **non-streaming** `transcribe()` response inherently returns the whole
  transcript as one object, so its peak is O(length) at assembly time — use SSE
  consumption for unbounded audio.
- Diarizer prediction state grows ~0.7 MB/hour (frames × speakers × 4 bytes),
  negligible beside the model.
- **GPU VRAM is length-independent** in both pipelines (inference is
  windowed/streamed): parakeet ~3.6 GB, nemotron ~1.4 GB, faster-whisper
  ~2.3–2.9 GB.

Takeaways:
- **English meeting quality** is close across all three on this benchmark
  (parakeet 51.4% vs `whisper-medium` 51.6% normalized ORC-WER — a wash). On
  **Spanish** the gap is real: parakeet 5.8% vs `whisper-medium` 7.6% WER on
  FLEURS `es_419`, a 23% relative reduction.
- **Parakeet is the throughput winner on both devices** — ~8.8× `whisper-medium`
  on CPU, and its offline encoder batches frames on GPU.
- **Use fp32, not int8, on either device.** On GPU int8 inserts many CPU↔GPU
  copies; on CPU it is compute-bound, so int8 measured *no* speed gain and a
  3–6% relative WER cost. int8's only real payoff is memory.
- **Nemotron** is a *streaming* model: ~10× on GPU and impractical on CPU
  (~0.4×). Its value is low-latency real-time transcription, not batch speed.
- **Memory**: all backends fit comfortably on an 8 GB GPU; nemotron (int4) is
  the lightest, and parakeet int8 is the smallest CPU footprint.

### Benchmark datasets

Quality runs score against trustworthy, human-or-openly-labelled references
only. Each is materialized into a `--clips-dir` of `(<stem>.wav,
<stem>.ref.stm)` pairs; the bench scores WER and/or DER per the reference:

| Dataset | License | Metrics | Materialize with |
|---|---|---|---|
| **AMI** (English meetings) | CC-BY | WER + DER | `utils.make_ami_clip` / `--ami-preset` |
| **VoxConverse** (multi-speaker, in-the-wild) | CC-BY-4.0 | DER only (no transcript) | `utils.make_rttm_clip` |
| **VoxPopuli** (Spanish parliamentary speech) | CC0-1.0 | WER only (single speaker) | `--spanish-preset voxpopuli` |
| **FLEURS** (`es_419`, read speech) | CC-BY-4.0 | WER only (single speaker) | `--spanish-preset fleurs` |
| **Multilingual LibriSpeech** (Spanish) | CC-BY-4.0 | WER only (single speaker) | `--spanish-preset mls` |

Diarization-only references (e.g. VoxConverse) carry speaker turns but no
words; the report shows their DER and leaves WER blank rather than emitting a
meaningless score.

> **Spanish is WER-only.** Every public Spanish corpus above is single-speaker,
> so the Spanish workload set validates ASR quality and yields no meaningful
> DER. **Diarization quality is measured on AMI.**

> **Common Voice is no longer supported.** It moved off its previous free
> distribution channel in late 2025 and is no longer reproducibly fetchable, so
> the `make_common_voice_clips` utility was removed. Use `--spanish-preset` for
> Spanish WER.

> **Note — Albayzín-RTVE2020 (out of scope).** It is the strongest Spanish
> *diarization* target (human-revised transcripts **and** speaker labels), but it
> is gated behind an RTVE licence and cannot be redistributed, so it is not part
> of the reproducible workload set. Spanish diarization decisions stay
> AMI-driven. (Avoid the RTVE2018 subtitle-only partitions — those captions are
> not verbatim.)

#### Spanish workload set + published-WER calibration

```bash
# Print the one-time download footprint before committing to a fetch:
uv run --group bench coro-bench quality --spanish-preset calibration --spanish-fetch-plan

# Materialize + score (audio and Reference STM files land under --spanish-root):
uv run --group bench coro-bench quality \
  --spanish-preset calibration --server-url http://127.0.0.1:8123 --out-dir run
```

Corpora are fetched from the Hugging Face Parquet index one row group at a time,
so only the rows the preset asks for are downloaded, and the result is cached.
Each materialised directory ships a `LICENCES.md` and `corpora.json` recording
the licence, source and item provenance of every corpus.

The `fleurs` and `mls` presets are **calibration sets**: their scored normalized
ORC-WER is compared against the published figure for the configured ASR Model
Selection, and a deviation beyond `--calibration-margin` (default `0.10` WER
points, two-sided) **fails the run with exit code 3**. Matching an external
figure is the only end-to-end proof the harness is free of systematic error, so
a large deviation is a harness bug until proven otherwise. Results are written to
`<out-dir>/quality/calibration.json`.

### Running benchmarks

By default `coro-bench` **starts and stops the server it measures** (a
*bench-managed* server): it spawns `coro` on a free port with the `CORO_*` env
vars implied by the `--server-*` flags, waits for `/health` to report ready and
warmup-ready, runs the workload, and tears the server down afterwards. Install
the bench tooling first:

```bash
uv sync --group bench                       # meeteval, nvidia-ml-py, rich
```

To measure a server you started yourself (a *bench-attached* server), pass
`--server-url`; the `--server-*` flags are then rejected as mutually exclusive:

```bash
uv run --group bench coro serve --port 8123 &     # server under test (add --extra cuda for GPU)
uv run --group bench coro-bench all --server-url http://127.0.0.1:8123 ...
```

> Pass `--group bench` (and your hardware `--extra`) on **every** `uv run`
> below: a bare `uv run` re-syncs to the default environment and would
> uninstall the bench tooling again (the same re-sync gotcha as the `cuda`
> extra — see [GPU on a bare host](#gpu-on-a-bare-host)).

Three subcommands share the same flags:

| Subcommand | Measures |
|---|---|
| `quality` | transcription/diarization scores (cpWER, ORC-WER, DI-cpWER, DER, WDER) against a reference STM, via MeetEval |
| `performance` | resource + timing of the server process tree (PSS/USS, VRAM, CPU/GPU %, throughput) |
| `all` | both in a single run |

#### Smoke test on one small audio

A reference STM has one line per segment —
`<recording_id> <channel> <speaker> <start> <end> <text>` — where `recording_id`
is the audio filename stem. The package vendors an 11 s `jfk.wav`:

```bash
echo "jfk 1 JFK 0.000 11.000 and so my fellow americans ask not what your country can do for you ask what you can do for your country" > jfk.ref.stm

uv run --group bench coro-bench all \
  --audio coro/bench/data/jfk.wav \
  --reference-stm jfk.ref.stm \
  --out-dir ./bench-out
```

`quality` requires `--reference-stm` (and `all` needs it to score the quality
half); `performance` does not. The run prints a report and writes `REPORT.md`
plus `responses/ hyp/ ref/ quality/ performance/` under `--out-dir`.

#### Larger workloads

- `--clips-dir DIR` — a directory of `(<stem>.wav, <stem>.ref.stm)` pairs, e.g.
  produced by the dataset materializers (`utils.make_ami_clip`,
  `utils.make_rttm_clip`).
- `--ami-preset sample|eval|full` (or `--ami-groups` / `--ami-meetings`) — pull
  AMI meetings into `--ami-root` (default `./amicorpus/`); add `--no-download` to
  use only what is already present.
- `--spanish-preset voxpopuli|fleurs|mls|calibration|all` — materialize a Spanish
  workload set from public CC0/CC-BY corpora into `--spanish-root` (default
  `./spanish-corpora/`) and score it. Mutually exclusive with `--clips-dir`.

#### Useful flags

| Flag | Purpose |
|---|---|
| `--reps N` | repetitions per workload item (default 1) |
| `--stream` | drive the server over SSE; `performance`/`all` only (rejected for `quality`) |
| `--server-asr-backend` / `--server-asr-model` / `--server-diar-backend` / `--server-diar-model` / `--server-pipeline` / `--server-port` / `--no-diarization` | how the bench-managed server is launched |
| `--server-url URL` | attach to an already-running server instead (excludes all `--server-*` launch flags) |
| `--server-pid PID` / `--server-match STR` | bench-attached only: which process tree to sample (default match: `coro`). An ambiguous or empty match fails the run rather than sampling an unrelated process |
| `--reuse-reference-stms` | reuse `<ami-root>/stm/*.ref.stm` instead of regenerating them (they then reflect an older STM builder) |
| `--der-collar SECONDS` / `--der-regions all\|nooverlap\|single` | DER scoring options |

## Client integration

This server returns standard OpenAI shapes. A consuming project does **not** need
to redefine any schemas — install the `openai` SDK and reuse its types.

```bash
pip install "openai>=2.0.0"
```

### Option A — use the OpenAI client directly (returns typed objects)

```python
from openai import OpenAI

client = OpenAI(base_url="http://<host>:<port>/v1", api_key="not-needed")

with open("audio.wav", "rb") as f:
    result = client.audio.transcriptions.create(
        file=f,
        model="whisper-1",  # accepted but ignored; server uses its configured backend
        response_format="diarized_json",  # -> openai.types.audio.TranscriptionDiarized
    )

print(result.text)
for segment in result.segments:
    print(segment.speaker, segment.start, segment.end, segment.text)
```

### Option B — import the response types for manual validation

```python
from openai.types.audio import (
    Transcription,  # response_format="json"
    TranscriptionVerbose,  # response_format="verbose_json"
    TranscriptionDiarized,  # response_format="diarized_json"
)

payload = httpx.post(url, files=..., data={"response_format": "verbose_json"}).json()
parsed = TranscriptionVerbose.model_validate(payload)
```

### Option C — call the HTTP endpoint directly with `curl`

No SDK required — `POST /v1/audio/transcriptions` accepts a standard multipart
form (`file`, `model`, `response_format`) and returns the OpenAI JSON shapes:

```bash
# Non-streaming (json | verbose_json | diarized_json)
curl http://<host>:<port>/v1/audio/transcriptions \
  -F file=@audio.wav \
  -F model=whisper-1 \
  -F response_format=diarized_json

# Streaming token deltas over SSE
curl -N http://<host>:<port>/v1/audio/transcriptions \
  -F file=@audio.wav \
  -F model=whisper-1 \
  -F response_format=json \
  -F stream=true
```

### Format ↔ SDK type mapping

| `response_format` | OpenAI SDK type |
|-------------------|-----------------|
| `json`            | `openai.types.audio.Transcription` |
| `verbose_json`    | `openai.types.audio.TranscriptionVerbose` (segments: `TranscriptionSegment`, words: `TranscriptionWord`) |
| `diarized_json`   | `openai.types.audio.TranscriptionDiarized` (segments: `TranscriptionDiarizedSegment`) |
| SSE stream events | `TranscriptionTextDeltaEvent` / `TranscriptionTextDoneEvent` |

Conformance is enforced by `tests/test_openai_sdk_conformance.py`, which validates
every server response against the SDK types.

> Note: standard OpenAI types carry **segment-level** speaker labels only —
> there is no OpenAI-compatible slot for a per-word speaker. Use the
> Deepgram-native endpoint below to get one.

## Per-word speakers: `POST /v1/listen` (Deepgram-compatible)

Coro assigns a speaker to every word and keeps each word's real ASR timing and
confidence. No OpenAI type can carry that, so rather than bending OpenAI's
format, Coro implements **Deepgram's own endpoint contract**: raw audio body
(not multipart), Deepgram's query parameters and defaults, and Deepgram's error
shape.

```bash
curl -s "http://localhost:8000/v1/listen?diarize=true&utterances=true" \
  -H "Authorization: Token any-value" \
  -H "Content-Type: audio/wav" \
  --data-binary @audio.wav
```

```json
{
  "results": {
    "channels": [ { "alternatives": [ { "transcript": "hola mundo si",
      "words": [ { "word": "hola", "start": 0.0, "end": 0.5,
                   "confidence": 0.91, "speaker": 1 } ] } ] } ],
    "utterances": [ { "speaker": 1, "transcript": "hola mundo",
                      "start": 0.0, "end": 1.0, "confidence": 0.87,
                      "words": [ ... ] } ]
  }
}
```

Responses parse with the official SDK, enforced by
`tests/test_deepgram_sdk_conformance.py`:

```python
from deepgram.types.listen_v1response import ListenV1Response

ListenV1Response.model_validate(response.json())
```

Behaviour worth knowing:

- **`diarize` and `utterances` default to `false`**, exactly as at Deepgram, so
  per-word speakers need `?diarize=true`. Coro does not override vendor
  defaults to be more helpful.
- Timestamps are float **seconds**; speaker numbering is Coro's (1-based),
  passed through rather than renumbered, so labels stay comparable with
  `diarized_json`.
- A word the diarizer does not cover has **no `speaker` key** — Deepgram never
  emits a null speaker, and inventing a label would be a guess.
- `speaker_confidence` is **omitted**: Coro's diarizers binarize their
  per-frame posteriors, so the value does not exist to report.
- Diarization runs only when the response renders speakers: `diarize=true` or
  `utterances=true` here, `diarized_json` or `stream=true` on
  `/v1/audio/transcriptions`. Other requests skip it, which saves its cost
  (about 24% of throughput on CPU, see `docs/benchmark.md`).
- `Authorization` is accepted and never validated. Coro has no auth.
- `?utterances=true` roughly doubles the body, because the shape carries every
  word twice (flat and nested per utterance) — as the real API does.

### What is and isn't supported

This is a **documented subset**, not a full clone. Of Deepgram's 39
pre-recorded parameters, 3 are honoured, 3 refused, and 33 ignored:

| | parameters |
|---|---|
| **honoured** (3) | `diarize`, `utterances`, `language` |
| **refused** with a `400` (3) | `redact`, `callback`, `callback_method` |
| **accepted and ignored** (33) | everything else — `summarize`, `sentiment`, `topics`, `intents`, `detect_entities`, `paragraphs`, `search`, `multichannel`, `punctuate`, `smart_format`, `language_hint`, `redact_usage`, `model`, … |

Coro does not create Deepgram usage records. On REST and WebSocket,
`redact_usage=true` does not hide query values in server or proxy logs.

`language_hint` is accepted and ignored on REST and WebSocket, even when
repeated (`?language_hint=es&language_hint=en`). It does not bias language
detection. Use `language=es` to select a language; hints never override it.

Unhonoured parameters are **ignored**, each documented in the OpenAPI schema
with what its absence means, so a standard parameter bundle still works and a
future Deepgram flag will not break the endpoint. Features Coro does not
compute simply produce no response key.

Two are **refused**, because ignoring them fails silently instead of visibly:
`redact` would return unredacted text under a redaction request (a compliance
failure wearing a 200), and `callback` would leave a client waiting forever for
a webhook that never fires. A missing `summary` key you can see; those two you
cannot.

### Coro extension parameters

`POST /v1/listen` and `WebSocket /v1/listen` (query parameters) and
`POST /v1/audio/transcriptions` (form fields) accept extra parameters that
set the ASR Windowing geometry and VAD Segmentation for one request or connection. Vendor clients never send them, so the vendor contracts are
unchanged. When left out, `CORO_ASR_WINDOW_SECONDS`,
`CORO_ASR_WINDOW_OVERLAP_SECONDS`, `CORO_ASR_VAD` and `CORO_ASR_VAD_THRESHOLD` apply.

| parameter | meaning |
|---|---|
| `coro_window_seconds` | Window length in seconds; greater than 0. |
| `coro_overlap_seconds` | Overlap between windows in seconds; 0 or greater, shorter than the window. |
| `coro_vad` | VAD Segmentation: `enabled` or `disabled`. On a server with it disabled, the first request with `enabled` loads Silero. |
| `coro_vad_threshold` | Silero speech probability threshold; between 0 and 1 exclusive. No effect when VAD Segmentation does not run. The other Silero parameters stay the Model Slug's. |

An invalid value returns a `400` in the endpoint's own error shape; on the
WebSocket it closes the connection with an `Error` frame before any audio is
accepted.

```bash
curl -s "http://localhost:8000/v1/listen?coro_window_seconds=20&coro_overlap_seconds=1" \
  -H "Content-Type: audio/wav" --data-binary @audio.wav
```

With the OpenAI SDK, pass them through `extra_body`:

```python
client.audio.transcriptions.create(
    model="coro", file=f, extra_body={"coro_window_seconds": 20, "coro_overlap_seconds": 1}
)
```

The ASR window cache keys each entry on the window's audio, so windows cut with
an override are cached apart from windows cut with the server defaults. A
request whose `coro_vad` or `coro_vad_threshold` differs from the server's
VAD Segmentation is cached under its own ASR Fingerprint; a request that matches
the server's uses the server's keys.

Also not implemented:

- **URL ingest.** `{"url": "..."}` bodies are refused with a clear message;
  submit audio as the raw request body.
- **`listen/v2`** — WebSocket-only, and its distinguishing feature is
  contextual turn detection, which Coro has no equivalent of.
- **`interim_results`, `vad_events`, `utterance_end_ms`** — Coro emits only
  tokens it has already accepted, so every frame is final.

## Live streaming: `WebSocket /v1/listen`

Deepgram's streaming contract is a WebSocket, so Coro implements one. This is
genuine live transcription — `Results` frames are pushed as windows complete,
not after the client stops sending.

```python
import json, websockets

async with websockets.connect(
    "ws://localhost:8000/v1/listen?encoding=linear16&sample_rate=16000&diarize=true"
) as ws:
    await ws.send(pcm_chunk)  # binary frames: raw samples
    await ws.send(json.dumps({"type": "KeepAlive"}))
    print(json.loads(await ws.recv()))  # {"type": "Results", ...}
    await ws.send(json.dumps({"type": "CloseStream"}))
```

- **Audio is declared, not sniffed.** A socket has no container, so
  `encoding=linear16` is required; other encodings are refused at connect time
  with an `Error` frame rather than after a minute of noise. Non-16 kHz rates
  are resampled.
- **Control frames:** `KeepAlive`, `Finalize`, `CloseStream`.
- **Interim frames carry no speaker.** The diarization timeline is incomplete
  while audio is arriving, so a mid-stream label would be a guess later frames
  contradict. With `diarize=true` a final attributed frame is sent once the
  timeline is complete — a deliberate deviation from Deepgram, which labels
  interim words.
- The stream always ends with a `Metadata` frame.
- **A slow server delays results; it does not drop the socket.** The socket is
  always read, so keepalive pings and `KeepAlive` are answered however far
  behind transcription is. Audio waiting to be processed beyond ~33 s per
  connection is held on disk in `CORO_TRANSCRIPT_SPILL_DIR`, not in RAM. A
  client that disconnects before its results cancels the rest of its work.
  See ADR 0023.
- **Rate limits** apply: an over-limit client is denied the upgrade with HTTP
  `429`, and a stream that runs out of audio quota mid-way gets an `Error`
  frame and close code `1008`. See [Client rate limits](#client-rate-limits).

See `docs/adr/0015-vendor-native-endpoints.md` for the fidelity policy.
`/v1/audio/transcriptions` is byte-unchanged, asserted in
`tests/test_openai_formats_unchanged.py`.

> Coro currently speaks two vendor dialects — OpenAI and Deepgram. Whether a
> further dialect is added is a question of whether that vendor's contract can be
> met under the fidelity policy, not of a fixed count. See ADR 0015.

## Development

To hack on Coro, clone the repo and install into a project environment with
`uv sync`. Pick the runtime that matches your hardware — the `cpu` / `cuda`
extras are mutually exclusive and carry the matching `onnxruntime` /
`onnxruntime-genai` wheels:

```bash
git clone https://github.com/collectiveai-team/coro && cd coro
uv sync --extra cpu     # CPU-only
uv sync --extra cuda    # NVIDIA GPU
```

Add `--extra diar-pyannote` (combinable with `cpu` or `cuda`) for the gated
pyannote diarization backend — see [Diarization backends](#diarization-backends):

```bash
uv sync --extra cpu --extra diar-pyannote
```

Run the server and the checks from the project environment with `uv run`:

```bash
uv run coro             # or: uv run uvicorn coro.app:app
uv run pytest           # tests
uv run ruff check .     # lint
```

### GPU on a bare host

Running the GPU build outside the devcontainer has two gotchas:

1. **`uv run` re-syncs to the *default* environment and uninstalls the `cuda`
   extra.** Run the server with the extra explicitly so the GPU wheels stay
   installed: `uv run --extra cuda coro` (or re-run `uv sync --extra cuda`
    after any plain `uv sync` / `uv run`). (`uv tool install "coro-asr[cuda]"` is
   not affected — its environment is not re-synced.)
2. **faster-whisper (CTranslate2) needs `libcublas.so.12` + cuDNN 9**, which
   ship in the `nvidia-cublas-cu12` / `nvidia-cudnn-cu13` wheels (pulled by the
   `cuda` extra) but are **not** on the loader path by default. If you see
   `RuntimeError: Library libcublas.so.12 is not found`, prepend the wheel lib
   dirs to `LD_LIBRARY_PATH`:
   ```bash
   export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib/python3.12/site-packages/nvidia/cublas/lib:\
   $VIRTUAL_ENV/lib/python3.12/site-packages/nvidia/cudnn/lib:$LD_LIBRARY_PATH"
   ```
   The shipped Docker GPU image bakes the wheel lib dirs (cuDNN first, then
   `cu13` and `cublas`) onto `LD_LIBRARY_PATH` for you and ships on the minimal
   `nvidia/cuda:13.0.3-base` image, taking every CUDA library from the venv's
   wheels (see the `Dockerfile` runtime stage). In the
   devcontainer or a bare `uv` env — both now on the `nvidia/cuda:13.x` base,
   which ships `libcublas.so.13`, not `.so.12` — you still need the export
   above. The `onnx-asr` / `onnx-genai` backends use onnxruntime-gpu (CUDA 13,
   matching the base) and are unaffected by gotcha 2.

## License

[MIT](LICENSE) © collective.ai, jedzill4
