# ASR Benchmarking Context

This context defines the language used to compare custom ASR server implementations and decide whether disk-backed chunking is worthwhile.

## Language

**Server Process Tree**:
The benchmark target consisting of the configured server process and all descendant processes created while handling a request.
_Avoid_: Root PID only, single server PID

**Dynamic Process Tree**:
A server process tree whose descendant membership is rediscovered on every resource sample.
_Avoid_: Startup process tree

**Benchmark Run**:
A controlled comparison of one server implementation against another under the same audio input, server configuration, and hardware profile.
_Avoid_: Ad hoc timing, one-off curl

**Performance Benchmark**:
A benchmark run that measures resource usage and timing of the server process tree across a workload set, without scoring transcription quality.
_Avoid_: Resource Benchmark (legacy), accuracy benchmark

**Quality Benchmark**:
A benchmark run that scores transcription and diarization output of the server against reference STM files using MeetEval metrics, without making resource claims.
_Avoid_: Accuracy benchmark, WER-only benchmark

**Workload Item**:
One audio input plus its reference STM, transcribed once per repetition and scored once per benchmark run; the unit aggregated by both Performance Benchmark and Quality Benchmark.
_Avoid_: Single audio file, test case

**Workload Set**:
The ordered collection of workload items processed sequentially in one benchmark run.
_Avoid_: Test suite, audio batch

**Reference STM**:
The canonical reference format for both transcript and diarization quality scoring, holding speaker-attributed segments per workload item.
_Avoid_: Reference RTTM, reference transcript text file

**Hypothesis STM**:
The server's transcription response converted to STM, written per workload item and consumed by MeetEval.
_Avoid_: Hypothesis Diarization, response JSON

**MeetEval Metric Set**:
The fixed set of MeetEval scores reported for each workload item: cpWER, ORC-WER (greedy), DI-cpWER (greedy) — each on both raw and punctuation-normalized text — plus DER. siWER is excluded because SISO-WER requires unique (session, speaker) pairs, which multi-speaker meeting recordings do not satisfy.
_Avoid_: WER alone, custom metric mix, siWER

**WDER**:
Word Diarization Error Rate — speaker errors over the words present in both transcripts (correct + substituted), under MeetEval's cpWER speaker assignment. Reported as three numbers: `wder`, `wder_claimed` and `abstention_rate`. The primary metric for per-word speaker attribution; blind to segmentation and undiluted by the ASR error floor. See ADR 0009.
_Avoid_: DER for word-label changes, `cpWER − DI-cpWER` as an attribution KPI

**Unknown Speaker Sentinel**:
The `-1` hypothesis speaker label meaning "no diarization support for this word". Counted as an error in `wder` and excluded from `wder_claimed`, so abstention is measured as a coverage cost rather than credited or hidden.
_Avoid_: dropping `-1` lines, relabelling `-1` to a real speaker

**Basic Text Normalizer**:
The diacritic-preserving, language-agnostic text normalizer vendored from OpenAI Whisper (`coro/bench/normalizers/basic.py`), used as the Quality Benchmark's normalization protocol: bracketed and parenthesised content removed, lowercased, markers/symbols/punctuation mapped to spaces, whitespace collapsed. See ADR 0011.
_Avoid_: EnglishTextNormalizer, `remove_diacritics=True`, ad hoc punctuation stripping, whisper dependency

**Metric Lane**:
One of the two normalization protocols under which every WER metric in the MeetEval Metric Set is reported, per workload item and in the run-level aggregate.
_Avoid_: Normalization mode, WER variant

**Raw Metric Lane**:
The metric lane scoring Reference STM and Hypothesis STM text verbatim, so punctuation, casing and diacritics all count; it catches regressions the normalizer hides and is not comparable to published WER.
_Avoid_: Unnormalized WER, the real WER, headline lane

**Normalized Metric Lane**:
The metric lane scoring Reference STM and Hypothesis STM after applying the Basic Text Normalizer identically to both; it is the lane comparable to published WER figures.
_Avoid_: Normalized WER as a single number, punctuation-stripped WER, the corrected lane

**Server Warmup**:
A pipeline execution against a fixed warmup audio at server startup, completed before the server reports ready, so the first transcription endpoint request does not pay cold-model costs.
_Avoid_: Lazy first-request warmup, client-driven warmup

**Warmup Readiness**:
The /health flag indicating the configured transcription pipeline has completed Server Warmup and is ready to serve real requests.
_Avoid_: Capability Readiness conflation

**Benchmark Warmup Item**:
An audio request issued by the benchmark client before the measured workload set, whose response and resource samples are discarded, used to neutralize transient cold-cache effects between client and server.
_Avoid_: Real workload item with discarded results

**Warmup Audio Asset**:
The vendored short audio (whisper.cpp JFK sample) shared by Server Warmup and Benchmark Warmup, distributed inside the package so warmup never requires network access.
_Avoid_: Downloaded-on-demand warmup, synthetic silence

**Bench-Managed Server**:
A server subprocess started by the benchmark client, configured via bench CLI flags translated to CORO_ environment variables, with /health polled until Warmup Readiness before the workload set runs and torn down on bench completion or failure.
_Avoid_: In-process TestClient bench, manually-started server assumption

**Bench-Attached Server**:
A pre-existing server process the benchmark client connects to via --server-url and samples via --server-pid or --server-match, without managing its lifecycle.
_Avoid_: Bench owning a server it did not start

**Time To First Delta**:
Wall time from request start to receipt of the first `transcript.text.delta` SSE event, measured per workload item × rep when streaming is enabled in a Performance Benchmark.
_Avoid_: Time to first byte, time to consolidated response

**Backfilled Performance Column**:
A Resource CSV column whose per-(item × rep) scalar value (wall_seconds, transcription_throughput, time_to_first_delta_s) is repeated on every sampled row after the request completes.
_Avoid_: Final-row-only performance field, Backfilled Quality Column (deprecated)

**Resource CSV**:
The per-repetition sampled metrics file containing memory, IO, CPU, and GPU observations for the server process tree.
_Avoid_: Memory CSV

**Stable Resource Schema**:
A resource CSV schema that writes the same columns for every benchmark run, even when some metrics are unsupported or empty.
_Avoid_: Machine-specific CSV schema

**Sample Rate Field**:
A resource CSV field derived from the difference between consecutive cumulative counter samples divided by the observed sample duration.
_Avoid_: Average rate when referring to per-interval samples

**Observed Hardware Profile**:
The hardware mode inferred from measured runtime behavior during a benchmark run.
_Avoid_: Declared hardware profile, launch profile

**CPU+GPU Run**:
An observed hardware profile where the server process tree shows GPU memory use or sustained GPU utilization during the request.
_Avoid_: GPU-visible run

**CPU-Only Run**:
An observed hardware profile where the server process tree shows no GPU memory use and no sustained GPU utilization during the request.
_Avoid_: No-GPU-machine run

**Process-Tree PSS**:
The primary memory metric for a benchmark run, summing proportional set size across the server process tree.
_Avoid_: Headline RSS, root-PID RSS

**Process-Tree USS**:
The private-memory metric for a benchmark run, summing unique set size across the server process tree to reveal private growth or leaks.
_Avoid_: Private RSS

**Logical IO Rate**:
The rate of bytes read or written through process IO interfaces across the server process tree.
_Avoid_: Disk IO rate when referring to `rchar` or `wchar`

**Physical IO Rate**:
The rate of bytes actually read from or written to storage across the server process tree.
_Avoid_: File IO rate when referring to `read_bytes` or `write_bytes`

**Process-Tree CPU Rate**:
The interval CPU consumption rate across the server process tree, normalized so 100 percent means one fully used CPU core.
_Avoid_: Request CPU time when referring to sampled CPU rate

**Transcription Throughput**:
The amount of input audio duration processed per wall-clock second during a benchmark run.
_Avoid_: Speed when not specifying audio-seconds per wall-second

**Workload Set**:
The collection of audio inputs used to compare server implementations across meaningful duration classes.
_Avoid_: Single test file when deciding architecture value

**Transcription Endpoint**:
The `/v1/audio/transcriptions` HTTP route that accepts audio transcription requests for the packaged ASR diarization service.
_Avoid_: Pipeline endpoint, behavior-specific endpoint

**Supported Endpoint Set**:
The intentionally exposed *product* endpoints for the packaged ASR diarization service: `/health` and `/v1/audio/transcriptions`. Distinct from the **Contract Surface**.
_Avoid_: Every route from the prototype scripts

**Contract Surface**:
The endpoints that publish coro's own machine-readable contracts rather than serving transcription: `/openapi.json` (request/response), `/asyncapi.json` (SSE events) and `/docs` (one Scalar reference over both). Generated from the code, never authored. See ADR 0013.
_Avoid_: Calling these part of the Supported Endpoint Set; API docs endpoints

**Transcription Pipeline**:
The end-to-end processing path that turns an uploaded audio file into transcript, diarization, and raw-word response data.
_Avoid_: Endpoint handler, model call

**Full-Memory Pipeline**:
A transcription pipeline implementation that decodes the entire uploaded audio into PCM before chunked ASR processing.
_Avoid_: v1 pipeline, memory pipeline

**Chunked-File Pipeline** *(removed)*:
A former transcription pipeline implementation that spooled uploaded audio to a file but still materialized decoded PCM before downstream processing. It and the `chunked-file` startup selector have been removed (not aliased) and replaced by the **Streaming Pipeline**; the term is retained only as historical context. See ADR 0004.
_Avoid_: v2 pipeline, disk pipeline, active implementation, compatibility alias

**Streaming Pipeline**:
A transcription pipeline implementation that streams uploaded audio through decoding, ASR windowing, and diarization without materializing the full upload or decoded PCM.
_Avoid_: Chunked-File Pipeline, disk-backed pipeline, v2 pipeline

**Streaming Diarization Feed**:
A diarization flow where sequential PCM chunks are inserted into the online diarization model during decoding, while speaker assignment remains part of final response construction.
_Avoid_: Live speaker deltas, post-hoc full-PCM diarization

**No-Disk Audio Flow**:
A streaming audio flow where request audio is piped directly into ffmpeg rather than written to request-scoped temporary files.
_Avoid_: Temp-file fallback, disk staging, upload spooling

**ASR Windowing**:
The shared process of transcribing PCM in overlapping windows and emitting accepted transcript deltas per window.
_Avoid_: Pipeline versioning, full-audio ASR call

**Incremental ASR Windowing**:
ASR windowing fed by sequential PCM chunks while preserving the configured window and overlap semantics of full-buffer ASR windowing.
_Avoid_: Streaming ASR tuning, changed ASR windows

**Configured Transcription Pipeline**:
The transcription pipeline implementation selected at server startup for the public transcription endpoint.
_Avoid_: API version, route version

**Pipeline Dependency**:
A FastAPI dependency that provides the configured transcription pipeline to the endpoint.
_Avoid_: Direct route app-state lookup, per-request pipeline construction

**Singleton Runtime**:
The process-wide container for loaded adapters and the configured transcription pipeline.
_Avoid_: Per-request model load, route-owned runtime

**Server Startup Selection**:
The environment-backed configuration that chooses pipeline behavior, backend providers, and model selections before serving requests.
_Avoid_: Per-request model selection, route version selection

**Pipeline Selector Removal**:
The intentional removal of an obsolete configured transcription pipeline value rather than preserving it as a compatibility alias.
_Avoid_: Silent selector alias, deprecated pipeline fallback

**Settings Dependency**:
A FastAPI dependency that provides validated server settings to API code.
_Avoid_: Direct route app-state lookup, ad hoc environment reads

**Strict Startup Validation**:
Startup-time rejection of unknown pipeline, backend provider, or model-selection values.
_Avoid_: Silent fallback, request-time selector validation

**Capability Readiness**:
The health-report distinction between ASR availability, optional diarization availability, and overall transcription readiness.
_Avoid_: Single backend status, diarization-required readiness

**Audio Input**:
A package-owned representation of an uploaded audio file that can provide bytes or a temporary file path to a transcription pipeline.
_Avoid_: FastAPI UploadFile, raw bytes, temp path only

**Audio Input Cleanup**:
The audio-input-owned lifecycle that removes temporary files after transcription or streaming completes. Deletes only files the **Audio Input** itself created; a **Referenced Audio Input** is left in place.
_Avoid_: Pipeline unlink, endpoint unlink, unconditional unlink

**Referenced Audio Input**:
An **Audio Input** that points at a file the caller already owns, rather than at a spooled copy. Used by the **Offline Transcription Command**, where an owning input would delete the user's file, since both pipelines call cleanup in a `finally`.
_Avoid_: Spooled copy of a local file, owning input over a user path

**ASR Window Cache**:
A content-addressed, persistent store of per-window ASR results, keyed on each **ASR Windowing** window's canonical PCM plus an **ASR Fingerprint**. Stores only digests and transcript tokens — never audio and never decoded PCM. Disabled by default. See ADR 0016.
_Avoid_: Audio cache, PCM cache, response cache, per-request cache control

**ASR Fingerprint**:
The digest of everything outside a request that can change an ASR prediction: **Backend Provider**, **ASR Model Selection**, the provider-specific knobs that provider honours, the *resolved* device, inference runtime version, accelerator identity, **ASR Windowing** geometry, **Prompt Capability**, and a cache format version. A mismatch is a miss, never a migration.
_Avoid_: Model name alone, the `auto` device selector, including formatting parameters

**Prompt Capability**:
The explicit declaration by an **ASR Adapter** of whether its backend consumes the `prompt` argument. `faster-whisper` honours it natively; `onnx-asr` cannot (a transducer has no text input port) and `onnx-genai` does not (a GenAI streaming API gap). Prompt-honouring backends get chained **ASR Window Cache** keys, prompt-inert ones get independent per-window keys.
_Avoid_: Assuming every adapter honours the prompt because every adapter accepts one

**Offline Transcription Command**:
`coro run FILE` — transcribes a local file through the **Configured Transcription Pipeline** with no server and no upload. In-process by default; attaching to a running server is explicit via `--server-url` and never auto-probed. See ADR 0017.
_Avoid_: Auto-probing a port, spawning a server to upload to it, a second configuration vocabulary

**Pipeline Module**:
The package area that orchestrates audio IO, ASR adapters, diarization adapters, and core response transformations for a transcription pipeline.
_Avoid_: API router, core model, ASR adapter

**Transcription API Contract**:
The versioned form-request and JSON/SSE-response shape used by transcription endpoints.
_Avoid_: Internal result dict, cleanup opportunity

**Pipeline-Internal Streaming**:
Streaming behavior contained behind the configured transcription pipeline while preserving the public transcription API contract.
_Avoid_: New transcription endpoint, behavior-specific API route

**Boundary Response Schema**:
A Pydantic model used to serialize successful transcription responses and OpenAI-style error responses at the API boundary.
_Avoid_: Internal pipeline model, request form model

**Strict Transcription Response Schema**:
The property that only public transcription fields can reach a response, now carried by the **Project-Owned Transcript Model** dataclasses themselves rather than by a pydantic mirror validated per request: a dataclass rejects unknown fields at construction, which is stronger than `extra="forbid"` and costs nothing. Pinned by test rather than enforced per request (ADR 0018).
_Avoid_: Backend-native extras, permissive response object, a second pydantic copy of `TranscriptionResult`

**Transcript Source**:
The read interface every response projection renders from: restartable iterators over the five response arrays, plus the scalars derived from them. The **Streaming Pipeline** supplies one backed by the **Transcript Spill Store**, the **Full-Memory Pipeline** one over the lists it already holds, so a single implementation of each response format serves both. See ADR 0018.
_Avoid_: Passing `TranscriptionResult` to a projection, a per-pipeline response renderer

**Flat-Memory Response Rendering**:
Rendering a response body incrementally from a **Transcript Source** into a disk spool, then serving that spool with a real `Content-Length`, so no response array is ever fully resident and the HTTP framing is unchanged.
_Avoid_: Chunked transfer-encoding, materialising the body to measure it

**OpenAI-Compatible Request**:
A transcription form request that accepts OpenAI-style parameters for client compatibility without requiring every OpenAI response format.
_Avoid_: Full OpenAI API clone

**JSON Response Format Alias**:
A supported `response_format` value that maps to the same strict transcription JSON response.
_Avoid_: Separate output contract, OpenAI response-format clone

**Vendor-Native Endpoint**:
An endpoint implementing another provider's own documented contract end to end — its route, request shape, parameter defaults, response schema and error body (`POST /v1/listen` for Deepgram). Each provider owns its own contract, so no provider's format is ever extended to carry another's data. A documented subset validated against that vendor's published SDK types, never a partial clone passed off as complete. See ADR 0015.
_Avoid_: Vendor values added to `response_format`, vendor fields added to an OpenAI schema, OpenAI-style errors on a vendor route

**Per-Word Speaker Attribution**:
The speaker label assigned to each individual word by maximum overlap against the diarization timeline, carried in `word_segments` alongside the word's real ASR timing and confidence. Reachable at the HTTP boundary only through a Vendor-Native Endpoint, because no OpenAI type has a slot for it. See ADR 0014.
_Avoid_: Segment speaker broadcast onto words, interpolated word timings

**Compatibility Model Field**:
The OpenAI-compatible request `model` field accepted by the transcription endpoint but not used for runtime model selection.
_Avoid_: Per-request model selection, configured model

**OpenAI-Style Error**:
A transcription endpoint error response shaped as an OpenAI-style `error` object rather than FastAPI's default `detail` object.
_Avoid_: FastAPI default error

**Transcription Exception Handler**:
An app-level handler that converts typed transcription exceptions into OpenAI-style error JSON responses.
_Avoid_: Inline error response branches, FastAPI default handler

**Transcription Response**:
The enriched transcription response containing transcript segments, word segments, diarization, transcript convenience data, and raw words.
_Avoid_: Minimal OpenAI text response

**OpenAI-Exact SSE**:
The streaming transcription event contract that matches OpenAI event framing without package-specific progress events.
_Avoid_: Progress extension, package-specific SSE

**Core Boundary**:
The package boundary containing API-agnostic datamodels, interfaces, and pure transcript or diarization transformations.
_Avoid_: Shared FastAPI utilities, route helpers

**Project-Owned Transcript Model**:
A core token, segment, speaker timeline, or response model defined by this package rather than by an ASR backend library. These models live in the concern-grouped `coro/core/models/` tree (transcript, response, events) rather than inline next to behavior. See ADR 0006.
_Avoid_: Whisperlivekit token, backend segment, in-file model definition

**Model Module Tree**:
The policy that shared/boundary data models move into dedicated model modules (`core/models/` for domain types, `bench/models/` for benchmark tooling), while truly module-private one-offs may stay in-file.
_Avoid_: Monolithic `types.py`, bench models under `core/`, relocating private parsing structs

**Audio Module**:
The package area for audio decoding, PCM streaming, upload spooling, and audio constants.
_Avoid_: API utility, core helper, ASR adapter

**ASR Adapter**:
A model integration that produces transcript tokens from audio while hiding backend-specific model APIs.
_Avoid_: Transcription engine wrapper, route model

**VAD Segmentation**:
An ASR Adapter wrapper that splits each ASR Windowing window into Speech Spans, sends them to the wrapped ASR Adapter one at a time or in batches of up to 8, and shifts the returned tokens by the Speech Span's start. It is not diarization: it splits speech from non-speech, not one speaker from another. A request can turn it on or off and set its threshold with `coro_vad` and `coro_vad_threshold`.
_Avoid_: Speech Segmentation, Segmentation (alone)

**Speech Segmenter**:
The port that finds Speech Spans in 16 kHz PCM.
_Avoid_: VAD model

**Speech Span**:
A `[start, end)` range of samples, within one window, that the Speech Segmenter classifies as speech.
_Avoid_: VAD segment, chunk

**Adapter Concurrency Policy**:
The adapter-owned rule for serializing or allowing concurrent model calls based on backend safety.
_Avoid_: Global pipeline lock, assumed backend safety

**Sticky Language Detection**:
Request-scoped auto language identification for an **ASR Adapter** that
exposes it (duck-typed `detect_language`, not part of the **ASR Adapter**
protocol — today only `onnx-canary-split`): the first window whose detection
succeeds fixes the language for every later window of the same
request/connection, replacing per-frame language switching with one decision
per recording. State lives with the pipeline call (`LanguageState`), never
inside the shared adapter instance, so concurrent requests never see each
other's detection. An explicit request language always wins outright and
skips detection entirely. See ADR 0019.
_Avoid_: Per-frame/per-window language switching, adapter-owned language state, assuming every ASR Adapter can detect language

**Fallback Language**:
The language an **ASR Adapter** decodes with when a request carries none and
**Sticky Language Detection** either is unavailable or never yields one
(`asr_fallback_language`, `CORO_ASR_FALLBACK_LANGUAGE`, default `en`). Server
Warmup passes it explicitly for backends that publish one.
_Avoid_: A hardcoded silent default hidden inside a backend, per-window fallback re-evaluation

**ML Model Integration**:
A package module under `backends/` that adapts an external ASR or diarization backend.
_Avoid_: Pydantic model, response schema

**Backend Provider**:
An external integration selected to provide ASR or diarization model access for the server.
_Avoid_: Model name, capability type

**Capability-First Backend Layout**:
A `backends/` package structure organized by capability first — `backends/asr/` and `backends/diarization/` subpackages, each owning its **Backend Adapter Factory** — rather than by backend provider. A provider that supplies one capability lives wholly in that capability's subpackage; a provider spanning both is split across subpackages with any backend-specific shared setup extracted, not duplicated. See ADR 0007 (supersedes the former Provider-First Backend Layout in ADR 0001).
_Avoid_: Provider-first backend tree, duplicated provider setup, capability code split across unrelated directories

**ASR Model Selection**:
The model identifier passed to the configured ASR backend provider — Hugging Face-style
(`openai/whisper-medium`) unless the provider defines its own catalogue handle, as
`onnx-asr` does for the models it curates (`nemo-parakeet-tdt-0.6b-v3`), or a **Model
Slug** resolves it. The rule is that the identifier is whatever the provider resolves,
never a package-invented short alias.
_Avoid_: ASR backend, provider name, package-invented short alias

**Model Slug**:
A short `model_asr` value (`canary-1b-v2`, `parakeet-tdt-0.6b-v3`,
`whisper-large-v3-turbo`, `whisper-large-v3`) that resolves to a complete,
known-good ASR configuration — `backend_asr`, the underlying model id, and both
quantization selectors — in one step, so a slug alone is enough to pick a
model without also knowing which backend drives it. Precedence is per field:
an operator-set value always wins over the slug's own default. A `model_asr`
that is not a registered slug passes through verbatim as the raw model id/path
for an explicitly given `backend_asr` — the pre-slug behaviour, kept
byte-for-byte. See ADR 0020.
_Avoid_: Backend name as model selection, a slug that only sets one field, silently guessing a backend from an unrecognised model id

**Diarization Model Selection**:
The Hugging Face-style model identifier passed to the configured diarization backend provider. The package is distributed under MIT, so a selection that is named as a default, a recommendation, or an example must be permissively licensed; a non-commercial selection may only be named as a comparative reference and must be labelled with its license.
_Avoid_: Diarization backend, provider name, unlabelled non-commercial model

**Diarization Adapter**:
A model integration that produces speaker timeline segments from audio while hiding backend-specific diarization APIs.
_Avoid_: ASR backend, speaker helper

**Diarization Flow**:
The adapter-owned choice of batch or incremental speaker timeline generation for a transcription pipeline.
_Avoid_: Pipeline-owned diarization algorithm, forced batch diarization

**Diarization Post-Processing Configuration**:
The threshold source a NeMo Diarization Adapter applies to raw Sortformer speaker-activity predictions before emitting segments: `none` (the default) keeps NeMo's own unconfigured baseline, a named preset or a custom YAML path overrides it. Coro vendors NVIDIA's own published presets without computing or recommending threshold values itself; see ADR 0010.
_Avoid_: A coro-tuned default, a benchmark-optimized threshold set

**Target Scoring Collar**:
The DER scoring collar a vendored post-processing parameter set was optimised against, recorded alongside the set itself. Zero-collar scoring rewards boundary precision and near-zero padding; collar-tolerant scoring rewards generous padding and aggressive short-segment deletion. Pairing a parameter set with a different collar is a measurement error, not a preference.
_Avoid_: One universal parameter set, collar-agnostic thresholds

**Speaker-Count Post-Processing Gate**:
The rule that suppresses the **Diarization Post-Processing Configuration** when the estimated speaker count exceeds a configured ceiling, falling back to NeMo's baseline for that recording only. NVIDIA reports the tuned thresholds improve DER at four or fewer speakers and degrade it at five or more, because short-segment deletion destroys the fragmentary evidence for the additional speakers. Unobservable while a 4-speaker **Diarization Model Selection** is configured, since the estimate can never exceed 4.
_Avoid_: Unconditional post-processing, a gate on reference speaker count

**ASR-Only Server**:
A valid server configuration with an ASR adapter and no diarization adapter.
_Avoid_: Not-ready server, failed diarization server

**Backend Adapter Factory**:
Startup code that creates ASR and diarization adapters from backend provider and model selections.
_Avoid_: Pipeline-owned backend construction, direct provider calls

## Relationships

- A **Benchmark Run** processes a **Workload Set** of **Workload Item** values sequentially against one server process tree.
- A **Server Process Tree** is sampled as a **Dynamic Process Tree** during each workload item request.
- A **Performance Benchmark** writes one **Resource CSV** per (workload item × repetition) plus a run-level performance summary aggregating across the workload set.
- A **Quality Benchmark** writes one MeetEval result per workload item plus a run-level quality summary produced by `combine_error_rates` across the workload set.
- A **Performance Benchmark** and a **Quality Benchmark** may share one benchmark run; both consume the same hypothesis from the same request.
- A **Resource CSV** uses a **Stable Resource Schema** across hardware profiles and contains only resource and timing columns; quality columns are not embedded.
- A **Quality Benchmark** computes the **MeetEval Metric Set** for each workload item using its **Reference STM** and the converted **Hypothesis STM**.
- A **Quality Benchmark** reports every WER metric in both the **Raw Metric Lane** and the **Normalized Metric Lane**, per **Workload Item** and in the run-level aggregate; neither lane is reported alone.
- DER belongs to no **Metric Lane** — it scores speaker time rather than text — and is reported once.
- The **Normalized Metric Lane** applies the **Basic Text Normalizer** identically to the **Reference STM** and the **Hypothesis STM** at scoring time, leaving both artifacts unmodified on disk.
- The **Basic Text Normalizer** preserves diacritics; the Whisper English normalizer is used for no language.
- A rendered **Quality Benchmark** report labels each table with the **Metric Lane** that produced its figures.
- A **Resource CSV** contains both cumulative counters and **Sample Rate Field** values.
- An **Observed Hardware Profile** is inferred from measurements, not from how the server was launched.
- A **CPU+GPU Run** requires GPU activity attributable to the **Server Process Tree**.
- A **CPU-Only Run** can occur even when a GPU is visible but unused by the **Server Process Tree**.
- **Process-Tree PSS** is the headline memory comparison for a **Performance Benchmark**.
- **Process-Tree USS** is the private-growth companion to **Process-Tree PSS**.
- **Logical IO Rate** describes pipeline work during a **Performance Benchmark**.
- **Physical IO Rate** describes storage pressure during a **Performance Benchmark**.
- **Process-Tree CPU Rate** describes compute pressure during a **Performance Benchmark**.
- **Transcription Throughput** is the headline timing comparison for a **Performance Benchmark**.
- A **Workload Set** for deciding disk-backed chunking value includes short, medium, and long audio inputs.
- **Server Warmup** runs at startup against the **Warmup Audio Asset**, gates **Warmup Readiness** on the `/health` response, and is enabled by default.
- **Server Warmup** failures fail server startup loudly rather than allowing degraded readiness.
- A **Benchmark Warmup Item** is optional, opt-in via the benchmark CLI, runs once before the first measured workload item, and reuses the **Warmup Audio Asset**.
- The **Warmup Audio Asset** is vendored inside the package so neither **Server Warmup** nor **Benchmark Warmup Item** requires network access.
- A **Benchmark Run** uses a **Bench-Managed Server** by default and a **Bench-Attached Server** when `--server-url` is passed; the two modes are mutually exclusive.
- A **Bench-Managed Server** is configured by translating bench CLI flags into the same `CORO_` environment variables used for **Server Startup Selection**.
- A **Bench-Managed Server** is considered ready only once `/health` reports both **Capability Readiness** and **Warmup Readiness**.
- A **Bench-Attached Server** identifies its **Server Process Tree** root from `--server-pid`, or by resolving `--server-match` to exactly one process tree outside the benchmark client's own; an unresolved or ambiguous match fails the **Benchmark Run** rather than sampling an unrelated process.
- A **Reference STM** is regenerated on every **Benchmark Run** unless reuse is explicitly opted into, so it never freezes against an older STM builder.
- Diarization is enabled by default for both quality and performance subcommands so the **Quality Benchmark** can report cpWER, ORC-WER, DI-cpWER, and DER, and the **Performance Benchmark** measures the production-shaped pipeline.
- The **Supported Endpoint Set** contains `/health` and the `/v1/audio/transcriptions` **Transcription Endpoint** only.
- The **Transcription Endpoint** receives the **Configured Transcription Pipeline** through a **Pipeline Dependency**.
- API code receives **Server Startup Selection** through a **Settings Dependency**.
- A **Pipeline Dependency** returns the **Configured Transcription Pipeline** from the **Singleton Runtime**.
- The default **Configured Transcription Pipeline** is the **Full-Memory Pipeline**.
- The **Streaming Pipeline** is selected with the startup value `streaming`; the **Full-Memory Pipeline** is selected with `full-memory`. There is no `chunked-file` selector — it was removed, and **Strict Startup Validation** rejects it.
- **Server Startup Selection** uses the `CORO_` environment prefix for pipeline, backend provider, and model selection settings.
- **Server Startup Selection** uses **Strict Startup Validation** for selector values.
- The default ASR **Backend Provider** is `onnx-asr`.
- The default diarization **Backend Provider** is `none`; an **ASR-Only Server** is the
  out-of-the-box configuration by explicit decision, not by omission.
- The default **ASR Model Selection** is `nemo-parakeet-tdt-0.6b-v3`.
- The default **ASR Model Selection** runs unquantized; `int8` is a memory-fitting
  option for it, never a throughput one.
- When NeMo diarization is enabled without an explicit **Diarization Model Selection**, the default is `nvidia/diar_streaming_sortformer_4spk-v2` (CC-BY-4.0).
- Every **Diarization Model Selection** the project names carries a documented license; a non-commercially licensed model — such as the batch Sortformer `nvidia/diar_sortformer_4spk-v1` (CC-BY-NC-4.0) — is never a default, a recommendation, or an unannotated example.
- A diarization **Backend Provider** other than `none` combined with an empty **Diarization Model Selection** fails **Strict Startup Validation**; it never degrades silently to an **ASR-Only Server**.
- A **Configured Transcription Pipeline** preserves the public **Transcription API Contract** while changing internal processing behavior.
- `/health` reports **Server Startup Selection**, **Capability Readiness**, and **Warmup Readiness** rather than one ambiguous backend field.
- The **Full-Memory Pipeline** and **Streaming Pipeline** both use shared **ASR Windowing**; they differ in how PCM is sourced.
- A **Transcription Pipeline** receives **Audio Input** rather than FastAPI upload objects, raw bytes only, or temporary file paths only.
- **Audio Input** owns **Audio Input Cleanup** for any temporary file it creates, and a **Referenced Audio Input** owns none.
- The **ASR Window Cache** wraps the **ASR Adapter** as a decorator built by the **Backend Adapter Factory**, so it applies identically to the **Full-Memory Pipeline**, the **Streaming Pipeline** and the live socket.
- **Server Warmup** runs against the unwrapped **ASR Adapter**, never through the **ASR Window Cache**, so **Warmup Readiness** still means a model loaded and ran.
- An **ASR Window Cache** key combines a window's canonical PCM, a normalised language, the prompt when the **Prompt Capability** is present, and the **ASR Fingerprint**; response-formatting, diarization and concurrency settings are excluded by design.
- The **ASR Window Cache** directory is resolved and rejected for RAM-backed filesystems during **Strict Startup Validation**, using the same probe as the transcript spill directory.
- The **Offline Transcription Command** uses a **Referenced Audio Input** and a lazily-constructed **ASR Adapter**, so a fully-cached run neither deletes the input nor loads a model.
- A **Pipeline Module** owns orchestration for one or more **Transcription Pipeline** implementations.
- A **Transcription API Contract** is preserved by the **Transcription Endpoint** unless a new public contract is intentionally introduced.
- A **Boundary Response Schema** defines response and error JSON shapes without replacing multipart form parsing with a request body model.
- A **Strict Transcription Response Schema** prevents backend-native fields from leaking into public transcription responses.
- A **Transcription Pipeline** exposes its transcript as a **Transcript Source**; every **Vendor-Native Endpoint** projection renders from that interface, never from a pipeline-specific type, so the two pipelines emit byte-identical bodies by construction.
- **Flat-Memory Response Rendering** applies to both the SSE and the non-SSE JSON paths, so the **Streaming Pipeline**'s bounded-memory guarantee holds on every request rather than only when `stream=true`.
- An **OpenAI-Compatible Request** returns a **Transcription Response** in the current package contract.
- Supported **JSON Response Format Alias** values do not change the response schema.
- A **Compatibility Model Field** never overrides **Server Startup Selection**.
- Transcription endpoints return **OpenAI-Style Error** responses for request and processing failures.
- **Transcription Exception Handler** converts typed validation, readiness, and processing failures into **OpenAI-Style Error** responses.
- Streaming transcription uses **OpenAI-Exact SSE** rather than package-specific progress events.
- The **Core Boundary** excludes FastAPI request parsing, response classes, route dependencies, and HTTP errors.
- A **Project-Owned Transcript Model** crosses package boundaries; backend-native types are converted at adapter edges.
- A **Model Module Tree** keeps boundary models in `core/models/` and bench tooling models in `bench/models/`; module-private one-offs (e.g. `LatencyTierParams`, the `/proc` parsing structs, `GpuDevice`) may stay in-file.
- The **Audio Module** owns ffmpeg and PCM IO concerns outside the **Core Boundary**.
- An **ASR Adapter** and a **Diarization Adapter** are separate capabilities that orchestration combines into an API response.
- An **ASR Adapter** owns its **Adapter Concurrency Policy**.
- An **ASR-Only Server** is ready when the ASR adapter is available, even if no **Diarization Adapter** is configured.
- A **Transcription Pipeline** depends on **ASR Adapter** and **Diarization Adapter** protocols, not directly on a **Backend Provider**.
- A **Diarization Adapter** owns its **Diarization Flow** while preserving the speaker timeline output expected by pipelines.
- A **Backend Adapter Factory** creates adapters during startup from configured backend providers and model selections.
- A **ML Model Integration** is distinct from core schemas and internal data types.
- A **Backend Provider** may provide ASR, diarization, or both capabilities.
- **ML Model Integration** modules use a **Capability-First Backend Layout**.
- **ASR Model Selection** and **Diarization Model Selection** are configured independently, even when they use the same **Backend Provider**.
- The batch and streaming NeMo **Diarization Flows** apply the identical resolved **Diarization Post-Processing Configuration** for the same setting, resolved once and shared between them.
- Every vendored **Diarization Post-Processing Configuration** preset records its **Target Scoring Collar**; a benchmark lane selects the preset matching the collar it scores at.
- Both NeMo **Diarization Flows** apply the same **Speaker-Count Post-Processing Gate** before emitting segments.
- Building the streaming **Diarization Flow** does not mutate the Sortformer model state the batch **Diarization Flow** reads; latency-tier parameters are scoped to each model call.

## Example Dialogue

> **Dev:** "Should the benchmark track only the PID passed with `--server-pid`?"
> **Domain expert:** "No — compare the whole **Server Process Tree**, because upload handling, ffmpeg, workers, and model execution may live in child processes."

> **Dev:** "Can we discover child processes once before the request starts?"
> **Domain expert:** "No — sample a **Dynamic Process Tree** so transient children like ffmpeg are included."

> **Dev:** "Can we compare summed RSS across the process tree?"
> **Domain expert:** "Keep RSS as secondary data, but use **Process-Tree PSS** as the headline because shared pages would otherwise be double-counted."

> **Dev:** "If v1 streams through temp files, should we look only at disk writes?"
> **Domain expert:** "No — compare **Logical IO Rate** for pipeline work and **Physical IO Rate** for actual storage pressure, because page cache can hide physical IO."

> **Dev:** "Can request wall time tell us whether v1 costs more CPU?"
> **Domain expert:** "No — include **Process-Tree CPU Rate** because disk-backed chunking may trade memory for CPU work."

> **Dev:** "Should total wall time be the headline timing result?"
> **Domain expert:** "Keep it, but use **Transcription Throughput** as the headline so results compare across audio durations."

> **Dev:** "Can one short audio file tell us whether disk-backed chunking matters?"
> **Domain expert:** "No — use a **Workload Set** with short, medium, and long inputs because memory savings scale with input duration."

> **Dev:** "Should resource numbers be ignored when transcripts differ?"
> **Domain expert:** "Not for the **Performance Benchmark** — quality is scored separately by the **Quality Benchmark**, while performance is about resource usage and timing."

> **Dev:** "Can we compute WER or DER from whatever looks like ground truth in the repo?"
> **Domain expert:** "No — score a **Quality Benchmark** only against an explicit **Reference STM** for each **Workload Item**."

> **Dev:** "Does the server need to return RTTM for diarization scoring?"
> **Domain expert:** "No — the benchmark converts the transcription response to a **Hypothesis STM** and MeetEval scores DER against the **Reference STM**."

> **Dev:** "Should we report only WER for the **Quality Benchmark**?"
> **Domain expert:** "No — report the **MeetEval Metric Set** (cpWER, ORC-WER, DI-cpWER, DER) because each captures a different speaker-attribution assumption."

> **Dev:** "Should the **MeetEval Metric Set** include siWER as well?"
> **Domain expert:** "No — siWER assumes one speaker per session, which no **Workload Item** with a multi-speaker **Reference STM** satisfies."

> **Dev:** "Did per-word speaker attribution improve? `cpWER − DI-cpWER` barely moved."
> **Domain expert:** "That KPI reads hypothesis stream count, not attribution — use **WDER**, and read `wder_claimed` against `abstention_rate` rather than the headline alone."

> **Dev:** "Can we just strip punctuation and collapse whitespace before scoring WER?"
> **Domain expert:** "No — use the **Basic Text Normalizer** for the **Normalized Metric Lane**, because a locally invented normalization is not comparable to any published Spanish WER."

> **Dev:** "Should we strip accents so `está` and `esta` stop counting as errors?"
> **Domain expert:** "No — the **Basic Text Normalizer** preserves diacritics, because `esta`/`está` and `ano`/`año` are distinct Spanish words and collapsing them understates error."

> **Dev:** "Whisper ships an English normalizer that handles contractions — should we use it when the audio is English?"
> **Domain expert:** "No — the English normalizer is used for no language; both lanes use the same **Basic Text Normalizer** so results stay comparable across the **Workload Set**."

> **Dev:** "Now that we have a real protocol, can we drop the un-normalized numbers?"
> **Domain expert:** "No — report both. Normalization is not neutral, and the **Raw Metric Lane** is the only thing that catches a punctuation or casing regression."

> **Dev:** "Should the normalizer rewrite the **Reference STM** and **Hypothesis STM** files?"
> **Domain expert:** "No — normalize at scoring time only, so the artifacts stay intact and the **Raw Metric Lane** remains recoverable."

> **Dev:** "Should the sampled metrics file still be called `memory_N.csv`?"
> **Domain expert:** "No — use a **Resource CSV** because the file contains memory, IO, CPU, and GPU observations."

> **Dev:** "Should CPU-only and GPU runs have different CSV columns?"
> **Domain expert:** "No — use a **Stable Resource Schema** so notebooks can compare runs without schema branching."

> **Dev:** "Where should MeetEval scores be stored?"
> **Domain expert:** "In a **Quality Benchmark** artifact per **Workload Item**, plus a run-level summary — not embedded in the **Resource CSV**."

> **Dev:** "Should the **Resource CSV** still carry single WER and DER columns?"
> **Domain expert:** "No — quality lives in the **Quality Benchmark** artifact; the **Resource CSV** holds only resource and timing fields."

> **Dev:** "Should the server be considered ready as soon as adapters load?"
> **Domain expert:** "No — `/health` waits for **Warmup Readiness** because **Server Warmup** must run before the first real request."

> **Dev:** "Should the benchmark download a warmup clip on first run?"
> **Domain expert:** "No — the **Warmup Audio Asset** is vendored, so neither **Server Warmup** nor a **Benchmark Warmup Item** needs network access."

> **Dev:** "Should we write only IO rates?"
> **Domain expert:** "No — write cumulative counters and **Sample Rate Field** values so rates can be audited or recomputed."

> **Dev:** "Should we label a run CPU-only because we hid CUDA at launch?"
> **Domain expert:** "No — use the **Observed Hardware Profile** inferred from measured runtime behavior."

> **Dev:** "If `nvidia-smi` shows an idle GPU, is that a **CPU+GPU Run**?"
> **Domain expert:** "No — it is only a **CPU+GPU Run** when GPU activity is attributable to the **Server Process Tree**."

> **Dev:** "Should full-memory and chunked processing be exposed as `/v1` and `/v2` routes?"
> **Domain expert:** "No — they are **Transcription Pipeline** choices behind one **Transcription Endpoint**, selected as the **Configured Transcription Pipeline** at startup."

> **Dev:** "Should the packaged server keep `/`, `/asr`, `/v1/listen`, `/v1/models`, or behavior-specific transcription routes because the prototype has them?"
> **Domain expert:** "No — the **Supported Endpoint Set** is limited to `/health` and `/v1/audio/transcriptions`."

> **Dev:** "Should full-memory and disk-backed behavior remain separately benchmarkable?"
> **Domain expert:** "Yes — keep them as separately named **Transcription Pipeline** implementations, not separate public API versions."

> **Dev:** "What should replace `V1Pipeline` and `V2Pipeline`?"
> **Domain expert:** "Use **Full-Memory Pipeline** and **Streaming Pipeline**, with `full-memory` as the default configured value."

> **Dev:** "Does the **Full-Memory Pipeline** mean one ASR call over the whole file?"
> **Domain expert:** "No — both pipelines use **ASR Windowing**; full-memory means the PCM source is fully decoded in memory first."

> **Dev:** "Should the merged endpoint read uploads into bytes before calling the configured pipeline?"
> **Domain expert:** "No — wrap the upload as **Audio Input** so the **Full-Memory Pipeline** can read bytes and the **Streaming Pipeline** can spool to a path."

> **Dev:** "Can `coro run` wrap the user's file in an **Audio Input** like an upload?"
> **Domain expert:** "Only as a **Referenced Audio Input**. Both pipelines call **Audio Input Cleanup** in a `finally`, so an owning input over a user path deletes their file on every successful run."

> **Dev:** "Changing `response_format` gives a different response — shouldn't it be in the **ASR Window Cache** key?"
> **Domain expert:** "No. It changes only how the same tokens are rendered, and the **ASR Adapter** never sees it. Including it would halve the hit rate for no correctness gain — same for `diarize`, `stream`, `temperature` and the concurrency knobs."

> **Dev:** "The device setting is unchanged between the two hosts, so can they share a cache?"
> **Domain expert:** "Not if it says `auto`. `auto` is not a device — it resolves to CPU on one host and CUDA on another, and those disagree on token probabilities by up to 4e-4. The **ASR Fingerprint** records the *resolved* device plus the accelerator identity for exactly this reason."

> **Dev:** "The default backend ignores the prompt, so should we drop the prompt from the key everywhere?"
> **Domain expert:** "Only where the **Prompt Capability** says it is inert. `faster-whisper` honours `initial_prompt`, so dropping it there would serve results computed under a different prompt. And the capability itself belongs in the **ASR Fingerprint**, so a backend that later gains it invalidates rather than reuses."

> **Dev:** "Should `coro run` check whether a server is already listening and use it if so?"
> **Domain expert:** "No — attaching is explicit via `--server-url`. A command that behaves differently depending on what happens to be bound to a port is not reproducible, and an attached run is governed by the server's configuration, so it would silently ignore the flags you passed."

> **Dev:** "Should the chunked pipeline delete the temporary upload path when it finishes?"
> **Domain expert:** "No — **Audio Input Cleanup** owns temporary file removal, including after streaming completes."

> **Dev:** "Should route handlers read `request.app.state.runtime` directly?"
> **Domain expert:** "No — use a **Pipeline Dependency** and **Settings Dependency** so API dependencies are explicit and overrideable."

> **Dev:** "Should `get_pipeline()` construct a new pipeline for every request?"
> **Domain expert:** "No — it returns the configured pipeline from the **Singleton Runtime** so loaded models are shared."

> **Dev:** "Should clients choose the pipeline or model per request?"
> **Domain expert:** "No — **Server Startup Selection** chooses the pipeline, backend providers, and model selections before requests are served."

> **Dev:** "Should an unknown pipeline value fall back to `full-memory`?"
> **Domain expert:** "No — **Strict Startup Validation** rejects unknown selector values before the server starts."

> **Dev:** "What ASR model should be used when no ASR model environment variable is set?"
> **Domain expert:** "Use `nemo-parakeet-tdt-0.6b-v3` as the default **ASR Model Selection**.
> It was measured faster and no worse than `openai/whisper-medium` on English meetings, and
> materially better on Spanish."

> **Dev:** "What backend providers should be used with no environment variables?"
> **Domain expert:** "Use `onnx-asr` for ASR and `none` for diarization."

> **Dev:** "Should we set `int8` quantization by default so the CPU path is faster?"
> **Domain expert:** "No — for the default transducer **ASR Model Selection** int8 measured
> no throughput gain and a small WER cost. It is a memory-fitting tool only."

> **Dev:** "The Sortformer v2.1 model card reports much better AMI DER — should it be the
> default **Diarization Model Selection**?"
> **Domain expert:** "Not on our evidence. The A/B on AMI did not reproduce that gain, so the
> default stays `nvidia/diar_streaming_sortformer_4spk-v2`. Defaults follow measurements taken
> on this pipeline, not model-card claims."

> **Dev:** "Should model selections use short names like `whisper-medium` or full names?"
> **Domain expert:** "Never a package-invented short alias. Use the identifier the **Backend
> Provider** itself resolves — Hugging Face-style full names such as `openai/whisper-medium`
> and `nvidia/diar_streaming_sortformer_4spk-v2`, or a provider's own catalogue handle where
> it has one, as `onnx-asr` does with `nemo-parakeet-tdt-0.6b-v3`."

> **Dev:** "If NeMo diarization is enabled without a model setting, what should load?"
> **Domain expert:** "Use `nvidia/diar_streaming_sortformer_4spk-v2` as the default **Diarization Model Selection**."

> **Dev:** "Can we show the batch Sortformer `nvidia/diar_sortformer_4spk-v1` as an example **Diarization Model Selection**?"
> **Domain expert:** "No — it is licensed CC-BY-NC-4.0 while the package ships under MIT. Name it only as a comparative reference, always labelled with its license, and use the CC-BY-4.0 `nvidia/diar_streaming_sortformer_4spk-v2` for defaults, recommendations, and examples."

> **Dev:** "Should `/health` still return one `backend` field?"
> **Domain expert:** "No — it should expose **Server Startup Selection** and **Capability Readiness**, including optional diarization status."

> **Dev:** "Should route handlers own the 30-second chunk loop and response assembly?"
> **Domain expert:** "No — a **Pipeline Module** orchestrates that work so API routers stay thin."

> **Dev:** "Can we rename response fields while adding Pydantic models?"
> **Domain expert:** "No — Pydantic models should preserve the **Transcription API Contract** for the **Transcription Endpoint**."

> **Dev:** "Should Pydantic models define the multipart transcription request?"
> **Domain expert:** "No — use **Boundary Response Schema** models for successful and error JSON responses, while the route keeps multipart form parsing."

> **Dev:** "Can backend-specific fields pass through the response model as extras?"
> **Domain expert:** "No — the **Strict Transcription Response Schema** property means a backend-native field cannot be constructed onto a response type at all. It used to be checked by validating into a pydantic mirror on every request; that mirror was most of the response path's memory cost, and a dataclass already refuses unknown fields, so the check moved to a test."

> **Dev:** "The JSON response is only built once at the end — surely materialising it there is harmless?"
> **Domain expert:** "It is O(audio length) with no ceiling, which is exactly what the **Streaming Pipeline** exists to avoid, and `stream=false` is the default on both vendor endpoints — so without **Flat-Memory Response Rendering** the guarantee applied to a minority of requests."

> **Dev:** "If we stream the body out, we lose `Content-Length` — that's just how streaming works, right?"
> **Domain expert:** "Only if you stream it straight to the socket. Render it into a spool first and the size is a `stat` away, so the framing stays exactly what both vendors emit. The cost is one write and read of a body far smaller than the transcript spill beside it."

> **Dev:** "Can v2 remove ignored form fields while adding Pydantic request models?"
> **Domain expert:** "No — v1 and v2 preserve the same **Transcription API Contract** request fields for now."

> **Dev:** "If a client sends OpenAI-style form fields, should the server emulate every OpenAI response format?"
> **Domain expert:** "No — an **OpenAI-Compatible Request** is accepted for client compatibility, but the server returns the **Transcription Response** contract."

> **Dev:** "Should `verbose_json` and `diarized_json` produce different response schemas?"
> **Domain expert:** "No — they are **JSON Response Format Alias** values for the same strict transcription response."

> **Dev:** "If a request sends `model=small`, should it override `CORO_MODEL_ASR`?"
> **Domain expert:** "No — `model` is a **Compatibility Model Field** and **Server Startup Selection** remains authoritative."

> **Dev:** "Can transcription endpoints use FastAPI's default `detail` error object?"
> **Domain expert:** "No — transcription failures use an **OpenAI-Style Error** so OpenAI-compatible clients can parse them consistently."

> **Dev:** "Should route handlers directly return JSON error responses for each failure branch?"
> **Domain expert:** "No — raise typed failures and let the **Transcription Exception Handler** produce the **OpenAI-Style Error** response."

> **Dev:** "Can v2 emit custom `transcript.progress` events because disk-backed processing has progress information?"
> **Domain expert:** "No — public streaming uses **OpenAI-Exact SSE**, so progress remains internal unless a future contract adds it."

> **Dev:** "Can a helper that accepts `UploadFile` and raises `HTTPException` live in core because both APIs use it?"
> **Domain expert:** "No — the **Core Boundary** contains only API-agnostic datamodels, interfaces, and pure transformations."

> **Dev:** "Can pipelines pass backend-native token objects around because that is what the prototype uses?"
> **Domain expert:** "No — package boundaries use **Project-Owned Transcript Model** types, and adapters translate backend-native objects."

> **Dev:** "Should ffmpeg conversion live in core because both API versions use it?"
> **Domain expert:** "No — audio decoding and PCM IO belong in the **Audio Module**, while core stays pure."

> **Dev:** "Should `models/asr` own diarization because one provider exposes ASR and diarization from the same engine today?"
> **Domain expert:** "No — an **ASR Adapter** produces transcript tokens and a **Diarization Adapter** produces speaker timelines, even if one library currently supplies both."

> **Dev:** "Can `models` refer to both Pydantic models and ASR model integrations?"
> **Domain expert:** "No — `backends/` contains **ML Model Integration** modules, while core data shapes live in schemas or types."

> **Dev:** "If Faster Whisper provides ASR and NeMo provides Sortformer, are those models or backends?"
> **Domain expert:** "They are **Backend Provider** values; `openai/whisper-medium` is an **ASR Model Selection** and `nvidia/diar_streaming_sortformer_4spk-v2` is a **Diarization Model Selection**."

> **Dev:** "Should backend modules be split first by ASR versus diarization?"
> **Domain expert:** "Yes — use a **Capability-First Backend Layout** (`backends/asr/`, `backends/diarization/`) so each capability's adapters share a **Backend Adapter Factory** and startup selector; a provider spanning both is split across the subpackages. See ADR 0007, which supersedes the earlier provider-first answer."

> **Dev:** "Should pipelines call Faster Whisper or NeMo directly because they own the selected models?"
> **Domain expert:** "No — a **Backend Adapter Factory** creates **ASR Adapter** and **Diarization Adapter** instances, and pipelines call only those protocols."

> **Dev:** "Should the pipeline lock every ASR call because Faster Whisper may mutate state?"
> **Domain expert:** "No — the **ASR Adapter** owns the **Adapter Concurrency Policy** and locks only when its backend requires it."

> **Dev:** "Should the server fail startup if diarization is not configured?"
> **Domain expert:** "No — an **ASR-Only Server** is valid and returns a transcription response without speaker attribution."

> **Dev:** "Should pipelines force diarization to be batch or streaming?"
> **Domain expert:** "No — the **Diarization Adapter** owns the **Diarization Flow** and returns the same speaker timeline shape either way."

> **Dev:** "We measured Sortformer's diarization error on one benchmark — should we tune its post-processing thresholds on that benchmark and ship the tuned numbers as coro's new default?"
> **Domain expert:** "No — NVIDIA's own two published presets differ substantially from each other because different acoustic domains want different thresholds; tuning on one benchmark and shipping it as a general default would launder a single-domain overfit. Expose the **Diarization Post-Processing Configuration** as an operator setting instead, vendor NVIDIA's presets verbatim, and leave choosing (or supplying a custom one) to whoever has data representative of their own deployment."

> **Dev:** "Our A/B says one preset wins on this corpus — is that enough to pick it?"
> **Domain expert:** "Not on its own. A preset is selected from the *decomposition* of the error — how much is miss versus false alarm — and that decomposition is a property of the reference you scored against, not only of the model. Two defensible references for the same corpus can agree on total DER while disagreeing about whether the model over-detects or under-detects. Record which reference and which **Target Scoring Collar** a set was chosen under, and treat a ranking that holds under only one of them as unproven."

## Flagged Ambiguities

- "server PID" was used to mean both the root process and the full resource footprint — resolved: benchmark metrics target the **Server Process Tree**.
- "memory" was used to mean RSS, VSZ, and actual footprint — resolved: benchmark memory headline is **Process-Tree PSS**, with **Process-Tree USS** as the private-growth signal.
- "IO" was used to mean both file-interface activity and storage-device pressure — resolved: benchmark output separates **Logical IO Rate** from **Physical IO Rate**.
- "benchmark" was used to imply both resource comparison and output-quality validation — resolved: split into **Performance Benchmark** and **Quality Benchmark**, optionally combined in one benchmark run.
- "ground truth" was used for existing output artifacts — resolved: quality scoring uses an explicit **Reference STM** per **Workload Item**.
- "WER" was used as a single headline number — resolved: a **Quality Benchmark** reports the **MeetEval Metric Set** (cpWER, ORC-WER, DI-cpWER, DER).
- "normalized WER" was used for an ad hoc punctuation-stripping step — resolved: the **Normalized Metric Lane** uses the vendored **Basic Text Normalizer**, and every WER figure names the **Metric Lane** it came from (ADR 0011).
- "normalization" was treated as a neutral cleanup — resolved: it discards punctuation and casing, so the **Raw Metric Lane** and **Normalized Metric Lane** are always reported together.
- "warmup" was used ambiguously between server lifecycle and benchmark client behavior — resolved: **Server Warmup** runs at startup and gates **Warmup Readiness**, while a **Benchmark Warmup Item** is opt-in client-side and shares the same **Warmup Audio Asset**.
- "memory CSV" was used for the sampled metrics file — resolved: the file is a **Resource CSV**.
- "rate" was used without specifying the denominator — resolved: per-sample rates are **Sample Rate Field** values using observed sample duration.
- "CPU only" and "CPU+GPU" were used as launch intentions — resolved: hardware mode is an **Observed Hardware Profile**.
- "GPU available" was used as a proxy for "GPU used" — resolved: **CPU+GPU Run** requires server-attributed GPU activity.
- "v1" and "v2" were used to mean both public API versions and internal pipeline behavior — resolved: the public API has one **Transcription Endpoint**, while behavior lives in the **Configured Transcription Pipeline**.
- "pipeline dependency" was used ambiguously — resolved: it means a FastAPI **Pipeline Dependency**, not direct route app-state lookup or per-request construction.
- "dependency" was used to imply object construction — resolved: settings can be cached, but loaded adapters and pipelines live in the **Singleton Runtime**.
- "current server" was used to imply all prototype routes — resolved: the **Supported Endpoint Set** is `/health`, `/v1/audio/transcriptions` and `/v1/listen`, and excludes `/`, `/asr`, `/v1/models`, `/v2/audio/transcriptions`, WebSocket, and behavior-specific transcription routes. The inherited *prototype* `/v1/listen` remains excluded; the route in the Supported Endpoint Set is the deliberately implemented **Vendor-Native Endpoint** of ADR 0015.
- "vendor support" was used to mean a response shape bolted onto the OpenAI endpoint — resolved: each provider gets a **Vendor-Native Endpoint** implementing its own contract. `response_format` is OpenAI's parameter and carries only values OpenAI defines.
- "refactor" was used to imply one pipeline implementation — resolved: full-memory and disk-backed behavior remain distinct **Transcription Pipeline** implementations selected by startup configuration.
- "v1 pipeline" and "v2 pipeline" were used for processing strategies — resolved: use **Full-Memory Pipeline** and **Streaming Pipeline**.
- "audio file" was used to imply both in-memory bytes and filesystem paths — resolved: pipelines receive **Audio Input** and choose the access mode they require.
- "temp file cleanup" was used to imply endpoint or pipeline ownership — resolved: **Audio Input Cleanup** owns temporary file lifecycle.
- "full-memory" was used to imply whole-file ASR — resolved: both pipeline implementations use **ASR Windowing**.
- "environment variable" was used without namespacing — resolved: **Server Startup Selection** uses `CORO_PIPELINE`, `CORO_BACKEND_ASR`, `CORO_MODEL_ASR`, `CORO_BACKEND_DIARIZATION`, and `CORO_MODEL_DIARIZATION`.
- "default pipeline" was used to imply fallback behavior — resolved: defaults apply only when unset; invalid values fail **Strict Startup Validation**.
- "backend provider default" was unspecified — resolved: ASR defaults to `onnx-canary-split` and diarization defaults to `none` (superseded 2026-09-09: ASR default moved off `onnx-asr` to fix uncontrollable per-frame language switching — see ADR 0019).
- "ASR model default" was unspecified — resolved: the default **ASR Model Selection** is the `canary-1b-v2` **Model Slug** (`collectiveai/canary-1b-v2-onnx-split-int8`, INT8 encoder + INT8 decoder) (superseded 2026-09-09, was `nemo-parakeet-tdt-0.6b-v3` — see ADR 0019; that model remains available via the `parakeet-tdt-0.6b-v3` slug).
- "quantization" was used as a speed setting — resolved: for the `parakeet-tdt-0.6b-v3` transducer slug, `int8` is a memory-fitting option with no measured throughput gain; for the default `canary-1b-v2` slug both encoder and decoder INT8 selectors are real (if small) throughput wins and are the default quantization — see ADR 0019 and ADR 0020's per-slug quantization defaults.
- "better model card DER" was treated as sufficient to move a default — resolved: a **Diarization Model Selection** default changes only when an A/B on this pipeline shows the gain; Sortformer v2.1 did not, so the default stays v2.
- "model name" was used to imply short aliases — resolved: **ASR Model Selection** and **Diarization Model Selection** use the identifier the **Backend Provider** resolves — Hugging Face-style full ids, or a provider's own catalogue handle (e.g. onnx-asr's `nemo-parakeet-tdt-0.6b-v3`) — never a package-invented alias, with one sanctioned exception: a registered **Model Slug** resolves backend *and* model *and* quantization together, and an unrecognised value still falls through to the no-alias rule unchanged.
- "diarization model default" was unspecified — resolved: enabled NeMo diarization defaults to `nvidia/diar_streaming_sortformer_4spk-v2`.
- "Sortformer" was used as if it named one interchangeable model — resolved: the family spans the batch `nvidia/diar_sortformer_4spk-v1` (CC-BY-NC-4.0) and the streaming `nvidia/diar_streaming_sortformer_4spk-v2` (CC-BY-4.0); only the permissively licensed streaming model is a default, recommendation, or example **Diarization Model Selection**.
- "health backend" was used to imply one backend status — resolved: `/health` reports **Server Startup Selection** and **Capability Readiness** separately.
- "route code" was used to include transcription orchestration — resolved: orchestration belongs in a **Pipeline Module**.
- "Pydantic models" was used to imply request parsing, response serialization, and response cleanup — resolved: use **Boundary Response Schema** models for successful and error JSON while preserving multipart form parsing and the existing **Transcription API Contract**.
- "response schema" was used to imply extensibility for backend-native fields — resolved: use a **Strict Transcription Response Schema**.
- "OpenAI compatible" was used to imply full response-format emulation — resolved: the package accepts **OpenAI-Compatible Request** parameters and returns a **Transcription Response**.
- "response_format" was used to imply multiple output contracts — resolved: supported JSON-like values are **JSON Response Format Alias** values.
- "model" in the request was used to imply runtime model switching — resolved: it is a **Compatibility Model Field** and does not override startup-selected models.
- "HTTP error" was used to imply FastAPI defaults — resolved: transcription endpoints return **OpenAI-Style Error** responses.
- "JSONResponse errors" was used to imply inline route branches — resolved: typed failures are converted by a **Transcription Exception Handler**.
- "OpenAI streaming" was used while considering custom progress events — resolved: public streaming uses **OpenAI-Exact SSE** with no package-specific progress events.
- "core" was used as a general shared-code bucket — resolved: the **Core Boundary** excludes FastAPI-specific helpers and HTTP concerns.
- "token" and "segment" were used to imply backend-native classes — resolved: package boundaries use **Project-Owned Transcript Model** types.
- "API utils" was used to imply audio conversion helpers — resolved: ffmpeg and PCM IO belong in the **Audio Module**.
- "ASR model integration" was used to include diarization by implication — resolved: **ASR Adapter** and **Diarization Adapter** are separate capabilities.
- "model" was used to mean both Pydantic data shapes and ML backends — resolved: **ML Model Integration** lives under `backends/`, while core uses schemas and types.
- "backend" was used to mean provider, capability, and model family — resolved: **Backend Provider** selects the integration, while **ASR Model Selection** and **Diarization Model Selection** select models within providers.
- "backend layout" was first resolved as provider-first, then reversed — resolved: use a **Capability-First Backend Layout** (`backends/asr/`, `backends/diarization/`), each with its own **Backend Adapter Factory**, per ADR 0007 (supersedes ADR 0001's provider-first decision).
- "backend interface" was used to imply pipelines might call providers directly — resolved: pipelines call **ASR Adapter** and **Diarization Adapter** protocols created by a **Backend Adapter Factory**.
- "ASR lock" was used to imply a pipeline-level concern — resolved: concurrency is an **Adapter Concurrency Policy**.
- "diarization backend" was used to imply a required server dependency — resolved: diarization is optional, and an **ASR-Only Server** is valid.
- "diarization chunks" was used to imply pipeline-owned diarization behavior — resolved: **Diarization Flow** belongs to the **Diarization Adapter**.
- "tune the diarizer" was used to imply coro should pick and ship numbers — resolved: coro exposes the **Diarization Post-Processing Configuration** capability and vendors NVIDIA's own presets verbatim; choosing or supplying a value is a per-deployment operator decision, per ADR 0010.
- "collar-matched preset" was used to imply the collar predicts which preset scores best — resolved: the **Target Scoring Collar** is provenance governing *selection*, not a performance prediction.
- "the model over-detects speech" was stated as a property of the model — resolved: miss and false-alarm shares are properties of the *reference* a timeline was scored against; two defensible references for one corpus can agree on total DER and disagree on the decomposition.
- "language detection" was assumed to mean the old default's per-frame, per-window switching — resolved: **Sticky Language Detection** fixes one language per request/connection from the first successful detection; per-frame switching is the behaviour it replaces, not a mode it offers.
- "no language given" was assumed to mean silent English — resolved: it means the **Fallback Language** (configurable, default `en`), consulted only when **Sticky Language Detection** is unavailable or never yields a language for the whole request.
- "int8 is a memory tool, never a speed tool" was treated as a universal ASR claim — resolved: it holds for the `parakeet-tdt-0.6b-v3` slug's transducer architecture; the default `canary-1b-v2` slug's encoder and decoder INT8 selectors are real (measured) throughput wins and ship as that slug's own defaults.
