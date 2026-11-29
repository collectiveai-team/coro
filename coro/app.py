"""FastAPI application factory for coro.

Module-level ``app`` is a lightweight instance created from default
``ServerSettings``. Heavy model initialisation happens in the lifespan,
not at import time.

Usage (ASGI):
    uvicorn coro.app:app
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

import coro
from coro.api.docs import register_docs
from coro.api.exceptions import TranscriptionError
from coro.api.openai.errors import transcription_exception_handler
from coro.api.rate_limit import ClientRateLimits
from coro.core.logger import get_logger, level_number
from coro.runtime import RuntimeState
from coro.settings import ServerSettings, get_settings

if TYPE_CHECKING:
    from coro.core.protocols import ASRAdapter, DiarizationAdapter

logger = get_logger(__name__)

API_TITLE = "ASR Diarization Server"

# Each contract names the other, so a consumer that only ever fetches one
# document still learns the other half exists. This is contract metadata, not UI
# copy: the pointer is just as useful to a codegen tool as to a reader.
_CONTRACT_CROSS_REFERENCE = (
    "This is the request/response half of coro's contract. The server-sent "
    "event stream returned when `stream=true` is published separately as "
    "AsyncAPI at `/asyncapi.json`; `/docs` renders both."
)


def api_metadata(summary: str, license_expression: str) -> tuple[str, dict[str, str] | None]:
    """Compose the OpenAPI ``info`` description and license from package metadata.

    A source tree with no install has no distribution metadata, so both inputs
    are empty. Each is dropped rather than published blank: an empty SPDX
    identifier is not a valid OpenAPI license object, and a description opening
    with a blank line is just noise. The CI contract gate runs in exactly that
    environment (``uv sync --only-group contracts`` installs no project), so this
    is a live path, not a defensive one.

    Args:
        summary: Distribution summary, or empty when metadata is unavailable.
        license_expression: SPDX expression, or empty when unavailable.

    Returns:
        The description, and the license object or ``None`` when unknown.

    """
    description = "\n\n".join(part for part in (summary, _CONTRACT_CROSS_REFERENCE) if part)
    license_info = (
        {"name": license_expression, "identifier": license_expression}
        if license_expression
        else None
    )
    return description, license_info


API_DESCRIPTION, API_LICENSE_INFO = api_metadata(coro.__summary__, coro.__license__)


def _build_diarization(
    settings: ServerSettings, runtime: RuntimeState
) -> DiarizationAdapter | None:
    """Build the optional diarization adapter and, when supported, its streaming factory.

    Both are recorded on ``runtime``; the adapter is also returned for the
    pipeline build.
    """
    from coro.backends.diarization import factory as diarization_factory

    if settings.backend_diarization == "none":
        return None
    diarization_model = settings.model_diarization
    if not diarization_model:
        # Strict Startup Validation already rejects this combination; failing
        # here too keeps the invariant enforced at the point of use, so an
        # enabled provider can never silently degrade to an ASR-Only Server.
        msg = (
            f"Diarization Backend Provider '{settings.backend_diarization}' is "
            "selected but the Diarization Model Selection is empty."
        )
        raise ValueError(msg)
    diarization_adapter = diarization_factory.build_diarization_adapter(
        settings.backend_diarization,
        diarization_model,
        device=settings.diarization_device,
        hf_token=settings.hf_token.get_secret_value() if settings.hf_token else None,
        postprocessing=settings.diarization_postprocessing,
        postprocessing_max_speakers=settings.diarization_postprocessing_max_speakers,
    )
    runtime.diarization_adapter = diarization_adapter

    if settings.pipeline == "streaming" and diarization_factory.supports_streaming(
        settings.backend_diarization
    ):
        runtime.streaming_diarizer_factory = diarization_factory.build_streaming_diarizer_factory(
            settings.backend_diarization,
            diarization_adapter,
            tier=settings.diarization_latency,
        )
        runtime.diarization_latency = settings.diarization_latency
    return diarization_adapter


async def _warm_up(
    settings: ServerSettings,
    runtime: RuntimeState,
    asr_adapter: ASRAdapter,
    diarization_adapter: DiarizationAdapter | None,
) -> None:
    """Run Server Warmup when enabled, then mark the runtime warmed up."""
    if settings.warmup != "enabled":
        logger.warning("Server Warmup is disabled — first request may pay cold-model costs.")
        runtime.warmup_ready = True
        return

    from coro.audio import AudioInput
    from coro.bench.data import WARMUP_AUDIO_PATH
    from coro.cache.adapter import bypass_window_cache
    from coro.pipelines.factory import build_pipeline

    # Warmup runs beneath the ASR window cache: its whole purpose is to prove
    # the model loads and runs, and a cached warmup would let readiness report
    # success on every start after the first without anything having been
    # loaded. VAD Segmentation stays, so warmup also loads its Speech Segmenter.
    warmup_pipeline = build_pipeline(
        settings,
        asr=bypass_window_cache(asr_adapter),
        diarization=diarization_adapter,
        streaming_diarizer_factory=runtime.streaming_diarizer_factory,
    )
    warmup_audio = AudioInput(WARMUP_AUDIO_PATH.read_bytes())
    # asr_fallback_language is consulted by onnx-canary-split only (see
    # its ServerSettings description); other backends keep warming up
    # with no language hint (their own auto-LID/default), unchanged.
    warmup_language = (
        settings.asr_fallback_language if settings.backend_asr == "onnx-canary-split" else None
    )
    logger.info("Server Warmup using ASR language=%s", warmup_language)
    await warmup_pipeline.transcribe(warmup_audio, language=warmup_language)
    runtime.warmup_ready = True


def create_app(settings: ServerSettings | None = None) -> FastAPI:
    """Create and configure a FastAPI application.

    Args:
        settings: Server settings. Defaults to ``get_settings()``.

    Returns:
        Configured FastAPI instance with no real model loaded.

    """
    if settings is None:
        settings = get_settings()

    runtime = RuntimeState(
        pipeline_selector=settings.pipeline,
        asr_provider=settings.backend_asr,
        asr_model=settings.model_asr,
        diarization_provider=settings.backend_diarization,
        diarization_model=settings.model_diarization,
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncGenerator[None]:
        from coro.backends.asr.factory import build_asr_adapter_stack
        from coro.backends.asr.vad_request_stack import VadRequestStack
        from coro.pipelines.factory import build_pipeline

        application.state.settings = settings
        application.state.runtime = runtime
        get_logger("coro").setLevel(level_number(settings.log_level))
        logger.warning(
            "coro startup package_file=%s app_file=%s settings=%s",
            getattr(coro, "__file__", None),
            __file__,
            settings.model_dump(mode="json"),
        )

        # Build ASR adapter (always required) via the ASR Backend Adapter Factory,
        # wrapped by the ASR window cache when that is enabled.
        asr_adapter = build_asr_adapter_stack(settings)
        runtime.asr_adapter = asr_adapter
        runtime.vad_request_stack = VadRequestStack.from_stack(settings, asr_adapter)
        diarization_adapter = _build_diarization(settings, runtime)

        runtime.pipeline = build_pipeline(
            settings,
            asr=asr_adapter,
            diarization=diarization_adapter,
            streaming_diarizer_factory=runtime.streaming_diarizer_factory,
        )
        await _warm_up(settings, runtime, asr_adapter, diarization_adapter)

        yield

        # Cleanup: adapters do not currently expose explicit teardown hooks.

    # docs_url/redoc_url are off because Scalar owns /docs: it is the only
    # renderer that can show the OpenAPI and AsyncAPI contracts together.
    application = FastAPI(
        title=API_TITLE,
        version=coro.__version__,
        description=API_DESCRIPTION,
        license_info=API_LICENSE_INFO,
        # A relative server keeps the published contract correct behind any
        # host, port or reverse proxy, and is what redocly's no-empty-servers
        # rule asks for.
        servers=[{"url": "/", "description": "This server."}],
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
    )
    application.add_exception_handler(TranscriptionError, transcription_exception_handler)
    register_docs(application, title=f"{API_TITLE} API")

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register routers
    from coro.api.deepgram.listen import router as listen_router
    from coro.api.deepgram.listen_ws import router as listen_ws_router
    from coro.api.health import router as health_router
    from coro.api.metrics import build_metrics_registry
    from coro.api.metrics import router as metrics_router
    from coro.api.openai.transcriptions import router as v1_router

    application.state.settings = settings
    application.state.runtime = runtime
    application.state.rate_limits = ClientRateLimits.from_settings(settings)
    application.state.metrics_registry = build_metrics_registry(lambda: application.state.runtime)
    application.include_router(health_router)
    application.include_router(metrics_router)
    application.include_router(v1_router)
    application.include_router(listen_router)
    application.include_router(listen_ws_router)

    return application


# Lightweight module-level app: default settings, no model loaded.
# Standard ASGI launch: uvicorn coro.app:app
app = create_app()
