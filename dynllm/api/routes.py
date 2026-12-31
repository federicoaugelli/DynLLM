"""
FastAPI router with OpenAI-compatible endpoints.

Inference endpoints:
  GET  /v1/models
  POST /v1/chat/completions
  POST /v1/responses
  POST /v1/completions
  POST /v1/audio/transcriptions
  POST /v1/audio/translations
  POST /v1/audio/speech
  POST /v1/images/generations
  POST /v1/embeddings
  POST /v1/rerank
  POST /v1/systemone
  GET  /v2/models/{name}            – KServe metadata
  GET  /v2/models/{name}/ready      – KServe readiness
  POST /v2/models/{name}/infer      – KServe inference
  POST /beta/litellm_basic_guardrail_api

Management endpoints (non-standard):
  GET  /admin/models
  GET  /admin/vram                – VRAM ledger and active loan
  POST /admin/models/unload
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time

import anyio
import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, Response

from dynllm.api.chat_response import chat_json
from dynllm.api.proxy import BackendStream, forward_request, forward_streaming_request
from dynllm.api.schemas import (
    ChatCompletionRequest,
    CompletionRequest,
    EmbeddingRequest,
    GuardrailRequest,
    GuardrailResponse,
    ImageGenerationRequest,
    ModelObject,
    ModelStateResponse,
    ModelsResponse,
    RerankRequest,
    ResponsesRequest,
    SpeechRequest,
    SystemOneRequest,
    UnloadRequest,
)
from dynllm.backends.privacy_filter import PrivacyFilterBackend
from dynllm.core.config import BackendType, ModelConfig, ModelType, Settings
from dynllm.core.leases import LeaseBusyError
from dynllm.core.vram_manager import VRAMManager
from dynllm.db.manager import StateManager

logger = logging.getLogger(__name__)

router = APIRouter()
legacy_chat_router = APIRouter()
admin_router = APIRouter()

_MULTIPART_MODEL_RE = re.compile(
    rb'name="model"\r\n\r\n(?P<model>[^\r\n]+)', re.IGNORECASE
)


# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------


def get_settings(request: Request) -> Settings:
    if hasattr(request.state, "gateway"):
        return request.state.gateway.settings
    return request.app.state.settings


def get_vram(request: Request) -> VRAMManager:
    return request.app.state.vram_manager


def get_state(request: Request) -> StateManager:
    return request.app.state.state_manager


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _require_model(
    settings: Settings,
    model_name: str,
    *,
    expected_types: set[ModelType],
    operation: str | None = None,
) -> ModelConfig:
    model_cfg = next((m for m in settings.models if m.public_name == model_name), None)
    if model_cfg is None or (
        settings.clients
        and not settings.legacy_local_api
        and model_cfg.model_type == ModelType.llm
        and operation not in model_cfg.service_operations
    ):
        if model_cfg and model_cfg.service_operations:
            raise HTTPException(403, "Operation is not allowed.")
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_name}' is not configured in DynLLM.",
        )
    if model_cfg.model_type not in expected_types:
        allowed = ", ".join(sorted(mt.value for mt in expected_types))
        raise HTTPException(
            status_code=400,
            detail=(
                f"Model '{model_name}' is configured as "
                f"'{model_cfg.model_type.value}' and cannot serve this endpoint. "
                f"Expected: {allowed}."
            ),
        )
    return model_cfg


async def _acquire_model(model_cfg: ModelConfig, vram: VRAMManager) -> int:
    try:
        return await vram.acquire(model_cfg)
    except LeaseBusyError as exc:
        # The GPU is busy on the other side of a VRAM loan (the big model is
        # generating, or a guest still holds the memory): retry later.
        raise HTTPException(
            status_code=503,
            detail=str(exc),
            headers={"Retry-After": str(max(1, int(exc.retry_after)))},
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


async def _finish_request(name: str, state: StateManager, vram: VRAMManager) -> None:
    # A lender can be waiting under the lifecycle lock. Finishing an
    # inference must never need that lock, even on client disconnect.
    with anyio.CancelScope(shield=True):
        try:
            await state.touch(name)
        finally:
            await vram.decrement_active(name)


async def _proxy_model_request(
    request: Request,
    *,
    model_cfg: ModelConfig,
    state: StateManager,
    vram: VRAMManager,
    path: str,
    stream: bool = False,
    body: bytes | None = None,
) -> Response:
    # Gateway chat and multipart callers supply their own rewritten bytes.
    # Legacy JSON endpoints still need the physical ID on the wire.
    if model_cfg.alias and body is None and not path.startswith("v2/"):
        raw_body = json.dumps(
            {**await request.json(), "model": model_cfg.name}
        ).encode()
    else:
        raw_body = body if body is not None else await request.body()
    stats = getattr(getattr(request, "state", None), "chat_metrics", None)
    started = time.monotonic()
    try:
        port = await _acquire_model(model_cfg, vram)
    finally:
        if stats is not None:
            stats.wait_ms = round((time.monotonic() - started) * 1000, 3)
    streaming = False
    try:
        if stream:
            response = await forward_streaming_request(request, port, path, raw_body)
            if isinstance(response, BackendStream):
                response.on_close = lambda: _finish_request(model_cfg.name, state, vram)
                streaming = True
        else:
            response = await forward_request(request, port, path, raw_body)
        if (
            model_cfg.service_operations
            and path.endswith(("/responses", "/completions", "/embeddings", "/rerank"))
            and not path.endswith("/chat/completions")
        ):
            return public_chat_response(response, model_cfg.public_name)
        return response
    except httpx.TimeoutException as exc:
        raise HTTPException(504, "Backend request timed out.") from exc
    except httpx.TransportError as exc:
        raise HTTPException(502, "Backend connection failed.") from exc
    finally:
        if not streaming:
            await _finish_request(model_cfg.name, state, vram)


def _api_version(model_cfg: ModelConfig) -> str:
    """OVMS serves its OpenAI-compatible endpoints under /v3/."""
    return "v3" if model_cfg.backend == BackendType.openvino else "v1"


def _reject_unsupported_endpoint(model_cfg: ModelConfig, endpoint: str) -> None:
    """Fail fast on endpoints a backend does not expose (instead of a proxied 404)."""
    if model_cfg.backend == BackendType.neutronstar:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Model '{model_cfg.name}' uses the neutronstar backend; its "
                f"ns-server only exposes /v1/chat/completions, not {endpoint}."
            ),
        )


# ---------------------------------------------------------------------------
# Model listing and text completions
# ---------------------------------------------------------------------------


@legacy_chat_router.get("/v1/models", response_model=ModelsResponse)
async def list_models(settings: Settings = Depends(get_settings)) -> ModelsResponse:
    return ModelsResponse(
        data=[
            ModelObject(id=m.public_name, created=int(time.time()), owned_by="dynllm")
            for m in settings.models
        ]
    )


def public_chat_response(response: Response, alias: str) -> Response:
    if isinstance(response, BackendStream):
        response.alias = alias
        return response
    return chat_json(
        response.body, response.status_code, alias, response.headers.get("retry-after")
    )


@legacy_chat_router.get("/v1/models/{model_id:path}")
async def retrieve_model(
    model_id: str, settings: Settings = Depends(get_settings)
) -> ModelObject:
    for model in (await list_models(settings)).data:
        if model.id == model_id:
            return model
    raise HTTPException(404, "Model is not available.")


@legacy_chat_router.post("/v1/chat/completions")
async def chat_completions(
    request: Request,
    body: ChatCompletionRequest,
    settings: Settings = Depends(get_settings),
    vram: VRAMManager = Depends(get_vram),
    state: StateManager = Depends(get_state),
) -> Response:
    model_cfg = _require_model(settings, body.model, expected_types={ModelType.llm})
    stats = request.state.chat_metrics
    stats.alias = model_cfg.public_name
    stats.backend = model_cfg.backend.value
    stats.location = "local"
    response = await _proxy_model_request(
        request,
        model_cfg=model_cfg,
        state=state,
        vram=vram,
        path=f"{_api_version(model_cfg)}/chat/completions",
        stream=body.stream,
    )
    return (
        public_chat_response(response, model_cfg.alias) if model_cfg.alias else response
    )


@router.post("/v1/responses")
async def responses(
    request: Request,
    body: ResponsesRequest,
    settings: Settings = Depends(get_settings),
    vram: VRAMManager = Depends(get_vram),
    state: StateManager = Depends(get_state),
) -> Response:
    model_cfg = _require_model(
        settings, body.model, expected_types={ModelType.llm}, operation="responses"
    )
    if model_cfg.backend != BackendType.openvino:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Model '{model_cfg.name}' uses the {model_cfg.backend.value} "
                "backend; the Responses API is only proxied for OpenVINO models."
            ),
        )
    return await _proxy_model_request(
        request,
        model_cfg=model_cfg,
        state=state,
        vram=vram,
        path=f"{_api_version(model_cfg)}/responses",
        stream=body.stream,
    )


@router.post("/v1/completions")
async def completions(
    request: Request,
    body: CompletionRequest,
    settings: Settings = Depends(get_settings),
    vram: VRAMManager = Depends(get_vram),
    state: StateManager = Depends(get_state),
) -> Response:
    model_cfg = _require_model(
        settings, body.model, expected_types={ModelType.llm}, operation="completions"
    )
    _reject_unsupported_endpoint(model_cfg, "/v1/completions")
    return await _proxy_model_request(
        request,
        model_cfg=model_cfg,
        state=state,
        vram=vram,
        path=f"{_api_version(model_cfg)}/completions",
        stream=body.stream,
    )


# ---------------------------------------------------------------------------
# Audio transcription / translation
# ---------------------------------------------------------------------------


def _multipart_model_name(raw_body: bytes) -> str:
    match = _MULTIPART_MODEL_RE.search(raw_body)
    if match is None:
        raise HTTPException(
            status_code=400, detail="Missing required multipart field 'model'."
        )
    try:
        model_name = match.group("model").decode("utf-8").strip()
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=400, detail="Invalid multipart model field."
        ) from exc
    if not model_name:
        raise HTTPException(
            status_code=400, detail="Missing required multipart field 'model'."
        )
    return model_name


async def _audio_form_request(
    request: Request,
    *,
    settings: Settings,
    vram: VRAMManager,
    state: StateManager,
    path: str,
) -> Response:
    raw_body = await request.body()
    model_name = _multipart_model_name(raw_body)
    model_cfg = _require_model(
        settings, model_name, expected_types={ModelType.transcription}
    )
    if model_cfg.alias:
        match = _MULTIPART_MODEL_RE.search(raw_body)
        start, end = match.span("model")
        raw_body = raw_body[:start] + model_cfg.name.encode() + raw_body[end:]
    if model_cfg.backend != BackendType.openvino:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Model '{model_name}' does not use a backend that supports "
                "audio transcription endpoints."
            ),
        )

    # On a cold start the backend may still be finalising its model, so retry
    # transient-looking failures instead of surfacing a 400/404/503.
    already_loaded = await vram.get_port(model_cfg.name) is not None
    max_attempts = 1 if already_loaded else 10

    response: Response | None = None
    for attempt in range(max_attempts):
        response = await _proxy_model_request(
            request,
            body=raw_body,
            model_cfg=model_cfg,
            state=state,
            vram=vram,
            path=path,
        )
        if response.status_code not in (400, 404, 502, 503):
            return response
        if attempt < max_attempts - 1:
            delay = min(2.0**attempt, 15.0)
            logger.debug(
                "Audio request for '%s' returned %d on cold-start attempt %d; "
                "retrying in %.1fs...",
                model_cfg.name,
                response.status_code,
                attempt + 1,
                delay,
            )
            await asyncio.sleep(delay)

    assert response is not None
    return response


@router.post("/v1/audio/transcriptions")
async def audio_transcriptions(
    request: Request,
    settings: Settings = Depends(get_settings),
    vram: VRAMManager = Depends(get_vram),
    state: StateManager = Depends(get_state),
) -> Response:
    return await _audio_form_request(
        request,
        settings=settings,
        vram=vram,
        state=state,
        path="v3/audio/transcriptions",
    )


@router.post("/v1/audio/translations")
async def audio_translations(
    request: Request,
    settings: Settings = Depends(get_settings),
    vram: VRAMManager = Depends(get_vram),
    state: StateManager = Depends(get_state),
) -> Response:
    return await _audio_form_request(
        request,
        settings=settings,
        vram=vram,
        state=state,
        path="v3/audio/translations",
    )


# ---------------------------------------------------------------------------
# Audio speech
# ---------------------------------------------------------------------------


@router.post("/v1/audio/speech")
async def audio_speech(
    request: Request,
    body: SpeechRequest,
    settings: Settings = Depends(get_settings),
    vram: VRAMManager = Depends(get_vram),
    state: StateManager = Depends(get_state),
) -> Response:
    model_cfg = _require_model(settings, body.model, expected_types={ModelType.speech})
    if model_cfg.backend != BackendType.openvino:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Model '{body.model}' does not use a backend that supports audio "
                "speech endpoints."
            ),
        )

    return await _proxy_model_request(
        request,
        model_cfg=model_cfg,
        state=state,
        vram=vram,
        path="v3/audio/speech",
    )


# ---------------------------------------------------------------------------
# Image generation, embeddings, rerank
# ---------------------------------------------------------------------------


@router.post("/v1/images/generations")
async def image_generations(
    request: Request,
    body: ImageGenerationRequest,
    settings: Settings = Depends(get_settings),
    vram: VRAMManager = Depends(get_vram),
    state: StateManager = Depends(get_state),
) -> Response:
    model_cfg = _require_model(
        settings, body.model, expected_types={ModelType.image_generation}
    )
    if model_cfg.backend != BackendType.openvino:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Model '{body.model}' does not use the OpenVINO backend. "
                "Image generation is only supported via OVMS."
            ),
        )
    return await _proxy_model_request(
        request,
        model_cfg=model_cfg,
        state=state,
        vram=vram,
        path="v3/images/generations",
    )


@router.post("/v1/embeddings")
async def embeddings(
    request: Request,
    body: EmbeddingRequest,
    settings: Settings = Depends(get_settings),
    vram: VRAMManager = Depends(get_vram),
    state: StateManager = Depends(get_state),
) -> Response:
    model_cfg = _require_model(
        settings,
        body.model,
        expected_types={ModelType.embedding, ModelType.llm},
        operation="embeddings",
    )
    _reject_unsupported_endpoint(model_cfg, "/v1/embeddings")
    return await _proxy_model_request(
        request,
        model_cfg=model_cfg,
        state=state,
        vram=vram,
        path=f"{_api_version(model_cfg)}/embeddings",
    )


@router.post("/v1/rerank")
async def rerank(
    request: Request,
    body: RerankRequest,
    settings: Settings = Depends(get_settings),
    vram: VRAMManager = Depends(get_vram),
    state: StateManager = Depends(get_state),
) -> Response:
    model_cfg = _require_model(
        settings,
        body.model,
        expected_types={ModelType.rerank, ModelType.llm},
        operation="rerank",
    )
    _reject_unsupported_endpoint(model_cfg, "/v1/rerank")
    return await _proxy_model_request(
        request,
        model_cfg=model_cfg,
        state=state,
        vram=vram,
        path="v1/rerank",
    )


# ---------------------------------------------------------------------------
# System One decision models (/v1/systemone)
# ---------------------------------------------------------------------------


@router.post("/v1/systemone")
async def systemone(
    request: Request,
    body: SystemOneRequest,
    settings: Settings = Depends(get_settings),
    vram: VRAMManager = Depends(get_vram),
    state: StateManager = Depends(get_state),
) -> Response:
    model_cfg = _require_model(
        settings, body.model, expected_types={ModelType.decision}
    )
    return await _proxy_model_request(
        request,
        model_cfg=model_cfg,
        state=state,
        vram=vram,
        path=f"{_api_version(model_cfg)}/systemone",
    )


# ---------------------------------------------------------------------------
# KServe v2 passthrough (OpenVINO only)
# ---------------------------------------------------------------------------

_KSERVE_MODEL_TYPES = {
    ModelType.llm,
    ModelType.embedding,
    ModelType.rerank,
    ModelType.classification,
    ModelType.detection,
    ModelType.segmentation,
    ModelType.ocr,
}


async def _kserve_proxy(
    request: Request,
    name: str,
    kserve_path: str,
    settings: Settings,
    vram: VRAMManager,
    state: StateManager,
) -> Response:
    model_cfg = _require_model(
        settings, name, expected_types=_KSERVE_MODEL_TYPES, operation="kserve"
    )
    if model_cfg.backend != BackendType.openvino:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Model '{name}' is backed by '{model_cfg.backend.value}', which "
                "does not expose a KServe API. Only OpenVINO models support "
                "KServe endpoints."
            ),
        )
    if model_cfg.alias:
        kserve_path = kserve_path.replace(
            f"v2/models/{name}", f"v2/models/{model_cfg.name}", 1
        )
    return await _proxy_model_request(
        request, model_cfg=model_cfg, state=state, vram=vram, path=kserve_path
    )


@router.get("/v2/models/{name}")
async def kserve_model_metadata(
    request: Request,
    name: str,
    settings: Settings = Depends(get_settings),
    vram: VRAMManager = Depends(get_vram),
    state: StateManager = Depends(get_state),
) -> Response:
    return await _kserve_proxy(
        request, name, f"v2/models/{name}", settings, vram, state
    )


@router.get("/v2/models/{name}/ready")
async def kserve_model_ready(
    request: Request,
    name: str,
    settings: Settings = Depends(get_settings),
    vram: VRAMManager = Depends(get_vram),
    state: StateManager = Depends(get_state),
) -> Response:
    return await _kserve_proxy(
        request, name, f"v2/models/{name}/ready", settings, vram, state
    )


@router.post("/v2/models/{name}/infer")
async def kserve_model_infer(
    request: Request,
    name: str,
    settings: Settings = Depends(get_settings),
    vram: VRAMManager = Depends(get_vram),
    state: StateManager = Depends(get_state),
) -> Response:
    return await _kserve_proxy(
        request, name, f"v2/models/{name}/infer", settings, vram, state
    )


# ---------------------------------------------------------------------------
# litellm Generic Guardrail API
# ---------------------------------------------------------------------------


@router.post("/beta/litellm_basic_guardrail_api")
async def litellm_guardrail(
    body: GuardrailRequest,
    settings: Settings = Depends(get_settings),
    vram: VRAMManager = Depends(get_vram),
    state: StateManager = Depends(get_state),
) -> GuardrailResponse:
    """PII masking for litellm's ``generic_guardrail_api`` guardrail."""
    if body.input_type != "request" or not body.texts:
        return GuardrailResponse(action="NONE")

    params = body.additional_provider_specific_params or {}
    model_name = params.get("model")
    if model_name:
        model_cfg = next(
            (m for m in settings.privacy_filters if m.public_name == model_name), None
        )
    else:
        model_cfg = settings.privacy_backend

    if model_cfg is None or model_cfg.backend != BackendType.privacy_filter:
        raise HTTPException(503, "Privacy filter unavailable.")

    try:
        async with asyncio.timeout(settings.privacy_timeout_seconds):
            await _acquire_model(model_cfg, vram)
            try:
                backend = vram.get_instance(model_cfg.name)
                if not isinstance(backend, PrivacyFilterBackend):
                    raise HTTPException(503, "Privacy filter backend unavailable.")

                masked_texts: list[str] = []
                any_changed = False
                for text in body.texts:
                    result = await backend.filter_text(
                        text,
                        mask_strategy=params.get("mask_strategy", "replace"),
                        categories=params.get("categories"),
                        require_complete=True,
                    )
                    masked_texts.append(result["masked_text"])
                    any_changed = any_changed or result["masked_text"] != text
            finally:
                await _finish_request(model_cfg.name, state, vram)

    except HTTPException:
        raise
    except Exception:
        raise HTTPException(503, "Privacy filter unavailable.") from None

    if not any_changed:
        return GuardrailResponse(action="NONE")
    return GuardrailResponse(action="GUARDRAIL_INTERVENED", texts=masked_texts)


# ---------------------------------------------------------------------------
# Admin
# ---------------------------------------------------------------------------


@admin_router.get("/admin/metrics")
async def local_metrics(request: Request) -> JSONResponse:
    """Only anonymous local traffic. Authenticated traces stay private."""
    store = request.app.state.metrics
    return JSONResponse(
        {"retention_seconds": store.ttl, "models": store.summary(None)},
        headers={"Cache-Control": "no-store"},
    )


@admin_router.get("/admin/models", response_model=list[ModelStateResponse])
async def admin_list_models(
    state: StateManager = Depends(get_state),
    settings: Settings = Depends(get_settings),
) -> list[ModelStateResponse]:
    rows = await state.get_all()
    return [
        ModelStateResponse(
            name=r.name,
            status=r.status.value,
            backend=r.backend,
            vram_mb=r.vram_mb,
            port=r.port,
            pid=r.pid,
            loaded_at=r.loaded_at.isoformat() if r.loaded_at else None,
            last_used_at=r.last_used_at.isoformat() if r.last_used_at else None,
            lane=(
                settings.model_by_name(r.name).lane.value
                if settings.model_by_name(r.name)
                else None
            ),
        )
        for r in rows
    ]


@admin_router.get("/admin/vram")
async def admin_vram(vram: VRAMManager = Depends(get_vram)) -> JSONResponse:
    """VRAM ledger: budget, effective usage (lent VRAM counts as free) and the active loan."""
    return JSONResponse(await vram.vram_summary())


@admin_router.post("/admin/models/unload")
async def admin_unload_model(
    body: UnloadRequest, vram: VRAMManager = Depends(get_vram)
) -> JSONResponse:
    try:
        await vram.unload(body.model)
    except LeaseBusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse({"status": "ok", "model": body.model})
