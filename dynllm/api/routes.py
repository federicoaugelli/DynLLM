"""Local model discovery, inference services and administration."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response

from dynllm.api.chat_response import chat_json
from dynllm.api.lifecycle import acquire_model, finish_request
from dynllm.api.privacy import privacy_filter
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
from dynllm.core.config import (
    NEUTRONSTAR_BACKENDS,
    BackendType,
    ModelConfig,
    ModelType,
    Settings,
)
from dynllm.core.leases import LeaseBusyError

logger = logging.getLogger(__name__)

router = APIRouter()
legacy_chat_router = APIRouter()
admin_router = APIRouter()

_MULTIPART_MODEL_RE = re.compile(
    rb'name="model"\r\n\r\n(?P<model>[^\r\n]+)', re.IGNORECASE
)


def _settings(request: Request) -> Settings:
    """Stay on the gateway generation that authorized this request."""
    gateway = getattr(request.state, "gateway", None)
    return gateway.settings if gateway else request.app.state.settings


def _require_model(
    request: Request,
    model_name: str,
    *expected_types: ModelType,
    operation: str | None = None,
) -> ModelConfig:
    settings = _settings(request)
    model_cfg = settings.model_by_public_name(model_name)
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


async def _proxy_model_request(
    request: Request,
    model_cfg: ModelConfig,
    path: str,
    *,
    stream: bool = False,
    body: bytes | None = None,
    response_alias: str | None = None,
) -> Response:
    """Keep the worker active until the response or its stream has finished."""
    state = request.app.state.state_manager
    vram = request.app.state.vram_manager
    # Multipart, gateway chat and KServe supply their own bytes.
    if body is None:
        if model_cfg.alias:
            body = json.dumps(
                {**await request.json(), "model": model_cfg.name}
            ).encode()
        else:
            body = await request.body()
    stats = getattr(request.state, "chat_metrics", None)
    started = time.monotonic()
    try:
        port = await acquire_model(model_cfg, vram)
    finally:
        if stats is not None:
            stats.wait_ms = round((time.monotonic() - started) * 1000, 3)
    streaming = False
    try:
        forward = forward_streaming_request if stream else forward_request
        response = await forward(request, port, path, body)
        if isinstance(response, BackendStream):
            response.on_close = lambda: finish_request(model_cfg.name, state, vram)
            response.alias = response_alias
            streaming = True
        elif response_alias:
            return chat_json(
                response.body,
                response.status_code,
                response_alias,
                response.headers.get("retry-after"),
            )
        return response
    except httpx.TimeoutException as exc:
        raise HTTPException(504, "Backend request timed out.") from exc
    except httpx.TransportError as exc:
        raise HTTPException(502, "Backend connection failed.") from exc
    finally:
        if not streaming:
            await finish_request(model_cfg.name, state, vram)


def _api_version(model_cfg: ModelConfig) -> str:
    """OVMS serves its OpenAI-compatible endpoints under /v3/."""
    return "v3" if model_cfg.backend == BackendType.openvino else "v1"


def local_model_info(model: ModelConfig) -> ModelObject:
    return ModelObject(id=model.public_name, created=int(time.time()))


@legacy_chat_router.get("/v1/models")
async def list_models(request: Request) -> ModelsResponse:
    return ModelsResponse(data=[local_model_info(m) for m in _settings(request).models])


@legacy_chat_router.get("/v1/models/{model_id:path}")
async def retrieve_model(model_id: str, request: Request) -> ModelObject:
    model = _settings(request).model_by_public_name(model_id)
    if model is None:
        raise HTTPException(404, "Model is not available.")
    return local_model_info(model)


async def proxy_chat(
    request: Request,
    model: ModelConfig,
    *,
    stream: bool,
    alias: str | None,
    body: bytes | None = None,
) -> Response:
    return await _proxy_model_request(
        request,
        model,
        f"{_api_version(model)}/chat/completions",
        stream=stream,
        response_alias=alias,
        body=body,
    )


@legacy_chat_router.post("/v1/chat/completions")
async def chat_completions(request: Request, body: ChatCompletionRequest) -> Response:
    model = _require_model(request, body.model, ModelType.llm)
    stats = request.state.chat_metrics
    stats.alias = model.public_name
    stats.backend = model.backend.value
    stats.location = "local"
    return await proxy_chat(request, model, stream=body.stream, alias=model.alias)


async def _llm_service(
    request: Request,
    name: str,
    operation: str,
    *other_types: ModelType,
    stream: bool = False,
) -> Response:
    """A dedicated embedding/rerank model or an LLM granted this operation."""
    model = _require_model(
        request, name, ModelType.llm, *other_types, operation=operation
    )
    if operation == "responses" and model.backend != BackendType.openvino:
        raise HTTPException(
            400,
            f"Model '{model.name}' uses the {model.backend.value} "
            "backend; the Responses API is only proxied for OpenVINO models.",
        )
    if model.backend in NEUTRONSTAR_BACKENDS:
        omni = model.backend == BackendType.ns_omni
        server = "ns-omni server" if omni else "ns-server"
        endpoints = "/v1/chat/completions" + (" and /v1/realtime" if omni else "")
        raise HTTPException(
            400,
            f"Model '{model.name}' uses the {model.backend.value} backend; its "
            f"{server} only exposes {endpoints}, not /v1/{operation}.",
        )
    version = "v1" if operation == "rerank" else _api_version(model)
    return await _proxy_model_request(
        request,
        model,
        f"{version}/{operation}",
        stream=stream,
        response_alias=model.public_name if model.service_operations else None,
    )


@router.post("/v1/responses")
async def responses(request: Request, body: ResponsesRequest) -> Response:
    return await _llm_service(request, body.model, "responses", stream=body.stream)


@router.post("/v1/completions")
async def completions(request: Request, body: CompletionRequest) -> Response:
    return await _llm_service(request, body.model, "completions", stream=body.stream)


@router.post("/v1/embeddings")
async def embeddings(request: Request, body: EmbeddingRequest) -> Response:
    return await _llm_service(request, body.model, "embeddings", ModelType.embedding)


@router.post("/v1/rerank")
async def rerank(request: Request, body: RerankRequest) -> Response:
    return await _llm_service(request, body.model, "rerank", ModelType.rerank)


@router.post("/v1/systemone")
async def systemone(request: Request, body: SystemOneRequest) -> Response:
    model = _require_model(request, body.model, ModelType.decision)
    return await _proxy_model_request(
        request, model, f"{_api_version(model)}/systemone"
    )


# Only OpenVINO implements the transcription, speech and image model types.
@router.post("/v1/audio/speech")
async def audio_speech(request: Request, body: SpeechRequest) -> Response:
    model = _require_model(request, body.model, ModelType.speech)
    return await _proxy_model_request(request, model, "v3/audio/speech")


@router.post("/v1/images/generations")
async def image_generations(request: Request, body: ImageGenerationRequest) -> Response:
    model = _require_model(request, body.model, ModelType.image_generation)
    return await _proxy_model_request(request, model, "v3/images/generations")


async def _audio_form_request(request: Request, path: str) -> Response:
    raw_body = await request.body()
    match = _MULTIPART_MODEL_RE.search(raw_body)
    try:
        name = match.group("model").decode("utf-8").strip() if match else ""
    except UnicodeDecodeError as exc:
        raise HTTPException(400, "Invalid multipart model field.") from exc
    if not name:
        raise HTTPException(400, "Missing required multipart field 'model'.")
    model = _require_model(request, name, ModelType.transcription)
    if model.alias:
        start, end = match.span("model")
        raw_body = raw_body[:start] + model.name.encode() + raw_body[end:]

    # A cold OVMS worker may accept connections before its ASR model is ready.
    port = await request.app.state.vram_manager.get_port(model.name)
    attempts = 10 if port is None else 1
    for attempt in range(1, attempts + 1):
        response = await _proxy_model_request(request, model, path, body=raw_body)
        if response.status_code not in (400, 404, 502, 503) or attempt == attempts:
            return response
        delay = min(2.0 ** (attempt - 1), 15.0)
        logger.debug(
            "Audio request for '%s' returned %d on cold-start attempt %d; retrying in %.1fs...",
            model.name,
            response.status_code,
            attempt,
            delay,
        )
        await asyncio.sleep(delay)


@router.post("/v1/audio/transcriptions")
async def audio_transcriptions(request: Request) -> Response:
    return await _audio_form_request(request, "v3/audio/transcriptions")


@router.post("/v1/audio/translations")
async def audio_translations(request: Request) -> Response:
    return await _audio_form_request(request, "v3/audio/translations")


_KSERVE_MODEL_TYPES = (
    ModelType.llm,
    ModelType.embedding,
    ModelType.rerank,
    ModelType.classification,
    ModelType.detection,
    ModelType.segmentation,
    ModelType.ocr,
)


async def _kserve_proxy(request: Request, name: str, suffix: str = "") -> Response:
    model_cfg = _require_model(request, name, *_KSERVE_MODEL_TYPES, operation="kserve")
    if model_cfg.backend != BackendType.openvino:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Model '{name}' is backed by '{model_cfg.backend.value}', which "
                "does not expose a KServe API. Only OpenVINO models support "
                "KServe endpoints."
            ),
        )
    return await _proxy_model_request(
        request,
        model_cfg,
        f"v2/models/{model_cfg.name}{suffix}",
        body=await request.body(),
    )


@router.get("/v2/models/{name}")
async def kserve_model_metadata(request: Request, name: str) -> Response:
    return await _kserve_proxy(request, name)


@router.get("/v2/models/{name}/ready")
async def kserve_model_ready(request: Request, name: str) -> Response:
    return await _kserve_proxy(request, name, "/ready")


@router.post("/v2/models/{name}/infer")
async def kserve_model_infer(request: Request, name: str) -> Response:
    return await _kserve_proxy(request, name, "/infer")


@router.post("/beta/litellm_basic_guardrail_api")
async def litellm_guardrail(
    request: Request, body: GuardrailRequest
) -> GuardrailResponse:
    """PII masking for litellm's ``generic_guardrail_api`` guardrail."""
    if body.input_type != "request" or not body.texts:
        return GuardrailResponse(action="NONE")

    settings = _settings(request)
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

    app = request.app.state
    try:
        async with privacy_filter(
            model_cfg, settings, app.vram_manager, app.state_manager
        ) as backend:
            masked_texts = []
            for text in body.texts:
                result = await backend.filter_text(
                    text,
                    mask_strategy=params.get("mask_strategy", "replace"),
                    categories=params.get("categories"),
                    require_complete=True,
                )
                masked_texts.append(result["masked_text"])
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(503, "Privacy filter unavailable.") from None

    if masked_texts == body.texts:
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
async def admin_list_models(request: Request) -> list[ModelStateResponse]:
    settings = _settings(request)
    rows = await request.app.state.state_manager.get_all()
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
            lane=model.lane.value
            if (model := settings.model_by_name(r.name))
            else None,
        )
        for r in rows
    ]


@admin_router.get("/admin/vram")
async def admin_vram(request: Request) -> JSONResponse:
    """VRAM ledger: budget, effective usage (lent VRAM counts as free) and the active loan."""
    return JSONResponse(await request.app.state.vram_manager.vram_summary())


@admin_router.post("/admin/models/unload")
async def admin_unload_model(request: Request, body: UnloadRequest) -> JSONResponse:
    try:
        await request.app.state.vram_manager.unload(body.model)
    except LeaseBusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse({"status": "ok", "model": body.model})
