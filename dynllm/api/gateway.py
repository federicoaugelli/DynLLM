"""Authenticated endpoints for the opt-in alias registry."""

from __future__ import annotations

import json
from time import monotonic

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from pydantic import ValidationError

from dynllm.api.chat_response import error_response
from dynllm.api.gateway_runtime import Session, single_header
from dynllm.api.privacy import filter_chat
from dynllm.api.remote import RemoteChat
from dynllm.api.routes import (
    chat_completions,
    list_models,
    local_model_info,
    proxy_chat,
)
from dynllm.api.schemas import (
    ChatCompletionRequest,
    CompletionRequest,
    EmbeddingRequest,
    ModelObject,
    ModelsResponse,
    RerankRequest,
    ResponsesRequest,
)
from dynllm.core.chat import parse_chat_body, parse_json, prepare_payload
from dynllm.core.gateway import GatewayError

router = APIRouter()

_LOCAL_LLM_FIELDS = {
    "/v1/responses": ResponsesRequest.model_fields,
    "/v1/completions": CompletionRequest.model_fields,
    "/v1/embeddings": EmbeddingRequest.model_fields,
    "/v1/rerank": RerankRequest.model_fields,
}


async def require_local(request: Request):
    gateway = request.state.gateway
    gateway.authenticate(
        request,
        "local",
        optional=gateway.settings.legacy_local_api
        and not gateway.settings.local_credential_env,
    )
    if gateway.settings.legacy_local_api:
        return
    fields = _LOCAL_LLM_FIELDS.get(request.scope["route"].path)
    if fields:
        try:
            data = parse_json(await request.body())
        except (ValueError, RecursionError):
            raise GatewayError(
                400, "invalid_json", "Expected unambiguous JSON."
            ) from None
        if not isinstance(data, dict) or data.keys() - fields.keys():
            raise GatewayError(400, "invalid_option", "Unsupported service field.")


async def require_admin(request: Request):
    gateway = request.state.gateway
    gateway.authenticate(
        request,
        "admin",
        optional=gateway.settings.legacy_local_api
        and not gateway.settings.admin_credential_env,
    )


async def chat_session(request: Request) -> Session:
    return request.state.gateway.authenticate(request, "chat").session


@router.post("/admin/gateway/check")
async def check_gateway(request: Request):
    await request.app.state.gateway_reloader.reload(request, check_only=True)
    return {"status": "valid"}


@router.post("/admin/gateway/reload")
async def reload_gateway(request: Request):
    await request.app.state.gateway_reloader.reload(request)
    return {"status": "reloaded"}


@router.get("/v1/metrics")
async def metrics(
    request: Request, session: Session = Depends(chat_session)
) -> Response:
    store = request.app.state.metrics
    return JSONResponse(
        {"retention_seconds": store.ttl, "models": store.summary(session.metrics_id)},
        headers={"Cache-Control": "private, no-store"},
    )


@router.get("/v1/metrics/{request_id}")
async def request_metrics(
    request_id: str, request: Request, session: Session = Depends(chat_session)
) -> Response:
    record = request.app.state.metrics.lookup(request_id, session.metrics_id)
    if record is None:
        raise GatewayError(404, "metrics_not_found", "Request metrics unavailable.")
    return JSONResponse(record, headers={"Cache-Control": "private, no-store"})


def _discovery(request: Request, response: Response):
    response.headers["Cache-Control"] = "private, no-store"
    gateway = request.state.gateway
    legacy = gateway.settings.legacy_local_api
    identity = gateway.authenticate(request, "chat", optional=legacy)
    return gateway.settings, identity


@router.get("/v1/models")
async def models(request: Request, response: Response) -> ModelsResponse:
    settings, identity = _discovery(request, response)
    result = (
        await list_models(request)
        if settings.legacy_local_api
        else ModelsResponse(data=[])
    )
    if identity:
        result.data.extend(
            ModelObject(id=name) for name in identity.session.view.routes
        )
    return result


@router.get("/v1/models/{model_id:path}")
async def model(model_id: str, request: Request, response: Response) -> ModelObject:
    settings, identity = _discovery(request, response)
    if settings.legacy_local_api and (local := settings.model_by_public_name(model_id)):
        return local_model_info(local)
    if identity and model_id in identity.session.view.routes:
        return ModelObject(id=model_id)
    raise GatewayError(404, "model_not_found", "Model is not available.", "model")


@router.get("/v1/catalog")
async def catalog(
    request: Request, session: Session = Depends(chat_session)
) -> Response:
    etag = f'"{session.revision}"'
    headers = {
        "ETag": etag,
        "Vary": "Authorization",
        "Cache-Control": "private, no-cache",
    }
    tags = request.headers.get("if-none-match", "").split(",")
    if any(tag.strip().removeprefix("W/") in (etag, "*") for tag in tags):
        return Response(status_code=304, headers=headers)
    return JSONResponse(session.catalog(), headers=headers)


async def _legacy_chat(request: Request, payload: dict) -> Response:
    # Preserve local extensions (including OCR image input). Never fall
    # back to this path after failing authentication for a cloud model.
    if single_header(request, "X-DynLLM-Privacy") not in (None, "off"):
        raise GatewayError(
            400,
            "privacy_unsupported",
            "Legacy local chat does not support filtering.",
        )
    if single_header(request, "X-DynLLM-Revision") is not None:
        raise GatewayError(
            409, "stale_revision", "Local model is outside the gateway catalog."
        )
    try:
        local = ChatCompletionRequest.model_validate(payload)
    except ValidationError:
        raise GatewayError(
            400, "invalid_request", "Invalid local chat request."
        ) from None
    return await chat_completions(request, local)


@router.post("/v1/chat/completions")
async def chat(request: Request) -> Response:
    state = request.app.state
    gateway = request.state.gateway
    stats = request.state.chat_metrics
    legacy = gateway.settings.legacy_local_api
    identity = gateway.authenticate(request, "chat", optional=legacy)
    if identity:
        stats.revision = identity.session.revision
        stats.owner = identity.session.metrics_id
    payload = parse_chat_body(await request.body()) if legacy else None
    if legacy and gateway.settings.model_by_public_name(payload["model"]):
        return await _legacy_chat(request, payload)
    if not identity:
        raise GatewayError(
            401, "invalid_api_key", "A valid bearer credential is required."
        )
    session = identity.session
    session.check_revision(request)
    if payload is None:
        payload = parse_chat_body(await request.body())
    route = session.view.resolve(payload["model"])
    stats.alias = route.alias
    stats.location = "remote" if route.provider else "local"
    if route.provider:
        stats.backend = "openai_compatible"
    else:
        model = gateway.settings.model_by_name(route.target)
        stats.backend = model.backend.value
    body = prepare_payload(route, payload)
    substitutions = None
    if route.filter_required(single_header(request, "X-DynLLM-Privacy")):
        started = monotonic()
        try:
            substitutions = await filter_chat(
                body,
                gateway.settings,
                state.vram_manager,
                state.state_manager,
                reversible=route.provider is not None,
            )
        finally:
            stats.privacy_ms = round((monotonic() - started) * 1000, 3)
    if route.provider:
        return RemoteChat(
            gateway.clients[route.provider], route.alias, body, substitutions
        )

    try:
        return await proxy_chat(
            request,
            model,
            alias=route.alias,
            stream=body.get("stream", False),
            body=json.dumps(body).encode(),
        )
    except HTTPException as exc:
        # Local startup failures can contain worker command lines and paths.
        response = error_response(
            GatewayError(
                exc.status_code, "local_unavailable", "Local model unavailable."
            )
        )
        if exc.headers and "Retry-After" in exc.headers:
            response.headers["Retry-After"] = exc.headers["Retry-After"]
        return response
