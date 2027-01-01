"""WebSocket relay for full-duplex ``ns-omni`` realtime sessions (``/v1/realtime``)."""

from __future__ import annotations

import json
import logging

import anyio
import websockets
from fastapi import HTTPException, WebSocket, WebSocketDisconnect
from websockets.exceptions import ConnectionClosed, InvalidStatus

from dynllm.api.gateway_runtime import Gateway, Identity
from dynllm.api.lifecycle import acquire_model, finish_request
from dynllm.api.realtime_openai import OpenAIRealtimeBridge, TouchThrottle, run_duplex
from dynllm.core.config import BackendType, ModelConfig
from dynllm.core.gateway import GatewayError

logger = logging.getLogger(__name__)

# Maximum WebSocket message payload (64 MiB — matches ns-omni MAX_BODY).
_MAX_WS_BYTES = 64 * 1024 * 1024
_UPSTREAM_OPEN_TIMEOUT = 15.0
_BROWSER_KEY_PREFIX = "openai-insecure-api-key."


def _authenticate_websocket(
    gateway: Gateway, websocket: WebSocket, protocols: list[str]
) -> Identity | None:
    # An explicit Authorization header always wins, even when malformed.
    if "authorization" in websocket.headers:
        return gateway.authenticate(websocket, "chat")
    keys = [
        p.removeprefix(_BROWSER_KEY_PREFIX)
        for p in protocols
        if p.startswith(_BROWSER_KEY_PREFIX)
    ]
    return gateway.authenticate_key(
        keys[0] if len(keys) == 1 else "",
        "chat",
        optional=gateway.settings.legacy_local_api,
    )


def _resolve_protocol(websocket: WebSocket, protocols: list[str]) -> tuple[str, bool]:
    protocol = websocket.query_params.get("protocol", "openai").strip().lower()
    if protocol not in ("openai", "omni"):
        raise GatewayError(
            400,
            "invalid_request",
            "Invalid 'protocol' query parameter (expected 'openai' or 'omni').",
            "protocol",
        )
    api = websocket.query_params.get("api", "").strip().lower()
    if api not in ("", "beta", "ga"):
        raise GatewayError(
            400,
            "invalid_request",
            "Invalid 'api' query parameter (expected 'beta' or 'ga').",
            "api",
        )
    if api == "beta":
        return protocol, True
    if api == "ga":
        return protocol, False
    beta_hdr = " ".join(websocket.headers.getlist("openai-beta")).lower()
    protos = [p.lower() for p in protocols]
    is_beta = ("realtime=v1" in beta_hdr) or ("openai-beta.realtime-v1" in protos)
    return protocol, is_beta


def _require_gateway_omni(model_cfg: ModelConfig | None) -> ModelConfig:
    if model_cfg is None or model_cfg.backend != BackendType.ns_omni:
        raise GatewayError(
            400,
            "realtime_unsupported",
            "Model does not support /v1/realtime.",
            "model",
        )
    return model_cfg


def _resolve_realtime_target(
    websocket: WebSocket,
) -> tuple[ModelConfig, str, str | None, str, bool]:
    """Validate auth, model alias, and ``realtime`` capability before ``accept()``.

    Returns ``(model_cfg, public_alias, chosen_subprotocol, protocol, is_beta)``.
    Raises :class:`GatewayError` or :class:`HTTPException` on any rejection.
    """
    model_name = websocket.query_params.get("model", "").strip()
    if not model_name:
        raise GatewayError(
            400, "invalid_request", "Query parameter 'model' is required.", "model"
        )

    duplex = websocket.query_params.get("duplex", "1").strip().lower()
    if duplex not in ("0", "1", "true", "false"):
        raise GatewayError(
            400, "invalid_request", "Invalid 'duplex' query parameter.", "duplex"
        )
    protocols = [
        name.strip()
        for header in websocket.headers.getlist("sec-websocket-protocol")
        for name in header.split(",")
    ]
    # Only echo the negotiated protocol, never the browser credential.
    subprotocol = "realtime" if "realtime" in protocols else None
    protocol, is_beta = _resolve_protocol(websocket, protocols)

    if hasattr(websocket.state, "gateway"):
        gateway: Gateway = websocket.state.gateway
        identity = _authenticate_websocket(gateway, websocket, protocols)
        if gateway.settings.legacy_local_api:
            local = gateway.settings.model_by_public_name(model_name)
            if local is not None:
                _require_gateway_omni(local)
                return local, local.public_name, subprotocol, protocol, is_beta

        if not identity or identity.session is None:
            raise GatewayError(
                401, "invalid_api_key", "A valid bearer credential is required."
            )
        identity.session.check_revision(websocket)
        route = identity.session.view.resolve(model_name)
        if "realtime" not in route.allow:
            raise GatewayError(
                403,
                "realtime_forbidden",
                "Realtime capability is not enabled for this model.",
                "model",
            )
        if route.provider is not None:
            raise GatewayError(
                400,
                "realtime_unsupported",
                "Remote models do not support /v1/realtime.",
                "model",
            )
        model_cfg = _require_gateway_omni(gateway.settings.model_by_name(route.target))
        return model_cfg, route.alias, subprotocol, protocol, is_beta

    model_cfg = websocket.app.state.settings.model_by_public_name(model_name)
    if model_cfg is None:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_name}' is not configured in DynLLM.",
        )
    if model_cfg.backend != BackendType.ns_omni:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Model '{model_name}' uses the {model_cfg.backend.value} backend "
                "and does not support /v1/realtime."
            ),
        )
    return model_cfg, model_cfg.public_name, subprotocol, protocol, is_beta


def _rewrite_ready_frame(text: str, alias: str) -> tuple[str, bool]:
    """Rewrite ``model`` in ``session.ready`` to the public alias."""
    try:
        payload = json.loads(text)
    except ValueError:
        return text, False
    if isinstance(payload, dict) and payload.get("type") == "session.ready":
        payload["model"] = alias
        return json.dumps(payload, separators=(",", ":")), True
    return text, False


async def _send_error_and_close(
    websocket: WebSocket, code: int, err_code: str, message: str
) -> None:
    try:
        await websocket.send_text(
            json.dumps(
                {
                    "type": "error",
                    "error": {
                        "type": err_code,
                        "code": err_code,
                        "message": message,
                    },
                }
            )
        )
    except Exception:
        pass
    try:
        await websocket.close(code=code, reason=message[:120])
    except Exception:
        pass


async def handle_realtime_websocket(websocket: WebSocket) -> None:
    """Authenticate, acquire the ``ns-omni`` worker, and relay WebSocket frames."""
    try:
        model_cfg, public_alias, subprotocol, protocol, is_beta = (
            _resolve_realtime_target(websocket)
        )
    except (GatewayError, HTTPException) as exc:
        logger.debug("Rejected /v1/realtime handshake: %s", exc)
        await websocket.close(code=1008)
        return

    duplex = websocket.query_params.get("duplex", "1").strip()
    await websocket.accept(subprotocol=subprotocol)

    vram = websocket.app.state.vram_manager
    state = websocket.app.state.state_manager
    try:
        port = await acquire_model(model_cfg, vram)
    except HTTPException:
        await _send_error_and_close(
            websocket, 1013, "local_unavailable", "Local model unavailable."
        )
        return

    upstream_url = f"ws://127.0.0.1:{port}/v1/realtime?duplex={duplex}"
    try:
        try:
            upstream = await websockets.connect(
                upstream_url,
                max_size=_MAX_WS_BYTES,
                ping_interval=None,
                open_timeout=_UPSTREAM_OPEN_TIMEOUT,
            )
        except InvalidStatus as exc:
            status = getattr(getattr(exc, "response", None), "status_code", 0)
            if status == 503:
                await _send_error_and_close(
                    websocket,
                    1013,
                    "realtime_busy",
                    "Another realtime session is active.",
                )
            else:
                await _send_error_and_close(
                    websocket,
                    1011,
                    "upstream_rejected",
                    "Realtime backend rejected connection.",
                )
            return
        except Exception as exc:
            logger.warning("Failed to connect to ns-omni upstream: %s", exc)
            await _send_error_and_close(
                websocket,
                1011,
                "upstream_unavailable",
                "Could not connect to realtime backend.",
            )
            return

        try:
            if protocol == "omni":
                await _relay_session(
                    websocket, upstream, model_cfg.name, public_alias, state
                )
            else:
                bridge = OpenAIRealtimeBridge(
                    websocket,
                    upstream,
                    model_name=model_cfg.name,
                    public_alias=public_alias,
                    state=state,
                    beta=is_beta,
                )
                await bridge.run()
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    await upstream.close()
                except Exception:
                    pass
    finally:
        await finish_request(model_cfg.name, state, vram)


async def _relay_session(
    client: WebSocket,
    upstream,
    model_name: str,
    public_alias: str,
    state,
) -> None:
    touch = TouchThrottle(state, model_name)
    saw_ready = False

    async def client_to_upstream() -> None:
        try:
            while True:
                msg = await client.receive()
                if msg.get("type") == "websocket.disconnect":
                    return
                if msg.get("text") is not None:
                    await upstream.send(msg["text"])
                elif msg.get("bytes") is not None:
                    await upstream.send(msg["bytes"])
                await touch.maybe_touch()
        except (WebSocketDisconnect, ConnectionClosed):
            return

    async def upstream_to_client() -> None:
        nonlocal saw_ready
        try:
            async for raw in upstream:
                if isinstance(raw, bytes):
                    await client.send_bytes(raw)
                else:
                    if not saw_ready:
                        raw, saw_ready = _rewrite_ready_frame(raw, public_alias)
                    await client.send_text(raw)
        except (WebSocketDisconnect, ConnectionClosed):
            return

    await run_duplex(client, client_to_upstream(), upstream_to_client())
