"""
HTTP proxy helpers.

Forward a request to a backend subprocess and stream (or buffer) the response
back to the caller.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack

import anyio
import httpx
from fastapi import Request
from fastapi.responses import Response, StreamingResponse
from starlette.background import BackgroundTask

from dynllm.api.chat_response import chat_events

logger = logging.getLogger(__name__)

_CONNECT_TIMEOUT = 10.0
# A 64k Strata prefill alone is ~90-120 s on the B50 (677 tok/s at 61k), and
# the first request after a load pays it before the first token. 120 s cut off
# healthy requests (HTTP 500 at exactly 120.0 s); the engine then kept working
# on a reply nobody was reading. Give a whole long turn room instead.
_READ_TIMEOUT = 900.0
_HOP_BY_HOP = ("content-length", "transfer-encoding", "content-encoding")


def _backend_url(port: int, path: str) -> str:
    return f"http://127.0.0.1:{port}/{path.lstrip('/')}"


def _forward_headers(request: Request) -> dict[str, str]:
    return {
        k: v
        for k, v in request.headers.items()
        if k.lower() in ("accept", "content-type")
    }


def _response_headers(resp: httpx.Response) -> dict[str, str]:
    return {k: v for k, v in resp.headers.items() if k.lower() not in _HOP_BY_HOP}


async def forward_request(
    request: Request,
    port: int,
    path: str,
    body: bytes,
) -> Response:
    """Forward *request* to a backend and return its buffered response."""
    async with httpx.AsyncClient(
        trust_env=False,
        timeout=httpx.Timeout(
            connect=_CONNECT_TIMEOUT, read=_READ_TIMEOUT, write=30.0, pool=5.0
        ),
    ) as client:
        resp = await client.request(
            request.method,
            _backend_url(port, path),
            headers=_forward_headers(request),
            content=body,
        )

    headers = _response_headers(resp)
    return Response(
        content=resp.content,
        status_code=resp.status_code,
        headers=headers,
        media_type=headers.get("content-type"),
    )


class BackendStream(StreamingResponse):
    """Own the upstream connection and model until streaming ends."""

    def __init__(self, response: httpx.Response, resources: AsyncExitStack) -> None:
        self.on_close: Callable[[], Awaitable[None]] | None = None
        self.alias: str | None = None
        self._resources = resources
        self._closed = False

        async def chunks() -> AsyncIterator[bytes]:
            try:
                source = (
                    chat_events(response, self.alias)
                    if self.alias
                    else response.aiter_bytes()
                )
                async for chunk in source:
                    yield chunk
            finally:
                await self.aclose()

        super().__init__(
            chunks(),
            status_code=response.status_code,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            background=BackgroundTask(self.aclose),
        )

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        with anyio.CancelScope(shield=True):
            try:
                await self._resources.aclose()
            finally:
                if self.on_close is not None:
                    await self.on_close()

    async def __call__(self, scope, receive, send) -> None:
        # A failed ASGI send can bypass both iteration and background tasks.
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self.aclose()


async def forward_streaming_request(
    request: Request,
    port: int,
    path: str,
    body: bytes,
) -> Response:
    """Forward a streaming (SSE) request and pipe the chunks back.

    Open the backend stream before constructing the response so a backend
    error (for example ns-server's 400 ``context exceeds capacity``) keeps its
    real HTTP status and JSON body.  Returning a ``StreamingResponse`` before
    opening the stream would send 200 to the client even when the backend
    rejected the request, and clients parsing SSE would then stall on the
    unexpected JSON body.
    """
    client = httpx.AsyncClient(
        trust_env=False,
        timeout=httpx.Timeout(
            connect=_CONNECT_TIMEOUT, read=_READ_TIMEOUT, write=30.0, pool=5.0
        ),
    )
    resources = AsyncExitStack()
    resources.push_async_callback(client.aclose)
    try:
        backend_resp = await resources.enter_async_context(
            client.stream(
                request.method,
                _backend_url(port, path),
                headers=_forward_headers(request),
                content=body,
            )
        )
        if 200 <= backend_resp.status_code < 300:
            return BackendStream(backend_resp, resources.pop_all())

        payload = await backend_resp.aread()
        headers = _response_headers(backend_resp)
        logger.warning(
            "backend 127.0.0.1:%d %s rejected streaming request with HTTP %d",
            port,
            path,
            backend_resp.status_code,
        )
        return Response(
            content=payload,
            status_code=backend_resp.status_code,
            headers=headers,
            media_type=headers.get("content-type"),
        )
    finally:
        with anyio.CancelScope(shield=True):
            await resources.aclose()
