"""One independent HTTP pool per configured OpenAI-compatible provider."""

from __future__ import annotations

from contextlib import AsyncExitStack
from dataclasses import dataclass, field

import anyio
import httpx
from fastapi.responses import Response, StreamingResponse

from dynllm.api.chat_response import chat_events, chat_json, error_response
from dynllm.core.gateway import GatewayError
from dynllm.core.gateway_config import ProviderConfig
from dynllm.core.pseudonyms import Pseudonyms


@dataclass(frozen=True)
class Provider:
    config: ProviderConfig
    base_url: str = field(repr=False)
    api_key: str = field(repr=False)

    def __post_init__(self):
        try:
            url = httpx.URL(self.base_url)
        except (ValueError, httpx.InvalidURL):
            raise ValueError(f"Invalid URL in {self.config.base_url_env}") from None
        if (
            url.scheme != "https"
            or not url.host
            or url.userinfo
            or any(c in self.base_url for c in ("?", "#", "\\"))
            or any(c.isspace() for c in self.base_url)
        ):
            raise ValueError(
                f"Expected HTTPS API base URL in {self.config.base_url_env}"
            )

    def client(
        self, *, transport: httpx.AsyncBaseTransport | None = None
    ) -> httpx.AsyncClient:
        cfg = self.config
        return httpx.AsyncClient(
            transport=transport,
            base_url=self.base_url.rstrip("/") + "/",
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=httpx.Timeout(
                connect=cfg.connect_timeout,
                read=cfg.read_timeout,
                write=cfg.write_timeout,
                pool=cfg.pool_timeout,
            ),
            limits=httpx.Limits(max_connections=cfg.max_connections),
            trust_env=False,
            follow_redirects=False,
        )


class RemoteChat(Response):
    """Watch for disconnect even while waiting for headers or the first token."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        alias: str,
        body: dict,
        substitutions: Pseudonyms | None = None,
    ):
        super().__init__()
        self.client = client
        self.alias = alias
        self.substitutions = substitutions
        self.stream = body.get("stream", False)
        self.request = client.build_request(
            "POST",
            "chat/completions",
            json=body,
            headers={
                "Accept": "text/event-stream" if self.stream else "application/json"
            },
        )
        # A provider's cookie jar is shared by the pool, never by identities.
        self.request.headers.pop("cookie", None)

    async def _open(self, resources: AsyncExitStack) -> Response:
        try:
            upstream = await self.client.send(self.request, stream=True)
            resources.push_async_callback(upstream.aclose)
            if upstream.is_success and self.stream:
                media = upstream.headers.get("content-type", "").partition(";")[0]
                if media.strip().lower() != "text/event-stream":
                    return error_response(
                        GatewayError(502, "upstream_error", "Expected an SSE response.")
                    )
                return StreamingResponse(
                    chat_events(upstream, self.alias, self.substitutions),
                    media_type="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
                )
            return chat_json(
                await upstream.aread(),
                upstream.status_code,
                self.alias,
                upstream.headers.get("retry-after"),
                self.substitutions,
            )
        except httpx.PoolTimeout:
            return error_response(
                GatewayError(503, "provider_busy", "Provider pool is busy.")
            )
        except httpx.TimeoutException:
            return error_response(
                GatewayError(504, "upstream_timeout", "Provider timed out.")
            )
        except (httpx.HTTPError, httpx.InvalidURL):
            return error_response(
                GatewayError(502, "upstream_error", "Provider request failed.")
            )

    async def __call__(self, scope, receive, send):
        resources = AsyncExitStack()
        try:
            async with anyio.create_task_group() as group:

                async def disconnect():
                    while (await receive())["type"] != "http.disconnect":
                        pass
                    group.cancel_scope.cancel()

                group.start_soon(disconnect)
                response = await self._open(resources)
                if isinstance(response, StreamingResponse):
                    # Only one consumer may read ASGI disconnects.
                    await response.stream_response(send)
                else:
                    await response(scope, receive, send)
                group.cancel_scope.cancel()
        finally:
            if self.substitutions is not None:
                self.substitutions.clear()
            with anyio.CancelScope(shield=True):
                await resources.aclose()
