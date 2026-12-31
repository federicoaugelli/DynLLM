"""Public response formats shared by local chat aliases and cloud providers."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator

import httpx
from fastapi.responses import JSONResponse, Response

from dynllm.core.gateway import GatewayError
from dynllm.core.pseudonyms import Pseudonyms

_LINE_BREAK = re.compile(rb"\r\n?|\n")
_MAX_EVENT = 4 * 1024 * 1024


def error_response(error: GatewayError) -> JSONResponse:
    headers = {}
    if error.status == 401:
        headers["WWW-Authenticate"] = "Bearer"
    if error.status == 503:
        headers["Retry-After"] = "1"
    return JSONResponse(
        {
            "error": {
                "message": str(error),
                "type": "server_error"
                if error.status >= 500
                else "invalid_request_error",
                "code": error.code,
                "param": error.param,
            }
        },
        status_code=error.status,
        headers=headers,
    )


def _alias(data: str | bytes, alias: str) -> dict:
    obj = json.loads(data)
    if not isinstance(obj, dict):
        raise ValueError("Invalid chat response")
    if "model" in obj:
        obj["model"] = alias
    if isinstance(obj.get("response"), dict) and "model" in obj["response"]:
        obj["response"]["model"] = alias
    return obj


def _upstream_error(status: int, obj: dict) -> JSONResponse:
    # Provider messages and arbitrary error fields may echo inputs or keys.
    error = obj.get("error")
    code = error.get("code") if isinstance(error, dict) else None
    if code not in (
        "slow",
        "rate_limit_exceeded",
        "context_length_exceeded",
        "insufficient_quota",
        "server_error",
    ):
        code = "rate_limit_exceeded" if status == 429 else "upstream_error"
    return error_response(GatewayError(status, code, "Upstream request failed."))


def chat_json(
    data: bytes,
    status: int,
    alias: str,
    retry_after: str | None,
    substitutions: Pseudonyms | None = None,
) -> Response:
    try:
        if 300 <= status < 400:
            raise ValueError("Redirect")
        obj = _alias(data, alias)
        if substitutions is not None and 200 <= status < 300:
            substitutions.restore(obj)
        if status >= 400 or obj.get("error") is not None:
            response = _upstream_error(status if status >= 400 else 502, obj)
        else:
            response = JSONResponse(obj, status_code=status)
    except (ValueError, RecursionError):
        response = error_response(
            GatewayError(
                status if status >= 400 else 502,
                "upstream_error",
                "Invalid upstream response.",
            )
        )
    if retry_after:
        response.headers["Retry-After"] = retry_after
    elif status == 503:
        response.headers["Retry-After"] = "1"
    return response


class SSELines:
    """Split CR, LF and CRLF, including across reads. Retain Unicode separators."""

    def __init__(self):
        self.pending = bytearray()
        self.after_cr = False

    def feed(self, chunk: bytes):
        if not chunk:
            return
        start = 1 if self.after_cr and chunk.startswith(b"\n") else 0
        self.after_cr = chunk.endswith(b"\r")
        for match in _LINE_BREAK.finditer(chunk, start):
            self.pending.extend(chunk[start : match.start()])
            if len(self.pending) > _MAX_EVENT:
                raise ValueError("Oversized SSE line")
            yield bytes(self.pending)
            self.pending.clear()
            start = match.end()
        self.pending.extend(chunk[start:])
        if len(self.pending) > _MAX_EVENT:
            raise ValueError("Oversized SSE line")


async def _lines(response: httpx.Response) -> AsyncIterator[bytes]:
    lines = SSELines()
    async for chunk in response.aiter_bytes():
        for line in lines.feed(chunk):
            yield line
    if lines.pending:
        yield bytes(lines.pending)


async def chat_events(
    response: httpx.Response, alias: str, substitutions: Pseudonyms | None = None
) -> AsyncIterator[bytes]:
    """Decode fragmented UTF-8/CRLF and join data lines within a single SSE event."""
    data = bytearray()
    first = True
    last = {}

    def flush():
        if substitutions is not None and (choices := substitutions.flush()):
            yield b"data: " + JSONResponse(last | {"choices": choices}).body + b"\n\n"

    try:
        async for line in _lines(response):
            if first:
                line = line.removeprefix(b"\xef\xbb\xbf")
                first = False
            if line:
                key, _, value = line.partition(b":")
                if key == b"data":
                    data.extend(value.removeprefix(b" ") + b"\n")
                    if len(data) > _MAX_EVENT:
                        raise ValueError("Oversized SSE event")
                else:
                    # Pass keepalives, event names, IDs and retry hints immediately.
                    yield line + b"\n"
                continue
            if not data:
                yield b"\n"
                continue
            payload = data.decode("utf-8").strip()
            data.clear()
            if payload == "[DONE]":
                for chunk in flush():
                    yield chunk
                yield b"data: [DONE]\n\n"
                return
            if not payload:
                yield b"data:\n\n"
                continue
            obj = _alias(payload, alias)
            if obj.get("error") is not None:
                yield b"data: " + _upstream_error(502, obj).body + b"\n\n"
                return
            if substitutions is not None:
                substitutions.restore(obj)
                last = {
                    k: obj[k] for k in ("id", "object", "created", "model") if k in obj
                }
            yield b"data: " + JSONResponse(obj).body + b"\n\n"
        if data:
            raise ValueError("Truncated SSE event")
        for chunk in flush():
            yield chunk
    except (httpx.HTTPError, ValueError, RecursionError) as exc:
        # Headers have already gone out. Never retry a partially emitted turn.
        code = (
            "upstream_timeout"
            if isinstance(exc, httpx.TimeoutException)
            else "upstream_error"
        )
        error = error_response(GatewayError(502, code, "Upstream stream interrupted."))
        yield b"data: " + error.body + b"\n\n"
