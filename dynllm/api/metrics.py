"""Bounded, per-process chat telemetry. Persist only server metadata and numbers."""

from __future__ import annotations

import asyncio
import json
import secrets
from collections import OrderedDict
from dataclasses import dataclass, field
from time import monotonic

import anyio
from starlette.datastructures import MutableHeaders
from starlette.requests import ClientDisconnect

from dynllm.api.chat_response import SSELines


def _tokens(value):
    return value if type(value) is int and value >= 0 else None


@dataclass
class ChatMetrics:
    request_id: str = field(default_factory=lambda: secrets.token_hex(16))
    start: float = field(default_factory=monotonic)
    revision: str | None = None
    owner: str | None = None
    alias: str | None = None
    backend: str | None = None
    location: str | None = None
    status: int | None = None
    stream: bool = False
    wait_ms: float | None = None
    privacy_ms: float | None = None
    first_visible_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    reasoning_tokens: int | None = None
    evaluated_tokens: int | None = None
    cache_source: str | None = None
    failed: bool = False
    finished: bool = False

    def observe(self, data: bytes):
        # Observation must never change the bytes sent or break a valid stream.
        if data.strip() == b"[DONE]":
            self.finished = True
            return
        try:
            event = json.loads(data)
        except (ValueError, RecursionError):
            return
        if not isinstance(event, dict):
            return
        if event.get("error"):
            self.failed = True
            return
        usage = event.get("usage")
        if isinstance(usage, dict):
            self.prompt_tokens = _tokens(usage.get("prompt_tokens"))
            self.completion_tokens = _tokens(usage.get("completion_tokens"))
            self.cached_tokens = _tokens(usage.get("prompt_cache_hit_tokens"))
            prompt = usage.get("prompt_tokens_details")
            if isinstance(prompt, dict) and "cached_tokens" in prompt:
                self.cached_tokens = _tokens(prompt["cached_tokens"])
            if self.backend in ("neutronstar", "ns_omni") and isinstance(prompt, dict):
                self.evaluated_tokens = _tokens(prompt.get("evaluated_tokens"))
                source = prompt.get("cache_source")
                self.cache_source = None
                if source in ("none", "live", "ram", "disk", "mixed"):
                    self.cache_source = source
            details = usage.get("completion_tokens_details")
            if isinstance(details, dict):
                self.reasoning_tokens = _tokens(details.get("reasoning_tokens"))
        choices = event.get("choices")
        if not isinstance(choices, list):
            return
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            if choice.get("finish_reason"):
                self.finished = True
            part = choice.get("delta") or choice.get("message")
            if (
                isinstance(part, dict)
                and self.first_visible_ms is None
                and (
                    part.get("content") or part.get("tool_calls") or part.get("refusal")
                )
            ):
                self.first_visible_ms = round((monotonic() - self.start) * 1000, 3)

    def report(self, end: float, completed: bool) -> dict:
        if self.failed or (self.status is not None and self.status >= 400):
            outcome = "error"
        elif not completed:
            outcome = "cancelled"
        elif self.stream and not self.finished:
            outcome = "incomplete"
        else:
            outcome = "ok"
        elapsed = end - self.start
        rate = None
        if self.completion_tokens is not None and elapsed > 0 and outcome == "ok":
            rate = round(self.completion_tokens / elapsed, 2)
        return {
            "request_id": self.request_id,
            "revision": self.revision,
            "alias": self.alias,
            "backend": self.backend,
            "location": self.location,
            "status": self.status,
            "outcome": outcome,
            "stream": self.stream,
            "wait_ms": self.wait_ms,
            "privacy_ms": self.privacy_ms,
            "first_visible_ms": self.first_visible_ms,
            "duration_ms": round(elapsed * 1000, 3),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_tokens": self.cached_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "tokens_per_second": rate,
            **(
                {
                    "ns_evaluated_tokens": self.evaluated_tokens,
                    "ns_cache_source": self.cache_source,
                }
                if self.backend in ("neutronstar", "ns_omni")
                else {}
            ),
        }


class MetricsStore:
    """Keep the internal owner separate from the published catalog revision."""

    def __init__(self, capacity=1024, ttl=900):
        self.capacity = capacity
        self.ttl = ttl
        self.records = OrderedDict()

    def _expire(self, now):
        while self.records:
            oldest, _, _ = next(iter(self.records.values()))
            if oldest > now - self.ttl and len(self.records) <= self.capacity:
                break
            self.records.popitem(last=False)

    def finish(self, metrics: ChatMetrics, completed: bool):
        if metrics.revision is None and metrics.alias is None:
            return
        now = monotonic()
        self.records[metrics.request_id] = (
            now,
            metrics.owner or metrics.revision,
            metrics.report(now, completed),
        )
        self._expire(now)

    def lookup(self, request_id: str, owner: str) -> dict | None:
        self._expire(monotonic())
        record = self.records.get(request_id)
        if record and record[1] == owner:
            return record[2]
        return None

    def summary(self, owner: str | None) -> list[dict]:
        self._expire(monotonic())
        groups = {}
        for _, identity, record in self.records.values():
            if identity != owner or record["alias"] is None:
                continue
            groups.setdefault(record["alias"], []).append(record)
        result = []
        for alias, records in groups.items():
            entry = {"alias": alias, "requests": len(records)}
            for state in ("ok", "cancelled", "incomplete", "error"):
                entry[state] = sum(r["outcome"] == state for r in records)
            for key in (
                "duration_ms",
                "first_visible_ms",
                "tokens_per_second",
                "privacy_ms",
                "wait_ms",
            ):
                values = [
                    r[key]
                    for r in records
                    if r["outcome"] == "ok" and r[key] is not None
                ]
                entry["mean_" + key] = (
                    round(sum(values) / len(values), 3) if values else None
                )
            for key in (
                "prompt_tokens",
                "completion_tokens",
                "cached_tokens",
                "reasoning_tokens",
            ):
                values = [r[key] for r in records if r[key] is not None]
                entry[key] = sum(values) if values else None
                entry[key + "_samples"] = len(values)
            result.append(entry)
        return result


class ChatMetricsMiddleware:
    """Observe actual ASGI output, including legacy streams and failed sends."""

    def __init__(self, app, store: MetricsStore):
        self.app = app
        self.store = store

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or not scope["path"].endswith("/v1/chat/completions")
        ):
            return await self.app(scope, receive, send)

        metrics = ChatMetrics()
        scope.setdefault("state", {})["chat_metrics"] = metrics
        completed = False
        lines = None
        data = bytearray()

        async def watch(message):
            nonlocal completed, lines
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers["X-Request-ID"] = metrics.request_id
                metrics.status = message["status"]
                if (
                    headers.get("content-type", "")
                    .lower()
                    .startswith("text/event-stream")
                ):
                    metrics.stream = True
                    lines = SSELines()
            elif message["type"] == "http.response.body":
                chunk = message.get("body", b"")
                if lines is not None:
                    try:
                        for line in lines.feed(chunk):
                            if line.startswith(b"data:"):
                                if len(data) + len(line) > 4 * 1024 * 1024:
                                    raise ValueError("Oversized event")
                                data.extend(line[5:] + b"\n")
                            elif not line and data:
                                metrics.observe(bytes(data))
                                data.clear()
                    except ValueError:
                        lines = None
                        data.clear()
                elif chunk and not message.get("more_body"):
                    metrics.observe(chunk)
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body"):
                completed = True

        # Starlette normally observes disconnects only once streaming begins.
        # Keep a single ASGI reader while loading, filtering and waiting for
        # upstream headers too. Downstream listeners see the same disconnect.
        listener = None
        disconnected = asyncio.Event()

        async def monitor():
            while (await receive())["type"] != "http.disconnect":
                pass
            disconnected.set()
            if not completed:
                lifetime.cancel()

        async def read():
            nonlocal listener
            if listener is not None:
                await disconnected.wait()
                return {"type": "http.disconnect"}
            message = await receive()
            if message["type"] == "http.request" and not message.get("more_body"):
                listener = asyncio.create_task(monitor())
            return message

        try:
            with anyio.CancelScope() as lifetime:
                await self.app(scope, read, watch)
        except (ClientDisconnect, ConnectionError):
            raise
        except Exception:
            metrics.failed = True
            raise
        finally:
            if listener is not None:
                listener.cancel()
                with anyio.CancelScope(shield=True):
                    await asyncio.gather(listener, return_exceptions=True)
            self.store.finish(metrics, completed)
