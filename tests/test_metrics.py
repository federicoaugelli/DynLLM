import pytest
from dynllm.api.metrics import ChatMetrics, ChatMetricsMiddleware, MetricsStore


def test_metrics_expiry_and_limit(monkeypatch):
    store = MetricsStore(capacity=1, ttl=10)
    fake_time = 100
    monkeypatch.setattr("dynllm.api.metrics.monotonic", lambda: fake_time)
    a, b = (
        ChatMetrics(start=99, alias="model", revision="rev", status=200)
        for _ in range(2)
    )
    store.finish(a, True)
    store.finish(b, True)
    assert store.lookup(a.request_id, "rev") is None
    assert store.lookup(b.request_id, "rev")["duration_ms"] == 1000
    fake_time += 10
    assert store.lookup(b.request_id, "rev") is None
    assert not store.summary("rev")


@pytest.mark.asyncio
async def test_abandoned_stream_metrics():
    store = MetricsStore()

    async def interrupted(scope, receive, send):
        stats = scope["state"]["chat_metrics"]
        stats.alias = "a"
        stats.revision = "rev"
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"text/event-stream")],
            }
        )
        await send(
            {
                "type": "http.response.body",
                "body": b'data: {"choices":[{"delta":{"content":"hey"}}]}\r\n\r\n',
                "more_body": True,
            }
        )

    async def send(message):
        pass

    app = ChatMetricsMiddleware(interrupted, store)
    scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions"}
    await app(scope, None, send)
    trace = store.lookup(scope["state"]["chat_metrics"].request_id, "rev")
    assert trace["outcome"] == "cancelled" and trace["first_visible_ms"] is not None


def test_optional_engine_telemetry_is_scoped_and_typed():
    usage = b'{"usage":{"prompt_tokens_details":{"cached_tokens":30,"evaluated_tokens":17,"cache_source":"disk"}}}'
    stats = ChatMetrics(backend="neutronstar")
    stats.observe(usage)
    assert stats.report(stats.start + 1, True)["ns_evaluated_tokens"] == 17
    assert stats.cache_source == "disk"
    stats.observe(b'{"usage":{"prompt_tokens_details":{"cache_source":"private"}}}')
    assert stats.cache_source is None
    other = ChatMetrics(backend="openai_compatible")
    other.observe(usage)
    assert "ns_cache_source" not in other.report(other.start + 1, True)
