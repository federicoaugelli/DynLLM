import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from dynllm.backends import PrivacyFilterBackend
from dynllm.core.config import ModelConfig


def _filter(**options):
    return ModelConfig(
        name="privacy-filter",
        path="/models/privacy-filter",
        backend="privacy_filter",
        model_type="classification",
        **options,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options, device",
    [
        (dict(vram_mb=4096), "auto"),
        (dict(vram_mb=0), "cpu"),
        (dict(vram_mb=0, lane="cpu"), "cpu"),
    ],
)
async def test_filter_placement(monkeypatch, options, device):
    pipeline = Mock()
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(pipeline=pipeline))
    monkeypatch.setattr("dynllm.backends.privacy_filter.empty_torch_cache", Mock())
    backend = PrivacyFilterBackend()
    try:
        await backend.start(_filter(**options), 0)
        placement = {"device": "cpu"} if device == "cpu" else {"device_map": "auto"}
        pipeline.assert_called_once_with(
            "token-classification", model="/models/privacy-filter", **placement
        )
    finally:
        await backend.stop()
    assert not backend.loaded


def test_filter_requires_vram_for_gpu_placement():
    with pytest.raises(ValueError, match="vram_mb > 0"):
        _filter(vram_mb=0, target_device="XPU")
    with pytest.raises(ValueError, match="target_device"):
        _filter(vram_mb=4096, target_device="typo")
    with pytest.raises(ValueError, match="privacy_env"):
        _filter(vram_mb=0, privacy_env={"FOO": "bar"})


@pytest.fixture
def gpu_filter(tmp_path, monkeypatch):
    # Exercise the actual pipe and process lifecycle without a GPU or weights.
    (tmp_path / "torch.py").write_text("from unittest.mock import Mock\nxpu = Mock()\n")
    (tmp_path / "transformers.py").write_text("""
import os
import time
from types import SimpleNamespace
from unittest.mock import Mock

class Classifier:
    model = Mock()
    model.config.max_position_embeddings = 10
    class tokenizer:
        model_max_length = 10
        def __new__(cls, text, **kwargs):
            return {"input_ids": text.split()}

    def __call__(self, text, **kwargs):
        if text == "stall":
            time.sleep(60)
        return [dict(entity_group="private_email", start=0, end=len(text),
                     word=text, score=1.0)]

def pipeline(task, model, device_map):
    assert "PROVIDER_KEY" not in os.environ
    assert device_map == os.environ["EXPECTED_DEVICE"]
    if device_map == "xpu:0":
        import torch
        torch.xpu.init.assert_called_once()
    classifier = Classifier()
    classifier.device = device_map
    return classifier
""")
    monkeypatch.setenv("PROVIDER_KEY", "excluded")

    def build(target):
        return _filter(
            vram_mb=4096,
            target_device=target,
            privacy_env={
                "PYTHONPATH": str(tmp_path),
                "EXPECTED_DEVICE": target.strip().lower() + ":0",
            },
        )

    return build


@pytest.mark.asyncio
@pytest.mark.parametrize("target", [" xpu ", "CUDA"])
async def test_gpu_filter_isolated_and_reaped(gpu_filter, target):
    backend = PrivacyFilterBackend()
    backend.excluded_env = {"PROVIDER_KEY"}
    try:
        await backend.start(gpu_filter(target), 0)
        worker = backend._worker
        assert backend.loaded and backend.pid
        with pytest.raises(RuntimeError, match="classification failed"):
            await backend.filter_text("word " * 11, require_complete=True)
        texts = ["first\nline", "second"]
        replies = await asyncio.gather(*(backend.filter_text(t) for t in texts))
        assert [r["spans"][0]["word"] for r in replies] == texts
        assert all(r["masked_text"] == "[EMAIL]" for r in replies)
    finally:
        await backend.stop()
    assert worker.returncode is not None
    assert not backend.loaded


@pytest.mark.asyncio
async def test_cancelled_gpu_request_discards_worker(gpu_filter):
    backend = PrivacyFilterBackend()
    backend.excluded_env = {"PROVIDER_KEY"}
    try:
        await backend.start(gpu_filter("XPU"), 0)
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(backend.filter_text("stall"), timeout=0.1)
        assert backend.has_exited
        with pytest.raises(RuntimeError, match="unavailable"):
            await backend.filter_text("another request")
    finally:
        await backend.stop()
