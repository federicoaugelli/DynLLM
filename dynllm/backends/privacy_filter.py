from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from dynllm.backends.base import InProcessBackend
from dynllm.backends.gpu import empty_torch_cache
from dynllm.core.config import BackendType, ModelConfig

logger = logging.getLogger(__name__)

MASK_TAGS: dict[str, str] = {
    "private_person": "[PERSON]",
    "private_email": "[EMAIL]",
    "private_phone": "[PHONE]",
    "private_address": "[ADDRESS]",
    "private_url": "[URL]",
    "private_date": "[DATE]",
    "account_number": "[ACCOUNT_NUMBER]",
    "secret": "[SECRET]",
}


class PrivacyFilterBackend(InProcessBackend):
    """Mask PII locally. Explicit GPU targets own a disposable runtime so
    unloading releases the driver and its host allocations as well as weights.
    """

    def __init__(self) -> None:
        self._pipeline: Any | None = None
        self._worker: asyncio.subprocess.Process | None = None
        self._worker_lock = asyncio.Lock()
        self.excluded_env: set[str] = set()
        self._stopped = False
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="privacy")

    @property
    def backend_type(self) -> BackendType:
        return BackendType.privacy_filter

    @property
    def loaded(self) -> bool:
        return self._pipeline is not None or (
            self._worker is not None and not self.has_exited
        )

    @property
    def has_exited(self) -> bool:
        return self._worker is not None and self._worker.returncode is not None

    @property
    def pid(self) -> int | None:
        return self._worker.pid if self._worker is not None else None

    async def _start_worker(self, model: ModelConfig) -> None:
        env = dict(os.environ, **model.privacy_env)
        for key in self.excluded_env:
            env.pop(key, None)
        self._worker = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "dynllm.backends.privacy_worker",
            str(model.path),
            model.target_device,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            limit=32 * 1024 * 1024,  # one JSON line can contain many spans
            env=env,
        )
        assert self._worker.stdout is not None
        device = (await self._worker.stdout.readline()).decode().strip()
        if device != model.target_device.lower() + ":0":
            raise RuntimeError(
                f"Could not initialize privacy filter on {model.target_device}"
            )
        logger.info(
            "Privacy filter '%s' loaded on %s (PID %d)", model.name, device, self.pid
        )

    async def _stop_worker(self) -> None:
        worker = self._worker
        if worker is not None and worker.returncode is None:
            try:
                worker.terminate()
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(worker.communicate(), timeout=5)
            except TimeoutError:
                worker.kill()
                await worker.communicate()

    async def _classify_gpu(self, text: str, require_complete: bool) -> list[dict]:
        # A cancelled request must never leave a reply for the next caller.
        async with self._worker_lock:
            worker = self._worker
            if worker is None or self.has_exited:
                raise RuntimeError("Privacy worker unavailable")
            assert worker.stdin is not None and worker.stdout is not None
            try:
                worker.stdin.write(
                    json.dumps([text, require_complete]).encode() + b"\n"
                )
                await worker.stdin.drain()
                reply = json.loads(await worker.stdout.readline())
            except BaseException:
                await self._stop_worker()
                raise
            if not isinstance(reply, list):
                raise RuntimeError("Privacy classification failed")
            return reply

    async def _load(self, model: ModelConfig) -> None:
        model_path = str(model.path)
        logger.info("Loading privacy filter model '%s' …", model_path)

        if model.target_device in {"XPU", "CUDA"}:
            await self._start_worker(model)
            return

        def _load_sync() -> None:
            from dynllm.backends.privacy_worker import load_pipeline

            self._pipeline = load_pipeline(model_path, model.target_device)

        try:
            await self._run(_load_sync)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load privacy filter model '{model_path}': {exc}"
            ) from exc
        logger.info("Privacy filter model '%s' loaded successfully", model.name)

    async def _unload(self) -> None:
        if self._stopped:
            return

        # Serialize with a load or classification still running in the worker
        # after its awaiting request has been cancelled.
        def _unload_sync() -> None:
            if self._pipeline is not None:
                self._pipeline = None
                empty_torch_cache()

        if self._worker is not None:
            async with self._worker_lock:
                await self._stop_worker()
                self._worker = None
        else:
            await self._run(_unload_sync)
        self._executor.shutdown(wait=False)
        self._stopped = True
        logger.info("Privacy filter model unloaded")

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    async def filter_text(
        self,
        text: str,
        *,
        mask_strategy: str = "replace",
        categories: list[str] | None = None,
        require_complete: bool = False,
    ) -> dict:
        """Detect and mask PII spans in *text*.

        ``mask_strategy`` is one of ``replace`` (category tag), ``redact``
        (``[REDACTED]``) or ``hash`` (``[REDACTED_<hash>]``).  ``categories``
        limits masking to the given ``entity_group`` values.
        """
        if self._worker is not None:
            spans = await self._classify_gpu(text, require_complete)
        elif self._pipeline is not None:
            from dynllm.backends.privacy_worker import classify

            spans = await self._run(classify, self._pipeline, text, require_complete)
        else:
            raise RuntimeError("Privacy filter model not loaded")
        if categories:
            allowed = set(categories)
            spans = [s for s in spans if s["entity_group"] in allowed]

        return {
            "masked_text": self._apply_mask(text, spans, mask_strategy),
            "spans": spans,
        }

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    async def _run(self, fn, *args):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, lambda: fn(*args))

    def _apply_mask(self, text: str, spans: list[dict], strategy: str) -> str:
        if not spans:
            return text
        masked = text
        for span in sorted(spans, key=lambda s: s["start"], reverse=True):
            tag = self._mask_tag(span["entity_group"], strategy)
            masked = masked[: span["start"]] + tag + masked[span["end"] :]
        return masked

    @staticmethod
    def _mask_tag(entity_group: str, strategy: str) -> str:
        if strategy == "redact":
            return "[REDACTED]"
        if strategy == "hash":
            digest = hashlib.sha256(entity_group.encode()).hexdigest()[:8]
            return f"[REDACTED_{digest}]"
        return MASK_TAGS.get(entity_group, "[PII]")
