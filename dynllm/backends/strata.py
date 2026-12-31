"""
Strata (SYCL engine for Intel Arc) backend.

Spawns one ``server_intel.py`` per loaded model; that server keeps a
``strata --serve`` process resident (weights, expert arena and VRAM tier load
once) and exposes an OpenAI-compatible API at ``/v1/``.

The engine argv lives in the model's ``strata_config`` JSON (``exe``, ``args``,
``env``, ``sampling``), so quant/context experiments never touch DynLLM's
config.  The binary this backend launches is the wrapper script
(``/opt/strata/run-server.sh``), which fixes the runtime: oneAPI's SYCL needs
the vendored Level Zero loader ahead of the system one on ``LD_LIBRARY_PATH``,
and the system 2024 loader segfaults the 2026.2 runtime.
"""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path

import httpx

from dynllm.backends.base import SubprocessBackend
from dynllm.core.config import BackendType, ModelConfig

logger = logging.getLogger(__name__)

_POLL_INTERVAL = 1.0

# A cold start maps a ~19 GB trunk, fills the VRAM expert tier and builds the
# engine's graphs; measured 60-150 s on the B50, so the budget is generous.
_READY_TIMEOUT_SECONDS = 900.0


class StrataBackend(SubprocessBackend):
    """Backend that manages a Strata server subprocess for one GGUF model."""

    def __init__(self, binary: str = "/opt/strata/run-server.sh") -> None:
        super().__init__(
            binary=binary,
            install_hint=(
                "Strata server wrapper not found. Build the SYCL engine under "
                "/opt/strata (see docs/QWEN4_35B.md there) and set "
                "backend.strata_binary to its run-server.sh."
            ),
        )

    @property
    def backend_type(self) -> BackendType:
        return BackendType.strata

    @property
    def ready_timeout_seconds(self) -> float:
        return _READY_TIMEOUT_SECONDS

    # ------------------------------------------------------------------
    # Launch
    # ------------------------------------------------------------------

    def _validate(self, model: ModelConfig) -> None:
        if model.strata_config is None:
            raise RuntimeError(
                f"Model '{model.name}' uses the strata backend but has no "
                "strata_config: point it at the engine JSON (exe/args/env)."
            )
        if not Path(model.strata_config).is_file():
            raise RuntimeError(f"Strata config not found: {model.strata_config}")
        if not Path(model.path).exists():
            raise RuntimeError(f"Model path not found: {model.path}")

    def _build_command(self, model: ModelConfig, port: int, workdir: Path) -> list[str]:
        cmd = [
            self._binary,
            "--engine",
            "strata",
            "--config",
            str(model.strata_config),
            "--tokenizer",
            str(Path(model.path) / "pack" / "tokenizer"),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
        cmd.extend(model.extra_args)
        return cmd

    def _build_env(self, model: ModelConfig) -> dict[str, str]:
        env = dict(os.environ)
        env.update(model.strata_env)
        return env

    # ------------------------------------------------------------------
    # Readiness
    # ------------------------------------------------------------------

    async def is_ready(self, port: int, model: ModelConfig, timeout: float) -> bool:
        """Poll ``/health``; it answers as soon as the API is bound, so also
        require the engine's ``loaded`` flag (the model may still be loading)."""
        url = f"http://127.0.0.1:{port}/health"
        deadline = asyncio.get_event_loop().time() + timeout

        async with httpx.AsyncClient(timeout=2.0) as client:
            while asyncio.get_event_loop().time() < deadline:
                if self._proc is not None and self._proc.returncode is not None:
                    logger.warning(
                        "strata server for '%s' died while waiting for readiness "
                        "(exit %s)",
                        model.name,
                        self._proc.returncode,
                    )
                    return False
                try:
                    resp = await client.get(url)
                    if resp.status_code == 200:
                        payload = resp.json()
                        if payload.get("status") == "ok" and payload.get(
                            "loaded", True
                        ):
                            logger.info(
                                "strata server on port %d is ready (model '%s')",
                                port,
                                model.name,
                            )
                            await self._warm_up(port, model)
                            return True
                except (httpx.ConnectError, httpx.ReadError, httpx.TimeoutException):
                    pass  # not bound yet
                except ValueError:
                    pass  # body not JSON yet

                await asyncio.sleep(_POLL_INTERVAL)

        logger.warning(
            "strata server on port %d did not become ready in %.0fs for '%s'",
            port,
            timeout,
            model.name,
        )
        return False

    async def _warm_up(self, port: int, model: ModelConfig) -> None:
        """Send one throwaway completion once the engine reports ready.

        The SYCL engine builds its request graphs and prompt caches lazily, and
        the first request after a cold start is the one most likely to come back
        with a 400/503 while those are still being built (measured on the B50:
        one long request right after ``/health`` turned ready failed, and the
        immediate retry succeeded).  A one-token turn primes them.

        Keep this prompt SHORT.  A ~2k-token warm-up was tried and is worse: it
        leaves a conversation checkpoint in the prompt cache, and the next long
        prefill (61k measured) then died with a device-lost even though the same
        prompt passed on a fresh engine.  A failure here must never fail the
        load: the next real request simply pays the cost.
        """
        url = f"http://127.0.0.1:{port}/v1/chat/completions"
        body = {
            "model": model.name,
            "messages": [{"role": "user", "content": "warm up"}],
            "max_tokens": 1,
            "temperature": 0,
            "stream": False,
        }
        try:
            async with httpx.AsyncClient(timeout=300.0) as client:
                resp = await client.post(url, json=body)
            logger.info(
                "strata warm-up on port %d: HTTP %d", port, resp.status_code
            )
        except Exception as exc:  # never let the warm-up fail the load
            logger.warning("strata warm-up on port %d failed: %s", port, exc)
