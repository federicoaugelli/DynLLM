"""
DynLLM application entry point.

Usage (via uv):
    uv run dynllm
    uv run dynllm --config /path/to/config.yaml
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import signal
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

import uvicorn
from fastapi import Depends, FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from starlette.exceptions import HTTPException

from dynllm.api import gateway
from dynllm.api.chat_response import error_response
from dynllm.api.gateway_runtime import (
    Gateway,
    GatewayMiddleware,
    GatewayReloader,
    reserve_local_names,
)
from dynllm.api.metrics import ChatMetricsMiddleware, MetricsStore
from dynllm.api.realtime import handle_realtime_websocket
from dynllm.api.routes import admin_router, legacy_chat_router, router
from dynllm.core.config import load_config
from dynllm.core.gateway import GatewayError
from dynllm.core.scheduler import IdleScheduler
from dynllm.core.vram_manager import VRAMManager
from dynllm.db.manager import StateManager
from dynllm.installer import check_backends, detect_execution_backends


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=level.upper(),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )


@asynccontextmanager
async def _reload_signals(reloader: GatewayReloader):
    """CLI only. Coalesce SIGHUP while an update is in progress."""
    loop = asyncio.get_running_loop()
    pending = asyncio.Event()

    async def watch():
        while True:
            await pending.wait()
            pending.clear()
            try:
                await reloader.reload()
            except GatewayError as exc:
                logging.getLogger(__name__).error(
                    "Gateway reload rejected (%s)", exc.code
                )

    loop.add_signal_handler(signal.SIGHUP, pending.set)
    task = asyncio.create_task(watch())
    try:
        yield
    finally:
        loop.remove_signal_handler(signal.SIGHUP)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


def _config_file(path: str | None) -> Path:
    if path is None:
        path = os.environ.get("DYNLLM_CONFIG", "config.yaml")
    return Path(path).expanduser().absolute()


def create_app(
    config_path: str | None = None, *, handle_sighup: bool = False
) -> FastAPI:
    """Create and configure the FastAPI application."""
    path = _config_file(config_path)
    settings = load_config(path)
    auth = Gateway(settings, os.environ) if settings.gateway_enabled else None
    _configure_logging(settings.log_level)
    logger = logging.getLogger(__name__)

    logger.info("DynLLM starting – total VRAM budget: %d MB", settings.total_vram_mb)
    logger.info("Enabled backends: %s", [b.value for b in settings.enabled_backends])
    logger.info("Configured models: %s", [m.name for m in settings.models])

    local = not auth or bool(settings.models)
    if local:
        # A startup probe imports PyTorch into the long-lived proxy. Explicit
        # GPU filters initialize their own runtime only while loaded.
        if any(m.target_device == "AUTO" for m in settings.privacy_filters):
            logger.info("Execution backends available: %s", detect_execution_backends())
        check_backends(settings)

    state_manager = StateManager(settings.db_path if local else ":memory:")
    vram_manager = VRAMManager(settings, state_manager)
    scheduler = IdleScheduler(
        vram_manager,
        state_manager,
        idle_timeout=settings.idle_timeout_seconds,
        settings=settings,
    )

    @asynccontextmanager
    async def local_lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        scheduler_task = None
        try:
            await vram_manager.recover_backends()
            # Engines can outlive the proxy: give back any VRAM a previous
            # DynLLM process borrowed from the resident model.
            try:
                await vram_manager.reconcile_leases()
            except Exception as exc:
                logger.error("VRAM loan reconciliation failed: %s", exc)

            for model_name in settings.preload_models:
                model_cfg = settings.model_by_name(model_name)
                if model_cfg is None:
                    logger.warning(
                        "preload_models: model '%s' not found in config, skipping",
                        model_name,
                    )
                    continue
                logger.info(
                    "Preloading model '%s' as requested by config …", model_name
                )
                try:
                    await vram_manager.ensure_loaded(model_cfg)
                    logger.info("Preloaded model '%s' successfully", model_name)
                except Exception as exc:
                    logger.error("Failed to preload model '%s': %s", model_name, exc)

            scheduler_task = asyncio.create_task(scheduler.run())
            logger.info(
                "DynLLM proxy listening on %s:%d",
                settings.server.host,
                settings.server.port,
            )
            yield
        finally:
            if scheduler_task is not None:
                scheduler.stop()
                scheduler_task.cancel()
                try:
                    await scheduler_task
                except asyncio.CancelledError:
                    pass
                except Exception:
                    logger.exception("Idle scheduler failed")

            logger.info("Shutdown: unloading models")
            try:
                await vram_manager.unload_all()
            except Exception as exc:
                logger.warning("Error unloading models on shutdown: %s", exc)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        async def close_gateway():
            await app.state.gateway.close()

        async with AsyncExitStack() as stack:
            if settings.gateway_enabled:
                await app.state.gateway.open()
                stack.push_async_callback(close_gateway)
            elif settings.models:
                await asyncio.to_thread(
                    reserve_local_names,
                    settings.db_path,
                    {m.public_name for m in settings.models},
                    set(),
                )
            if local:
                await stack.enter_async_context(local_lifespan(app))
            if settings.gateway_enabled and handle_sighup and hasattr(signal, "SIGHUP"):
                await stack.enter_async_context(
                    _reload_signals(app.state.gateway_reloader)
                )
            yield

    app = FastAPI(
        title="DynLLM",
        description="Agnostic OpenAI-compatible proxy with dynamic model loading",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.metrics = MetricsStore()
    app.add_middleware(ChatMetricsMiddleware, store=app.state.metrics)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID"],
    )
    if auth:
        app.state.gateway = auth
        app.state.gateway_reloader = GatewayReloader(app.state, path)
        app.add_middleware(GatewayMiddleware)

        @app.exception_handler(GatewayError)
        async def gateway_error(request, exc):
            return error_response(exc)

        @app.exception_handler(RequestValidationError)
        async def invalid_body(request, exc):
            return error_response(
                GatewayError(400, "invalid_request", "Invalid request body.")
            )

        @app.exception_handler(HTTPException)
        async def service_error(request, exc):
            code = {403: "forbidden", 404: "not_found", 503: "local_unavailable"}.get(
                exc.status_code, "request_failed"
            )
            response = error_response(
                GatewayError(exc.status_code, code, "Request failed.")
            )
            if exc.headers and "Retry-After" in exc.headers:
                response.headers["Retry-After"] = exc.headers["Retry-After"]
            return response

        app.include_router(gateway.router)
        app.include_router(router, dependencies=[Depends(gateway.require_local)])
        app.include_router(admin_router, dependencies=[Depends(gateway.require_admin)])
    else:
        app.include_router(legacy_chat_router)
        app.include_router(router)
        app.include_router(admin_router)

    app.add_api_websocket_route("/v1/realtime", handle_realtime_websocket)
    app.state.settings = settings
    app.state.vram_manager = vram_manager
    app.state.state_manager = state_manager

    return app


def run() -> None:
    """CLI entry point: parse args and start the server."""
    parser = argparse.ArgumentParser(description="DynLLM – dynamic model loading proxy")
    parser.add_argument(
        "--config",
        metavar="PATH",
        default=None,
        help="Path to config.yaml (default: $DYNLLM_CONFIG or ./config.yaml)",
    )
    parser.add_argument("--host", default=None, help="Override server host from config")
    parser.add_argument(
        "--port", type=int, default=None, help="Override server port from config"
    )
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="Validate the configuration and gateway credentials without starting workers",
    )
    args = parser.parse_args()

    if args.check_config:
        path = _config_file(args.config)
        if not path.is_file():
            parser.error("Configuration file missing")
        try:
            settings = load_config(path)
            if settings.gateway_enabled:
                Gateway(settings, os.environ)
        except Exception:
            parser.error("Invalid configuration or gateway credentials")
        print("Configuration valid")
        return

    app = create_app(args.config, handle_sighup=True)
    settings = app.state.settings
    uvicorn.run(
        app,
        host=args.host or settings.server.host,
        port=args.port or settings.server.port,
        log_config=None,
    )


if __name__ == "__main__":
    run()
