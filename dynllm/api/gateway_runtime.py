"""Atomic gateway configuration and per-request provider pool lifetimes."""

from __future__ import annotations

import asyncio
import logging
import os
import secrets
import sqlite3
from collections import ChainMap
from collections.abc import Mapping
from contextlib import AsyncExitStack, closing
from dataclasses import dataclass, field
from pathlib import Path

import anyio
import httpx
from dotenv import dotenv_values
from fastapi import Request
from starlette.requests import HTTPConnection

from dynllm.api.remote import Provider
from dynllm.core.config import ModelType, Settings, load_config
from dynllm.core.gateway import ClientView, GatewayError, build_registry

logger = logging.getLogger(__name__)


def reserve_local_names(path: Path, local: set[str], remote: set[str]) -> None:
    """Keep local public IDs reserved across restarts, including cloud-only starts."""
    if str(path) == ":memory:" or (not local and not path.exists()):
        return
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "CREATE TABLE IF NOT EXISTS gateway_local_ids (name TEXT PRIMARY KEY)"
        )
        saved = {row[0] for row in db.execute("SELECT name FROM gateway_local_ids")}
        if remote & saved:
            raise GatewayError(
                409, "local_alias_conflict", "Use a fresh alias for a cloud model."
            )
        db.executemany(
            "INSERT OR IGNORE INTO gateway_local_ids(name) VALUES (?)",
            ((name,) for name in local - saved),
        )
        local.update(saved)


def single_header(request: HTTPConnection, key: str) -> str | None:
    values = request.headers.getlist(key)
    if len(values) > 1:
        raise GatewayError(400, "ambiguous_header", f"Duplicate {key} header.")
    return values[0] if values else None


@dataclass(frozen=True)
class Session:
    view: ClientView
    revision: str
    metrics_id: str
    bindings: dict[str, str]

    def check_revision(self, request: HTTPConnection) -> None:
        revision = single_header(request, "X-DynLLM-Revision")
        if revision is not None and revision != self.revision:
            raise GatewayError(409, "stale_revision", "Refresh the model catalog.")

    def catalog(self):
        data = self.view.catalog(self.revision)
        for model in data["models"]:
            model["target_revision"] = self.bindings[model["id"]]
        return data


@dataclass(frozen=True)
class Identity:
    key: str = field(repr=False)
    scope: str
    session: Session | None = None


class Gateway:
    """One generation. Its credentials, views and pools are published together."""

    def __init__(
        self,
        settings: Settings,
        environ: Mapping[str, str],
        previous: Gateway | None = None,
    ):
        self.settings = settings
        registry = build_registry(settings)
        if settings.gateway_env_file is not None:
            # Keep file credentials out of os.environ and child processes.
            with settings.gateway_env_file.open(encoding="utf-8") as stream:
                values = dotenv_values(stream=stream, interpolate=False)
            environ = ChainMap(environ, values)

        def env(name):
            value = environ.get(name, "")
            if (
                not value
                or not value.isascii()
                or not value.isprintable()
                or " " in value
            ):
                raise ValueError(f"Missing or invalid gateway variable: {name}")
            return value

        self.providers = {
            name: Provider(cfg, env(cfg.base_url_env), env(cfg.api_key_env))
            for name, cfg in settings.providers.items()
        }
        self.chat_identities = {}
        self.local_names = {m.public_name for m in settings.models}
        if previous:
            self.local_names.update(previous.local_names)
        self.remote_names = set()
        for name, cfg in settings.clients.items():
            key = env(cfg.credential_env)
            old = previous.chat_identities.get(name) if previous else None
            owner = (
                old.session.metrics_id
                if old and secrets.compare_digest(key, old.key)
                else secrets.token_hex(16)
            )
            view = registry[name]
            bindings = {}
            for route in view.routes.values():
                if route.provider:
                    self.remote_names.add(route.alias)
                else:
                    self.local_names.add(route.alias)
                prior = old.session.view.routes.get(route.alias) if old else None
                if (
                    prior
                    and prior.target == route.target
                    and prior.wire_model == route.wire_model
                    and prior.provider == route.provider
                    and (
                        not route.provider
                        or self.providers[route.provider].base_url
                        == previous.providers[route.provider].base_url
                    )
                ):
                    bindings[route.alias] = old.session.bindings[route.alias]
                else:
                    bindings[route.alias] = secrets.token_hex(16)
            self.chat_identities[name] = Identity(
                key, "chat", Session(view, secrets.token_hex(16), owner, bindings)
            )
        if self.remote_names & self.local_names:
            raise GatewayError(
                409, "local_alias_conflict", "Use a fresh alias for a cloud model."
            )
        identities = list(self.chat_identities.values())
        if settings.admin_credential_env:
            identities.append(Identity(env(settings.admin_credential_env), "admin"))
        if settings.local_credential_env:
            identities.append(Identity(env(settings.local_credential_env), "local"))
        keys = {identity.key for identity in identities}
        if len(keys) != len(identities) or any(
            p.api_key in keys for p in self.providers.values()
        ):
            raise ValueError(
                "Client, service and provider credentials must be distinct"
            )
        self.identities = tuple(identities)
        self.clients: dict[str, httpx.AsyncClient] = {}
        self._pools = AsyncExitStack()
        self.in_flight = 0

    async def open(self):
        async with AsyncExitStack() as stack:
            self.clients = {
                name: await stack.enter_async_context(provider.client())
                for name, provider in self.providers.items()
            }
            await asyncio.to_thread(
                reserve_local_names,
                self.settings.db_path,
                self.local_names,
                self.remote_names,
            )
            self._pools = stack.pop_all()

    async def close(self):
        with anyio.CancelScope(shield=True):
            try:
                await self._pools.aclose()
            except Exception:
                logger.warning("Failed to close a gateway HTTP pool")

    def authenticate(
        self, request: HTTPConnection, scope: str, *, optional: bool = False
    ) -> Identity | None:
        headers = request.headers.getlist("authorization")
        value = headers[0] if len(headers) == 1 else ""
        scheme, _, key = value.partition(" ")
        return self.authenticate_key(
            key if scheme.lower() == "bearer" else "", scope, optional=optional
        )

    def authenticate_key(
        self, key: str, scope: str, *, optional: bool = False
    ) -> Identity | None:
        """Apply the same credential and scope checks to HTTP and browser sockets."""
        if key and key.isascii():
            for identity in self.identities:
                if secrets.compare_digest(key, identity.key):
                    if identity.scope != scope:
                        raise GatewayError(
                            403, "forbidden", "Operation is not allowed."
                        )
                    return identity
        if optional:
            return None
        raise GatewayError(
            401, "invalid_api_key", "A valid bearer credential is required."
        )


class GatewayMiddleware:
    """Pin one generation through body reads, filtering, streaming and cleanup."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        state = scope["app"].state
        generation = state.gateway
        scope.setdefault("state", {})["gateway"] = generation
        generation.in_flight += 1
        try:
            await self.app(scope, receive, send)
        finally:
            generation.in_flight -= 1
            if generation is not state.gateway and not generation.in_flight:
                await generation.close()


def _static_config(settings: Settings) -> dict:
    # Keep physical workers, scheduler, access mode and server unchanged.
    excluded = {
        key: True
        for key in (
            "providers",
            "remote_models",
            "aliases",
            "clients",
            "gateway_env_file",
            "admin_credential_env",
            "local_credential_env",
            "privacy_filter_model",
            "privacy_timeout_seconds",
        )
    }
    if not settings.legacy_local_api:
        excluded["models"] = {
            i: {"alias", "chat"}
            for i, model in enumerate(settings.models)
            if model.model_type == ModelType.llm
        }
    return settings.model_dump(exclude=excluded)


def _candidate(path: Path, active: Gateway) -> Gateway:
    settings = load_config(path)
    if not settings.gateway_enabled:
        raise ValueError("Missing gateway configuration")
    old = active.settings
    if _static_config(old) != _static_config(settings) or (
        old.legacy_local_api
        and (
            (old.admin_credential_env and not settings.admin_credential_env)
            or (old.local_credential_env and not settings.local_credential_env)
        )
    ):
        raise GatewayError(
            409, "restart_required", "Changes outside the gateway require a restart."
        )
    return Gateway(settings, os.environ, previous=active)


class GatewayReloader:
    def __init__(self, state, path: Path):
        self.state = state
        self.path = path
        self._lock = asyncio.Lock()

    async def reload(self, request: Request | None = None, *, check_only=False):
        async with self._lock:
            previous = self.state.gateway
            # HTTP always requires the current admin key, even in legacy LAN mode.
            if request is not None:
                previous.authenticate(request, "admin")
            try:
                candidate = await asyncio.to_thread(_candidate, self.path, previous)
            except GatewayError:
                raise
            except Exception:
                # YAML and environment errors can contain credentials.
                raise GatewayError(
                    400,
                    "invalid_config",
                    "Invalid gateway configuration or credentials.",
                ) from None
            if check_only:
                return
            try:
                await candidate.open()
            except Exception:
                raise GatewayError(
                    503, "pool_unavailable", "Could not initialize provider pools."
                ) from None

            # No await between publishing the settings and swapping the generation.
            self.state.vram_manager.exclude_worker_env(candidate.settings.gateway_env)
            self.state.settings = candidate.settings
            self.state.gateway = candidate
            logger.info("Gateway configuration reloaded")
            if not previous.in_flight:
                await previous.close()
