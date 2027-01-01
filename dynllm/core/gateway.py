"""Pure chat routing. A client sees and can resolve exactly the same profiles."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from dynllm.core.config import (
    NEUTRONSTAR_BACKENDS,
    BackendType,
    ModelConfig,
    ModelType,
    Settings,
)
from dynllm.core.gateway_config import (
    AliasConfig,
    ChatTarget,
    ClientConfig,
    Defaults,
    RemoteModelConfig,
)


class GatewayError(Exception):
    def __init__(self, status: int, code: str, message: str, param: str | None = None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.param = param


@dataclass(frozen=True)
class ChatRoute:
    alias: str
    target: str
    provider: str | None
    wire_model: str
    output_field: str
    context_window: int
    max_output_tokens: int
    allow: frozenset[str]
    reasoning_efforts: tuple[str, ...]
    max_thinking_tokens: int | None
    defaults: Defaults
    privacy: str
    privacy_available: bool
    supported_efforts: tuple[str, ...]
    omit_store: bool
    interactive: bool
    neutronstar: bool

    def metadata(self) -> dict:
        capabilities = {
            key: key in self.allow
            for key in ("streaming", "tools", "usage", "reasoning_history")
        }
        capabilities["privacy_filter"] = self.privacy_available
        defaults = self.defaults.model_dump(exclude_none=True)
        controls = {}
        if "reasoning" in self.allow:
            capabilities["reasoning_efforts"] = self.reasoning_efforts
            controls["reasoning_effort"] = {
                "type": "enum",
                "values": self.reasoning_efforts,
            }
        if (
            defaults.get("reasoning_effort") not in self.reasoning_efforts
            or "reasoning" not in self.allow
        ):
            defaults.pop("reasoning_effort", None)
        if "realtime" in self.allow:
            capabilities["realtime"] = True
        if "thinking_budget" in self.allow:
            capabilities["thinking_budget"] = {
                "min": 0,
                "max": self.max_thinking_tokens,
            }
            controls["thinking_budget"] = {
                "type": "integer",
                "unit": "tokens",
                **capabilities["thinking_budget"],
            }
        else:
            defaults.pop("thinking_budget", None)
        for key, control in controls.items():
            if key in defaults:
                control["default"] = defaults[key]
        return {
            "id": self.alias,
            "name": self.alias,
            "operation": "chat",
            "location": "remote" if self.provider else "local",
            "api": "openai-completions",
            "input": ["text", "image"] if "images" in self.allow else ["text"],
            "interactive": self.interactive,
            "context_window": self.context_window,
            "max_output_tokens": self.max_output_tokens,
            "capabilities": capabilities,
            "controls": controls,
            "defaults": defaults,
            "privacy": self.privacy,
        }

    def require(self, capability: str, param: str | None = None) -> None:
        if capability not in self.allow:
            raise GatewayError(
                403,
                "capability_denied",
                f"{capability} is not allowed.",
                param or capability,
            )

    def filter_required(self, header: str | None) -> bool:
        if header not in (None, "on", "off"):
            raise GatewayError(400, "invalid_privacy", "Expected privacy on or off.")
        if header == "off" and self.privacy == "required":
            raise GatewayError(
                403, "privacy_required", "Privacy filtering is required."
            )
        return header == "on" or (header is None and self.privacy != "optional")


@dataclass(frozen=True)
class ClientView:
    routes: Mapping[str, ChatRoute]

    def resolve(self, alias: str) -> ChatRoute:
        if alias not in self.routes:
            raise GatewayError(
                404, "model_not_found", "Model is not available.", "model"
            )
        return self.routes[alias]

    def catalog(self, revision: str) -> dict:
        return {
            "schema_version": 1,
            "revision": revision,
            "models": [route.metadata() for route in self.routes.values()],
        }


def _minimum(*values: int | None) -> int | None:
    return min((v for v in values if v is not None), default=None)


def _profile(
    name: str,
    alias: AliasConfig,
    target: ModelConfig | RemoteModelConfig,
    client: ClientConfig | None = None,
    *,
    privacy_available: bool = False,
) -> ChatRoute:
    remote = isinstance(target, RemoteModelConfig)
    options: ChatTarget = target if remote else target.chat
    physical_window = None
    if not remote:
        if target.backend == BackendType.llamacpp:
            physical_window = target.context_size
        elif target.backend in NEUTRONSTAR_BACKENDS:
            physical_window = target.ns_max_seq or 16384

    profiles = (options, alias, client) if client else (options, alias)
    window = _minimum(physical_window, *(p.context_window for p in profiles))
    maximum = _minimum(*(p.max_output_tokens for p in profiles))
    if not window or window < 1 or not maximum:
        raise ValueError(f"{name}: configure context_window and max_output_tokens")
    maximum = min(maximum, window)
    thinking = _minimum(*(p.max_thinking_tokens for p in profiles))
    allowed = options.allow.intersection(*(p.allow for p in profiles[1:]))
    efforts = tuple(
        effort
        for effort in options.reasoning_efforts
        if all(
            p.reasoning_efforts is None or effort in p.reasoning_efforts
            for p in profiles[1:]
        )
    )
    if not efforts:
        allowed = allowed - {"reasoning"}
    if alias.reasoning_efforts is not None and alias.reasoning_efforts.difference(
        options.reasoning_efforts
    ):
        raise ValueError(f"{name}: unsupported alias reasoning_efforts")
    if "chat" not in allowed:
        raise ValueError(f"{name}: chat must be enabled for each assigned alias")

    defaults = Defaults.model_validate(
        options.defaults.model_dump(exclude_none=True)
        | alias.defaults.model_dump(exclude_none=True)
    )
    if defaults.max_tokens and defaults.max_tokens > maximum:
        raise ValueError(f"{name}: default max_tokens exceeds output limit")
    if defaults.reasoning_effort is not None and (
        "reasoning" not in options.allow
        or defaults.reasoning_effort not in options.reasoning_efforts
    ):
        raise ValueError(f"{name}: unsupported default reasoning_effort")
    if defaults.thinking_budget is not None and (
        "thinking_budget" not in options.allow
        or thinking is None
        or defaults.thinking_budget > thinking
    ):
        raise ValueError(f"{name}: unsupported default thinking_budget")

    policies = {p.privacy for p in profiles}
    privacy = next(
        (p for p in ("required", "enabled", "optional") if p in policies),
        "enabled" if remote and privacy_available else "optional",
    )
    return ChatRoute(
        alias=name,
        target=target.name,
        provider=target.provider if remote else None,
        wire_model=(target.upstream_model or target.name) if remote else target.name,
        output_field=target.output_token_field if remote else "max_tokens",
        context_window=window,
        max_output_tokens=maximum,
        allow=allowed,
        reasoning_efforts=efforts,
        supported_efforts=options.reasoning_efforts,
        omit_store=options.store_false == "omit",
        interactive=options.interactive,
        neutronstar=not remote and target.backend in NEUTRONSTAR_BACKENDS,
        max_thinking_tokens=thinking,
        defaults=defaults,
        privacy=privacy,
        privacy_available=privacy_available,
    )


def _validate_target(
    name: str, target: ModelConfig | RemoteModelConfig, settings: Settings
) -> None:
    """Check engine capabilities before narrowing them for each client."""
    if isinstance(target, ModelConfig):
        if (
            target.model_type != ModelType.llm
            or target.backend not in settings.enabled_backends
        ):
            raise ValueError(f"{name}: expected an enabled local chat model")
        options = target.chat
        if "images" in options.allow and target.backend not in (
            BackendType.openvino,
            BackendType.llamacpp,
        ):
            raise ValueError(f"{name}: backend does not support image input")
    else:
        options = target
    if "realtime" in options.allow and (
        not isinstance(target, ModelConfig) or target.backend != BackendType.ns_omni
    ):
        raise ValueError(f"{name}: realtime requires backend=ns_omni")
    if "thinking_budget" in options.allow and (
        not isinstance(target, ModelConfig)
        or target.backend not in NEUTRONSTAR_BACKENDS
        or options.max_thinking_tokens is None
    ):
        raise ValueError(
            f"{name}: thinking_budget needs NeutronStar and max_thinking_tokens"
        )
    if "reasoning" in options.allow and not options.reasoning_efforts:
        raise ValueError(f"{name}: declare verified reasoning_efforts")


def _public_aliases(
    settings: Settings, targets: dict[str, ModelConfig | RemoteModelConfig]
) -> dict[str, AliasConfig]:
    """Combine inline names and explicit profiles without exposing hidden targets."""
    granted = {name for client in settings.clients.values() for name in client.aliases}
    if settings.legacy_local_api:
        # A local worker must never have both public and restricted routes.
        if any(
            settings.model_by_name(a.target) for a in settings.aliases.values()
        ) or any(m.public_name in granted for m in settings.models):
            raise ValueError("legacy_local_api only supports remote gateway profiles")
        default_chat = ChatTarget()
        if any(m.chat != default_chat for m in settings.models):
            raise ValueError("Local chat policies require disabling legacy_local_api")
    for model in settings.remote_models:
        if model.provider not in settings.providers:
            raise ValueError(f"Unknown provider for {model.name}")
    if targets.keys() & settings.aliases.keys():
        raise ValueError("Alias collides with a physical target")

    # Existing multi-profile mappings (e.g. mini/base) replace the implicit
    # name. Never add a second route to a model under its hidden name.
    aliases = dict(settings.aliases)
    profiled = {alias.target for alias in aliases.values()}
    for model in targets.values():
        if model.name in profiled:
            if model.alias:
                raise ValueError("Use either a model alias or top-level profiles")
            continue
        if model.public_name in settings.aliases:
            raise ValueError("Model alias collides with a top-level alias")
        # Existing local configurations can include unlisted models without
        # chat limits, including audio, OCR and other non-chat services.
        if isinstance(model, ModelConfig) and model.public_name not in granted:
            continue
        aliases[model.public_name] = AliasConfig(target=model.name)

    if set(settings.preload_models) & (
        set(settings.aliases)
        | {m.name for m in settings.remote_models}
        | {m.alias for m in settings.models if m.alias and m.alias != m.name}
    ):
        raise ValueError("Only physical local models can be preloaded")

    return aliases


def build_registry(settings: Settings) -> Mapping[str, ClientView]:
    """Compile and validate once, with no I/O, credentials or runtime model state."""
    if not settings.clients:
        raise ValueError("Gateway requires clients")
    targets = {m.name: m for m in [*settings.models, *settings.remote_models]}
    aliases = _public_aliases(settings, targets)
    privacy_available = settings.privacy_backend is not None
    if settings.privacy_filter_model and not privacy_available:
        raise ValueError("privacy_filter_model must select an enabled privacy_filter")
    if settings.remote_models and settings.privacy_filters and not privacy_available:
        raise ValueError(
            "Cloud privacy policy is ambiguous. Select a privacy_filter_model."
        )

    for name, alias in aliases.items():
        target = targets.get(alias.target)
        if target is None:
            raise ValueError(f"{name}: alias must point directly to a known target")
        _validate_target(name, target, settings)
        _profile(name, alias, target)

    views = {}
    for identity, client in settings.clients.items():
        if client.aliases - aliases.keys():
            raise ValueError(f"{identity}: unknown public model name")
        routes = {}
        for name, alias in aliases.items():
            if name not in client.aliases:
                continue
            route = _profile(
                name,
                alias,
                targets[alias.target],
                client,
                privacy_available=privacy_available,
            )
            if route.privacy != "optional" and not privacy_available:
                raise ValueError(
                    f"{name}: privacy policy needs one enabled privacy_filter or an explicit privacy_filter_model"
                )
            routes[name] = route
        views[identity] = ClientView(MappingProxyType(routes))
    return MappingProxyType(views)
