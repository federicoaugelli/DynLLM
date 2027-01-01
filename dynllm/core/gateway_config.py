"""Public chat configuration. Credentials are environment variable names only."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Name = Annotated[str, Field(pattern=r"^\S+$")]
EnvName = Annotated[str, Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")]
Tokens = Annotated[int, Field(strict=True, gt=0)]
Seconds = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Capability = Literal[
    "chat",
    "streaming",
    "tools",
    "reasoning",
    "reasoning_history",
    "usage",
    "thinking_budget",
    "images",
    "realtime",
]
STANDARD = frozenset(
    {"chat", "streaming", "tools", "reasoning", "reasoning_history", "usage", "images"}
)
Privacy = Literal["auto", "optional", "enabled", "required"]


class GatewayConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class ProviderConfig(GatewayConfig):
    type: Literal["openai_compatible"]
    base_url_env: EnvName
    api_key_env: EnvName
    connect_timeout: Seconds = 10
    read_timeout: Seconds = 120
    write_timeout: Seconds = 30
    pool_timeout: Seconds = 5
    max_connections: Tokens = 32


class Defaults(GatewayConfig):
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, ge=0, le=1)
    max_tokens: Tokens | None = None
    reasoning_effort: Name | None = None
    thinking_budget: int | None = Field(default=None, ge=0, strict=True)


class Limits(GatewayConfig):
    context_window: Tokens | None = None
    max_output_tokens: Tokens | None = None
    max_thinking_tokens: Tokens | None = None
    privacy: Privacy = "auto"

    @model_validator(mode="after")
    def check_limits(self):
        if self.context_window and self.max_output_tokens:
            if self.max_output_tokens > self.context_window:
                raise ValueError("max_output_tokens exceeds context_window")
        return self


class ChatTarget(Limits):
    allow: frozenset[Capability] = frozenset({"chat", "streaming"})
    defaults: Defaults = Defaults()
    reasoning_efforts: tuple[Name, ...] = ()
    store_false: Literal["forward", "omit"] = "forward"
    interactive: bool = True


class RemoteModelConfig(ChatTarget):
    name: Name
    alias: Name | None = None
    provider: Name
    upstream_model: Name | None = None
    operation: Literal["chat"] = "chat"
    context_window: Tokens
    max_output_tokens: Tokens
    # Some providers accept only the newer spelling.
    output_token_field: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"

    @property
    def public_name(self) -> str:
        return self.alias or self.name


class AliasConfig(Limits):
    target: Name
    reasoning_efforts: frozenset[Name] | None = None
    allow: frozenset[Capability] = STANDARD
    defaults: Defaults = Defaults()


class ClientConfig(Limits):
    credential_env: EnvName
    reasoning_efforts: frozenset[Name] | None = None
    aliases: frozenset[Name]
    allow: frozenset[Capability]
