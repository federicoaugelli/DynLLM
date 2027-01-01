"""Validate the public chat protocol before any local or remote work."""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from dynllm.core.gateway import ChatRoute, ClientView, GatewayError


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class _Text(_Strict):
    type: Literal["text"]
    text: str


class _ImageURL(_Strict):
    url: str = Field(
        pattern=r"^(?:https://[^\s]+|data:image/(?:png|jpeg|webp|gif);base64,[A-Za-z0-9+/]+=*)$"
    )
    detail: Literal["auto", "low", "high"] | None = None


class _Image(_Strict):
    type: Literal["image_url"]
    image_url: _ImageURL


class _Function(_Strict):
    name: str
    arguments: str


class _Call(_Strict):
    id: str
    type: Literal["function"]
    function: _Function


class _Message(_Strict):
    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: str | list[_Text | _Image] | None = None
    name: str | None = None
    tool_calls: list[_Call] | None = None
    tool_call_id: str | None = None
    reasoning_content: str | None = None
    reasoning: str | None = None
    refusal: str | None = None


class _FunctionName(_Strict):
    name: str = Field(min_length=1)


class _Definition(_FunctionName):
    description: str | None = None
    parameters: dict[str, Any] | None = None
    strict: bool | None = None


class _Tool(_Strict):
    type: Literal["function"]
    function: _Definition


class _Choice(_Strict):
    type: Literal["function"]
    function: _FunctionName


class _Schema(_FunctionName):
    description: str | None = None
    json_schema: dict[str, Any] = Field(alias="schema")
    strict: bool | None = None


class _Format(_Strict):
    type: Literal["text", "json_object", "json_schema"]
    json_schema: _Schema | None = None


class _Usage(_Strict):
    include_usage: bool


class _Chat(_Strict):
    model: str
    messages: list[_Message] = Field(min_length=1)
    stream: bool = False
    stream_options: _Usage | None = None
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, ge=0, le=1)
    max_tokens: int = Field(gt=0)
    stop: str | list[str] | None = None
    frequency_penalty: float | None = Field(default=None, ge=-2, le=2)
    presence_penalty: float | None = Field(default=None, ge=-2, le=2)
    user: str | None = None
    seed: int | None = None
    n: int | None = Field(default=None, ge=1)
    response_format: _Format | None = None
    store: bool | None = None
    tools: list[_Tool] | None = None
    tool_choice: Literal["auto", "none", "required"] | _Choice | None = None
    parallel_tool_calls: bool | None = None
    reasoning_effort: str | None = None
    thinking_budget: int | None = Field(default=None, ge=0)


def _unique(items: list[tuple]) -> dict:
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("Duplicate JSON key")
    return obj


def parse_json(raw: bytes | str) -> Any:
    value = json.loads(raw, object_pairs_hook=_unique)
    # Reject non-finite numbers and unpaired surrogates, including in opaque schemas.
    json.dumps(value, allow_nan=False, ensure_ascii=False).encode()
    return value


def parse_chat_body(raw: bytes) -> dict:
    try:
        body = parse_json(raw)
    except (ValueError, RecursionError):
        raise GatewayError(400, "invalid_json", "Expected unambiguous JSON.") from None
    if not isinstance(body, dict) or not isinstance(body.get("model"), str):
        raise GatewayError(400, "invalid_request", "Expected a model alias.")
    return body


def prepare_chat(view: ClientView, raw: bytes) -> tuple[ChatRoute, dict]:
    body = parse_chat_body(raw)
    route = view.resolve(body["model"])
    return route, prepare_payload(route, body)


def _normalize(route: ChatRoute, body: dict) -> tuple[_Chat, dict, set[str]]:
    """Keep caller overrides separate from server defaults for grant checks."""

    for alternate, key in (
        ("max_completion_tokens", "max_tokens"),
        ("thinking_token_budget", "thinking_budget"),
    ):
        if alternate in body:
            if key in body:
                raise GatewayError(
                    400, "ambiguous_option", f"Specify only one {key} value.", key
                )
            body[key] = body.pop(alternate)

    # Optional nulls mean no user override. Keep assistant content:null intact.
    body = {
        k: v
        for k, v in body.items()
        if v is not None
        or k not in _Chat.model_fields
        or k in ("max_tokens", "model", "messages")
    }
    requested = set(body)
    body = route.defaults.model_dump(exclude_none=True) | body
    body.setdefault("max_tokens", route.max_output_tokens)
    body["model"] = route.wire_model
    try:
        chat = _Chat.model_validate(body)
    except ValidationError as exc:
        key = exc.errors(include_input=False)[0]["loc"][0]
        raise GatewayError(
            400,
            "invalid_request",
            "Unsupported or invalid chat field.",
            key if key in _Chat.model_fields else None,
        ) from None

    return chat, body, requested


def _validate_controls(route: ChatRoute, chat: _Chat, requested: set[str]) -> None:
    if chat.store is True:
        raise GatewayError(
            400, "unsupported_store", "Stored completions are unavailable.", "store"
        )
    if chat.stream:
        route.require("streaming", "stream")
    if "stream_options" in requested:
        route.require("usage", "stream_options")
        if not chat.stream:
            raise GatewayError(
                400,
                "invalid_option",
                "stream_options requires streaming.",
                "stream_options",
            )
    if requested & {"tools", "tool_choice", "parallel_tool_calls"} or any(
        m.role == "tool" or m.tool_calls is not None or m.tool_call_id is not None
        for m in chat.messages
    ):
        route.require("tools")


def _validate_messages(route: ChatRoute, chat: _Chat) -> None:
    for message in chat.messages:
        if message.reasoning is not None or message.reasoning_content is not None:
            if message.role != "assistant" or (
                message.reasoning is not None and message.reasoning_content is not None
            ):
                raise GatewayError(
                    400,
                    "invalid_message",
                    "Expected one assistant reasoning field.",
                    "messages",
                )
            route.require("reasoning_history", "messages")
        if (
            (message.role == "tool") != bool(message.tool_call_id)
            or (message.tool_calls is not None and message.role != "assistant")
            or (message.content is None and not (message.tool_calls or message.refusal))
        ):
            raise GatewayError(
                400,
                "invalid_message",
                "Invalid message content or tool reference.",
                "messages",
            )
        if isinstance(message.content, list) and any(
            isinstance(p, _Image) for p in message.content
        ):
            if message.role != "user":
                raise GatewayError(
                    400, "invalid_message", "Images require a user message.", "messages"
                )
            route.require("images", "messages")


def _validate_format_and_tool_choice(chat: _Chat) -> None:
    if chat.response_format and (
        (chat.response_format.type == "json_schema")
        != (chat.response_format.json_schema is not None)
    ):
        raise GatewayError(
            400,
            "invalid_option",
            "Expected a matching response format.",
            "response_format",
        )
    if isinstance(chat.tool_choice, _Choice) and not any(
        t.function.name == chat.tool_choice.function.name for t in chat.tools or []
    ):
        raise GatewayError(
            400,
            "invalid_option",
            "Tool selection must reference a declared tool.",
            "tool_choice",
        )


# The engine implements only these neutral values. Nulls were already
# dropped, so any explicit parallel_tool_calls setting is unsupported.
_NS_NEUTRAL = {
    "frequency_penalty": 0,
    "presence_penalty": 0,
    "parallel_tool_calls": None,
    "tool_choice": "auto",
    "n": 1,
}


def _adapt_neutronstar(body: dict) -> None:
    for key, neutral in _NS_NEUTRAL.items():
        if key in body and body.pop(key) != neutral:
            raise GatewayError(
                400, "unsupported_option", "Option unavailable on this target.", key
            )


def _apply_limits(
    route: ChatRoute, chat: _Chat, body: dict, requested: set[str]
) -> None:
    if "reasoning_effort" in requested:
        route.require("reasoning", "reasoning_effort")
        if chat.reasoning_effort not in route.supported_efforts:
            raise GatewayError(
                400,
                "invalid_option",
                "Unsupported reasoning_effort.",
                "reasoning_effort",
            )
        if chat.reasoning_effort not in route.reasoning_efforts:
            raise GatewayError(
                403, "capability_denied", "Reasoning level denied.", "reasoning_effort"
            )
    if "thinking_budget" in requested:
        route.require("thinking_budget")
    if "thinking_budget" in body:
        if (
            chat.thinking_budget is None
            or chat.thinking_budget > route.max_thinking_tokens
        ):
            raise GatewayError(
                400, "invalid_option", "Invalid thinking budget.", "thinking_budget"
            )
        body["thinking_token_budget"] = body.pop("thinking_budget")
    if chat.max_tokens > route.max_output_tokens:
        raise GatewayError(
            400,
            "output_limit",
            f"Output limit is {route.max_output_tokens} tokens.",
            "max_tokens",
        )
    if route.output_field != "max_tokens":
        body[route.output_field] = body.pop("max_tokens")


def prepare_payload(route: ChatRoute, body: dict) -> dict:
    """Validate the request and translate only the options the target needs."""
    chat, body, requested = _normalize(route, body)
    _validate_controls(route, chat, requested)
    _validate_messages(route, chat)
    _validate_format_and_tool_choice(chat)
    if route.omit_store:
        body.pop("store", None)
    if route.neutronstar:
        _adapt_neutronstar(body)
    _apply_limits(route, chat, body, requested)
    return body
