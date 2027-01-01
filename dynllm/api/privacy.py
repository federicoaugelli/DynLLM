"""Fail-closed masking for text chat before choosing an executor."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import HTTPException

from dynllm.api.lifecycle import acquire_model, finish_request
from dynllm.backends.privacy_filter import PrivacyFilterBackend
from dynllm.core.chat import parse_json
from dynllm.core.config import ModelConfig, Settings
from dynllm.core.gateway import GatewayError
from dynllm.core.pseudonyms import Pseudonyms
from dynllm.core.vram_manager import VRAMManager
from dynllm.db.manager import StateManager


def _unsupported():
    return GatewayError(
        400, "privacy_unsupported", "Cannot safely filter this payload."
    )


def _tool_result(text: str):
    """Only fall back to prose when the prefix is unambiguously non-JSON."""
    stripped = text.strip()
    if not stripped.startswith(("{", "[", '"')):
        return None
    try:
        return parse_json(stripped)
    except json.JSONDecodeError:
        # A log tag or diff is ordinary text. Broken JSON, including escaped
        # strings that a text detector would miss, must never pass through.
        if re.match(
            r"^\[(?:[A-Za-z_][\w .:/-]*|[+!-])\]|^\{[A-Za-z_][\w .-]*\}", stripped
        ) and not re.search(r"\\u[0-9a-fA-F]{4}", stripped):
            return None
        raise _unsupported() from None
    except (ValueError, RecursionError):
        raise _unsupported() from None


async def _mask_body(
    body: dict, backend: PrivacyFilterBackend, substitutions: Pseudonyms | None
) -> None:
    async def mask(text: str):
        if not text:
            return text
        result = await backend.filter_text(text, require_complete=True)
        masked = result["masked_text"]
        if not isinstance(masked, str):
            raise RuntimeError("Incomplete masking")
        if substitutions is not None:
            spans = result["spans"]
            if not isinstance(spans, list) or (not spans and masked != text):
                raise RuntimeError("Incomplete classification")
            return substitutions.mask(text, spans)
        return masked

    async def values(obj):
        if isinstance(obj, str):
            return await mask(obj)
        if isinstance(obj, list):
            return [await values(v) for v in obj]
        if isinstance(obj, dict):
            return {k: await values(v) for k, v in obj.items()}
        return obj

    async def content_text(text: str, role: str):
        if role == "tool" and (obj := _tool_result(text)) is not None:
            # Parse escaped strings before classifying a structured tool result.
            filtered = await values(obj)
            return text if obj == filtered else json.dumps(filtered, ensure_ascii=False)
        return await mask(text)

    async def schema(obj):
        if not isinstance(obj, dict):
            raise _unsupported()
        for key, value in obj.items():
            if key in ("title", "description") and isinstance(value, str):
                obj[key] = await mask(value)
            elif key == "properties" and isinstance(value, dict):
                for child in value.values():
                    await schema(child)
            elif key == "items":
                await schema(value)
            elif key in ("anyOf", "allOf", "oneOf") and isinstance(value, list):
                for child in value:
                    await schema(child)
            elif key in (
                "minimum",
                "maximum",
                "minItems",
                "maxItems",
                "minLength",
                "maxLength",
            ) and type(value) in (int, float):
                continue
            elif key in ("enum", "const") and not isinstance(value, dict):
                # Changing an enum would break function argument validation.
                if await values(value) != value:
                    raise _unsupported()
            elif key == "type" and value in (
                "object",
                "array",
                "string",
                "integer",
                "number",
                "boolean",
                "null",
            ):
                continue
            elif (
                key == "required"
                and isinstance(value, list)
                and all(
                    isinstance(k, str) and k in obj.get("properties", {}) for k in value
                )
            ):
                continue
            elif key == "additionalProperties" and isinstance(value, bool):
                continue
            else:
                raise _unsupported()

    # Function names, schema property names, argument keys and IDs are structural.
    for tool in body.get("tools") or []:
        function = tool["function"]
        if function.keys() - {"name", "description", "parameters", "strict"}:
            raise _unsupported()
        if not isinstance(function.get("name"), str) or not isinstance(
            function.get("strict", False), bool
        ):
            raise _unsupported()
        if "description" in function:
            if not isinstance(function["description"], str):
                raise _unsupported()
            function["description"] = await mask(function["description"])
        if "parameters" in function:
            await schema(function["parameters"])
    choice = body.get("tool_choice")
    if isinstance(choice, dict):
        if choice["function"].keys() != {"name"} or not isinstance(
            choice["function"]["name"], str
        ):
            raise _unsupported()
    if body.get("response_format") not in (
        None,
        {"type": "text"},
        {"type": "json_object"},
    ):
        raise _unsupported()
    for key in ("user", "stop"):
        if key in body:
            body[key] = await values(body[key])
    for message in body["messages"]:
        content = message.get("content")
        if isinstance(content, list):
            for part in content:
                if part["type"] != "text":
                    raise _unsupported()
                part["text"] = await content_text(part["text"], message["role"])
        elif isinstance(content, str):
            message["content"] = await content_text(content, message["role"])
        for key in ("reasoning_content", "reasoning", "refusal"):
            if message.get(key) is not None:
                message[key] = await mask(message[key])
        for call in message.get("tool_calls") or []:
            function = call["function"]
            try:
                args = parse_json(function["arguments"])
            except (ValueError, RecursionError):
                raise _unsupported() from None
            if not isinstance(args, dict):
                raise _unsupported()
            filtered = await values(args)
            if args != filtered:
                function["arguments"] = json.dumps(filtered, ensure_ascii=False)


@asynccontextmanager
async def privacy_filter(
    model: ModelConfig, settings: Settings, vram: VRAMManager, state: StateManager
) -> AsyncIterator[PrivacyFilterBackend]:
    """Bound acquisition and classification together, including guardrail calls."""
    async with asyncio.timeout(settings.privacy_timeout_seconds):
        await acquire_model(model, vram)
        try:
            backend = vram.get_instance(model.name)
            if not isinstance(backend, PrivacyFilterBackend):
                raise HTTPException(503, "Privacy filter backend unavailable.")
            yield backend
        finally:
            await finish_request(model.name, state, vram)


async def filter_chat(
    body: dict,
    settings: Settings,
    vram: VRAMManager,
    state: StateManager,
    *,
    reversible: bool = False,
) -> Pseudonyms | None:
    model = settings.privacy_backend
    unavailable = GatewayError(
        503, "privacy_unavailable", "Privacy filter unavailable."
    )
    if model is None:
        raise unavailable
    substitutions = (
        Pseudonyms(
            json_output=(body.get("response_format") or {}).get("type") == "json_object"
        )
        if reversible
        else None
    )
    try:
        async with privacy_filter(model, settings, vram, state) as backend:
            await _mask_body(body, backend, substitutions)
    except GatewayError:
        raise
    except Exception:
        raise unavailable from None
    return substitutions
