"""One chat turn's reversible text replacements. Never shared or serialized."""

from __future__ import annotations

import json
import re
import secrets

_TOKEN = re.compile(r"\[PII_[0-9a-f]{16}\]")
_PREFIX = re.compile(r"\[PII_[0-9a-f]{0,16}")


class Pseudonyms:
    def __init__(self, *, json_output: bool = False):
        self._forward: dict[str, str] = {}
        self._reverse: dict[str, str] = {}
        self._pending: dict[int, str] = {}
        self._json_output = json_output

    def clear(self) -> None:
        self._forward.clear()
        self._reverse.clear()
        self._pending.clear()

    def _token(self, original: str) -> str:
        if original not in self._forward:
            token = f"[PII_{secrets.token_hex(8)}]"
            self._forward[original] = token
            self._reverse[token] = original
        return self._forward[original]

    def mask(self, text: str, spans: list[dict]) -> str:
        # The classifier can split a single BIOES entity into adjacent
        # regions and include the space before the first token.
        merged = []
        for span in sorted(spans, key=lambda span: span["start"]):
            start, end = span["start"], span["end"]
            group = span["entity_group"]
            if (
                type(start) is not int
                or type(end) is not int
                or not 0 <= start < end <= len(text)
            ):
                raise ValueError("Invalid classification offsets")
            if merged:
                left, right, previous = merged[-1]
                if start < right or (start == right and group == previous):
                    merged.pop()
                    start, end = left, max(right, end)
                    if previous == "secret":
                        group = previous
            merged.append((start, end, group))

        pos = 0
        parts = []
        for start, end, group in merged:
            fragment = text[start:end]
            original = fragment.strip()
            if not original:
                continue
            start += len(fragment) - len(fragment.lstrip())
            parts.append(text[pos:start])
            parts.append("[REDACTED]" if group == "secret" else self._token(original))
            pos = start + len(original)
        parts.append(text[pos:])
        return "".join(parts)

    def _replace(self, match: re.Match) -> str:
        token = match.group()
        value = self._reverse.get(token)
        if value is None:
            return token
        if self._json_output:
            return json.dumps(value, ensure_ascii=False)[1:-1]
        return value

    def _delta(self, index: int, text: str, final: bool) -> str:
        text = self._pending.pop(index, "") + text
        # Hold only a potential token suffix. Never delay a whole response
        # or join fragments belonging to different choices.
        if not final:
            start = text.rfind("[", -21)
            if start != -1:
                tail = text[start:]
                if "[PII_".startswith(tail) or _PREFIX.fullmatch(tail):
                    self._pending[index] = tail
                    text = text[:start]
        return _TOKEN.sub(self._replace, text)

    def restore(self, event: dict) -> None:
        """Restore exact matches in visible assistant text only."""
        if not self._reverse or event.get("error"):
            return
        choices = event.get("choices") or []
        if not isinstance(choices, list):
            raise ValueError("Invalid chat choices")
        for position, choice in enumerate(choices):
            if not isinstance(choice, dict):
                raise ValueError("Invalid chat choice")
            index = choice.get("index", position)
            if type(index) is not int:
                raise ValueError("Invalid choice index")
            if "message" in choice:
                message = choice["message"]
                if isinstance(message, dict) and isinstance(
                    message.get("content"), str
                ):
                    message["content"] = _TOKEN.sub(self._replace, message["content"])
            elif isinstance(choice.get("delta"), dict):
                delta = choice["delta"]
                final = bool(choice.get("finish_reason"))
                if isinstance(delta.get("content"), str) or (
                    final and index in self._pending and delta.get("content") is None
                ):
                    delta["content"] = self._delta(
                        index, delta.get("content") or "", final
                    )

    def flush(self) -> list[dict]:
        """Pass incomplete/unrecognized token prefixes through unchanged at EOF."""
        chunks = [
            {"index": index, "delta": {"content": text}, "finish_reason": None}
            for index, text in self._pending.items()
        ]
        self._pending.clear()
        return chunks
