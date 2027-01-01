"""OpenAI Realtime API (Beta & GA) protocol bridge over ``ns-omni`` full-duplex slots.

Translates standard OpenAI Realtime WebSocket events (``session.update``,
``input_audio_buffer.append``, ``input_audio_buffer.commit``,
``input_audio_buffer.clear``, ``conversation.item.create``, ``response.create``,
``response.cancel``) to and from ``ns-omni``'s native 1-second TDM slot protocol
(``session.start``, ``input.slot``, ``input.barge_in``, ``input.tool_response``,
``slot.output``).

Audio format alignment:
- Output from ``ns-omni`` (HiFT) is already 24 kHz mono PCM16 LE, matching
  OpenAI Realtime's native ``pcm16`` output format with zero resampling.
- Input chunks from ``input_audio_buffer.append`` (default 24 kHz mono PCM16 LE)
  are buffered into 1.0-second windows (48,000 bytes @ 24 kHz) and forwarded to
  ``ns-omni`` with ``sample_rate: 24000`` (which ``ns-omni`` resamples to 16 kHz
  internally via sinc interpolation).
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import secrets
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from time import monotonic
from typing import Any

import anyio
from fastapi import WebSocket, WebSocketDisconnect
from websockets.exceptions import ConnectionClosed

logger = logging.getLogger(__name__)

_TOUCH_INTERVAL_SECONDS = 15.0
_MAX_AUDIO_BUFFER_BYTES = 16 * 1024 * 1024  # cap at ~3 min of 24 kHz PCM16
_MAX_CONTINUE_SLOTS = 8
_THINK_TAG_RE = re.compile(r"</?think>")
_INTERRUPTING_EVENTS = frozenset(
    {
        "__slot__",
        "response.cancel",
        "disconnect",
        "session.update",
        "input_audio_buffer.commit",
    }
)


def _id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(8)}"


def _clean_spoken_text(text: str) -> str:
    return _THINK_TAG_RE.sub("", text) if "<" in text else text


def _normalize_tools(raw_tools: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_tools, list):
        return []
    out: list[dict[str, Any]] = []
    for item in raw_tools:
        if not isinstance(item, dict):
            continue
        fn = (
            item["function"]
            if item.get("type") == "function" and isinstance(item.get("function"), dict)
            else item
        )
        name = fn.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        entry: dict[str, Any] = {"type": "function", "name": name.strip()}
        if isinstance(fn.get("description"), str):
            entry["description"] = fn["description"]
        if isinstance(fn.get("parameters"), dict):
            entry["parameters"] = fn["parameters"]
        out.append(entry)
    return out


class TouchThrottle:
    """Rate-limit state ``touch()`` calls during long-lived WebSocket sessions."""

    def __init__(
        self,
        state: Any,
        model_name: str,
        interval: float = _TOUCH_INTERVAL_SECONDS,
    ) -> None:
        self._state = state
        self._model_name = model_name
        self._interval = interval
        self._last_touch = monotonic()

    async def maybe_touch(self) -> None:
        now = monotonic()
        if now - self._last_touch >= self._interval:
            self._last_touch = now
            await self._state.touch(self._model_name)


async def run_duplex(
    client: WebSocket,
    first: Coroutine[Any, Any, None],
    second: Coroutine[Any, Any, None],
    *,
    on_complete: Callable[[], None] | None = None,
) -> None:
    """Run two bidirectional WebSocket tasks, tearing both down on first exit."""
    t1 = asyncio.create_task(first)
    t2 = asyncio.create_task(second)
    done, pending = await asyncio.wait({t1, t2}, return_when=asyncio.FIRST_COMPLETED)
    if on_complete is not None:
        on_complete()
    for task in pending:
        task.cancel()
    with anyio.CancelScope(shield=True):
        await asyncio.gather(*done, *pending, return_exceptions=True)
    try:
        await client.close(code=1000)
    except Exception:
        pass


@dataclass
class _ActiveResponse:
    id: str
    audio_mode: bool
    msg_item_id: str | None = None
    msg_output_index: int | None = None
    transcript: list[str] = field(default_factory=list)
    output_items: list[dict[str, Any]] = field(default_factory=list)
    tokens: int = 0


class OpenAIRealtimeBridge:
    """Bidirectional OpenAI Realtime <-> ``ns-omni`` session translator."""

    def __init__(
        self,
        client: WebSocket,
        upstream: Any,
        *,
        model_name: str,
        public_alias: str,
        state: Any,
        beta: bool = False,
    ) -> None:
        self._client = client
        self._upstream = upstream
        self._alias = public_alias
        self._beta = beta
        self._touch = TouchThrottle(state, model_name)

        self._session_id = _id("sess")
        self._conv_id = _id("conv")
        self._instructions = ""
        self._tools: list[dict[str, Any]] = []
        self._tool_choice: Any = "auto"
        self._generate_audio = True
        self._input_sr = 24000
        self._turn_detection_enabled = True
        self._turn_create_response = True
        self._speak_threshold: float | None = None
        self._max_output_tokens: int | None = None
        self._max_speak_tokens: int | None = None
        self._session_started = False

        self._audio_buf = bytearray()
        self._pending_video: dict[str, Any] | None = None
        self._pending_text: list[str] = []
        self._pending_tool_responses: list[tuple[str, str]] = []
        self._just_answered_tool_call = False
        self._resp: _ActiveResponse | None = None

        self._queue: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue()
        self._closed = False

    # ------------------------------------------------------------------
    # Event naming & session description (OpenAI Realtime Beta vs GA)
    # ------------------------------------------------------------------

    def _ev(self, suffix: str) -> str:
        prefix = "response." if self._beta else "response.output_"
        return prefix + suffix

    @property
    def _slot_bytes(self) -> int:
        # 1.0 second of mono PCM16 LE (2 bytes/sample)
        return self._input_sr * 2

    def _session_payload(self) -> dict[str, Any]:
        modalities = ["text", "audio"] if self._generate_audio else ["text"]
        turn_det = (
            {
                "type": "server_vad",
                "create_response": self._turn_create_response,
                "interrupt_response": True,
            }
            if self._turn_detection_enabled
            else None
        )
        max_out: int | str = self._max_output_tokens or "inf"
        common = {
            "id": self._session_id,
            "object": "realtime.session",
            "model": self._alias,
            "instructions": self._instructions,
            "tools": self._tools,
            "tool_choice": self._tool_choice,
        }
        if self._beta:
            return {
                **common,
                "modalities": modalities,
                "voice": "default",
                "input_audio_format": "pcm16",
                "output_audio_format": "pcm16",
                "turn_detection": turn_det,
                "max_response_output_tokens": max_out,
            }
        return {
            **common,
            "type": "realtime",
            "output_modalities": modalities,
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": self._input_sr},
                    "turn_detection": turn_det,
                },
                "output": {
                    "format": {"type": "audio/pcm", "rate": 24000},
                    "voice": "default",
                },
            },
            "max_output_tokens": max_out,
        }

    # ------------------------------------------------------------------
    # Transport helpers
    # ------------------------------------------------------------------

    async def _send_client(self, event: dict[str, Any]) -> None:
        if self._closed:
            return
        payload = {"event_id": _id("evt"), **event}
        await self._client.send_text(json.dumps(payload, separators=(",", ":")))

    async def _send_content_event(
        self,
        ev_type: str,
        resp_id: str,
        item_id: str,
        output_index: int,
        **extra: Any,
    ) -> None:
        await self._send_client(
            {
                "type": ev_type,
                "response_id": resp_id,
                "item_id": item_id,
                "output_index": output_index,
                "content_index": 0,
                **extra,
            }
        )

    async def _send_error(
        self, code: str, message: str, *, err_type: str = "invalid_request_error"
    ) -> None:
        await self._send_client(
            {
                "type": "error",
                "error": {"type": err_type, "code": code, "message": message},
            }
        )

    async def _upstream_rpc(self, msg: dict[str, Any]) -> dict[str, Any]:
        await self._upstream.send(json.dumps(msg, separators=(",", ":")))
        raw = await self._upstream.recv()
        return (
            {"type": "binary", "data": raw}
            if isinstance(raw, bytes)
            else json.loads(raw)
        )

    async def _call_upstream(
        self, msg: dict[str, Any], fallback_error: str
    ) -> dict[str, Any] | None:
        rep = await self._upstream_rpc(msg)
        if rep.get("type") == "error":
            await self._send_error(
                "upstream_error",
                str(rep.get("message", fallback_error)),
                err_type="server_error",
            )
            return None
        return rep

    def _take_pending_video(self) -> dict[str, Any] | None:
        video, self._pending_video = self._pending_video, None
        return video

    def _clear_audio(self) -> None:
        self._audio_buf.clear()
        kept: list[tuple[str, dict[str, Any]]] = []
        while not self._queue.empty():
            try:
                item = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if item[0] != "__slot__":
                kept.append(item)
        for item in kept:
            self._queue.put_nowait(item)

    def _mark_closed(self) -> None:
        self._closed = True

    # ------------------------------------------------------------------
    # Main lifecycle
    # ------------------------------------------------------------------

    async def run(self) -> None:
        # 1. Read ns-omni's initial `session.ready` frame.
        raw_ready = await self._upstream.recv()
        if isinstance(raw_ready, str):
            ready = json.loads(raw_ready)
            if ready.get("type") != "session.ready":
                await self._send_error(
                    "upstream_protocol_error",
                    f"Unexpected initial upstream frame: {ready.get('type')}",
                    err_type="server_error",
                )
                return

        await self._send_client(
            {"type": "session.created", "session": self._session_payload()}
        )

        # 2. Run concurrent client reader and serialized ns-omni worker.
        await run_duplex(
            self._client,
            self._read_client_loop(),
            self._worker_loop(),
            on_complete=self._mark_closed,
        )

    async def _read_client_loop(self) -> None:
        try:
            while True:
                msg = await self._client.receive()
                if msg.get("type") == "websocket.disconnect":
                    await self._queue.put(("disconnect", {}))
                    return
                await self._touch.maybe_touch()
                if msg.get("bytes") is not None:
                    # Also allow raw binary PCM16 frames to append into audio buffer.
                    self._append_audio_bytes(msg["bytes"])
                    await self._maybe_enqueue_audio_slots()
                    continue
                text = msg.get("text")
                if text is None:
                    continue
                try:
                    ev = json.loads(text)
                except ValueError:
                    await self._send_error("invalid_json", "Invalid JSON payload.")
                    continue
                if not isinstance(ev, dict):
                    await self._send_error(
                        "invalid_request", "Event must be a JSON object."
                    )
                    continue
                await self._dispatch_client_event(str(ev.get("type") or ""), ev)
        except (WebSocketDisconnect, ConnectionClosed):
            await self._queue.put(("disconnect", {}))

    async def _dispatch_client_event(self, ev_type: str, ev: dict[str, Any]) -> None:
        if ev_type == "input_audio_buffer.append":
            b64 = ev.get("audio")
            if not isinstance(b64, str) or not b64:
                return
            try:
                pcm = base64.b64decode(b64)
            except Exception:
                await self._send_error(
                    "invalid_audio", "Invalid base64 in input_audio_buffer.append."
                )
                return
            self._append_audio_bytes(pcm)
            await self._maybe_enqueue_audio_slots()
        elif ev_type in ("input_image_buffer.append", "input.video"):
            self._pending_video = {
                "video_rgb_b64": ev.get("video_rgb_b64") or ev.get("image") or "",
                "video_width": int(ev.get("video_width") or ev.get("width") or 448),
                "video_height": int(ev.get("video_height") or ev.get("height") or 448),
            }
        elif ev_type == "input_audio_buffer.clear":
            self._clear_audio()
            await self._send_client({"type": "input_audio_buffer.cleared"})
        elif ev_type == "ping":
            await self._send_client({"type": "pong"})
        else:
            await self._queue.put((ev_type, ev))

    def _append_audio_bytes(self, pcm: bytes) -> None:
        overflow = len(self._audio_buf) + len(pcm) - _MAX_AUDIO_BUFFER_BYTES
        if overflow > 0:
            del self._audio_buf[:overflow]
        self._audio_buf.extend(pcm)

    async def _maybe_enqueue_audio_slots(self) -> None:
        if not self._turn_detection_enabled:
            return
        sb = self._slot_bytes
        while len(self._audio_buf) >= sb:
            chunk = bytes(self._audio_buf[:sb])
            del self._audio_buf[:sb]
            await self._queue.put(
                ("__slot__", {"pcm": chunk, "video": self._take_pending_video()})
            )

    # ------------------------------------------------------------------
    # Serialized upstream worker
    # ------------------------------------------------------------------

    async def _worker_loop(self) -> None:
        try:
            while True:
                ev_type, ev = await self._queue.get()
                if ev_type == "disconnect":
                    return
                if ev_type == "session.update":
                    await self._handle_session_update(ev)
                elif ev_type == "__slot__":
                    await self._run_slot(
                        pcm=ev["pcm"],
                        video=ev.get("video"),
                        text_event=None,
                        force_speak=False,
                        generate_audio=self._generate_audio,
                    )
                elif ev_type == "input_audio_buffer.commit":
                    await self._send_client(
                        {"type": "input_audio_buffer.committed", "item_id": _id("item")}
                    )
                    if self._audio_buf:
                        chunk = bytes(self._audio_buf)
                        self._audio_buf.clear()
                        await self._run_slot(
                            pcm=chunk,
                            video=self._take_pending_video(),
                            text_event=None,
                            force_speak=False,
                            generate_audio=self._generate_audio,
                        )
                elif ev_type == "conversation.item.create":
                    await self._handle_item_create(ev)
                elif ev_type == "conversation.item.truncate":
                    await self._send_client(
                        {
                            "type": "conversation.item.truncated",
                            "item_id": str(ev.get("item_id") or ""),
                            "content_index": int(ev.get("content_index") or 0),
                            "audio_end_ms": int(ev.get("audio_end_ms") or 0),
                        }
                    )
                elif ev_type == "response.create":
                    await self._handle_response_create(ev)
                elif ev_type == "response.cancel":
                    await self._handle_response_cancel()
                else:
                    await self._send_error(
                        "unsupported_event", f"Unsupported event type: {ev_type}"
                    )
        except (WebSocketDisconnect, ConnectionClosed):
            return

    async def _ensure_started(self) -> None:
        if self._session_started:
            return
        cmd: dict[str, Any] = {
            "type": "session.start",
            "system_prompt": self._instructions,
            "generate_audio": self._generate_audio,
            "enable_non_spoken": bool(self._tools and self._tool_choice != "none"),
        }
        if cmd["enable_non_spoken"]:
            cmd["tools"] = self._tools
        if self._speak_threshold is not None:
            cmd["speak_threshold"] = self._speak_threshold
        if self._max_speak_tokens is not None:
            cmd["max_speak_tokens"] = self._max_speak_tokens
        if await self._call_upstream(cmd, "session.start failed") is not None:
            self._session_started = True

    def _apply_turn_detection(self, td: Any) -> bool:
        """Apply OpenAI ``turn_detection`` config; returns True if upstream needs restart."""
        self._turn_detection_enabled = td is not None
        if isinstance(td, dict):
            if isinstance(td.get("create_response"), bool):
                self._turn_create_response = td["create_response"]
            if isinstance(td.get("threshold"), (int, float)):
                thr = float(td["threshold"])
                if thr != self._speak_threshold:
                    self._speak_threshold = thr
                    return True
        elif td is None:
            self._turn_create_response = False
        return False

    async def _handle_session_update(self, ev: dict[str, Any]) -> None:
        sess = ev.get("session")
        if not isinstance(sess, dict):
            await self._send_error("invalid_request", "Missing 'session' object.")
            return

        need_restart = not self._session_started
        if (
            isinstance(sess.get("instructions"), str)
            and sess["instructions"] != self._instructions
        ):
            self._instructions = sess["instructions"]
            need_restart = True

        if "tools" in sess:
            norm_tools = _normalize_tools(sess.get("tools"))
            if norm_tools != self._tools:
                self._tools = norm_tools
                need_restart = True

        if (
            sess.get("tool_choice") is not None
            and sess["tool_choice"] != self._tool_choice
        ):
            self._tool_choice = sess["tool_choice"]
            need_restart = True

        # Modalities: Beta uses `modalities`, GA uses `output_modalities`
        mods = sess.get("modalities") or sess.get("output_modalities")
        if isinstance(mods, list):
            self._generate_audio = "audio" in mods

        # Audio input rate (GA `audio.input.format.rate`)
        in_cfg = (
            sess.get("audio", {}).get("input")
            if isinstance(sess.get("audio"), dict)
            else None
        )
        if isinstance(in_cfg, dict):
            fmt = in_cfg.get("format")
            if isinstance(fmt, dict) and fmt.get("rate") in (16000, 24000):
                self._input_sr = fmt["rate"]
            if "turn_detection" in in_cfg:
                need_restart = (
                    self._apply_turn_detection(in_cfg["turn_detection"]) or need_restart
                )

        if "turn_detection" in sess:
            need_restart = (
                self._apply_turn_detection(sess["turn_detection"]) or need_restart
            )

        # Total response token budget (`max_output_tokens` / `max_response_output_tokens`).
        # Never bloat ns-omni's 1-second slot `max_speak_tokens` to 64 when clients pass 4096.
        for key in ("max_response_output_tokens", "max_output_tokens"):
            if key in sess:
                val = sess[key]
                if val in ("inf", None):
                    self._max_output_tokens = None
                    self._max_speak_tokens = None
                elif isinstance(val, int) and val > 0:
                    self._max_output_tokens = val
                    self._max_speak_tokens = val if val <= 16 else None

        if (
            isinstance(sess.get("max_speak_tokens"), int)
            and sess["max_speak_tokens"] > 0
        ):
            self._max_speak_tokens = max(1, min(64, sess["max_speak_tokens"]))
            need_restart = True

        if need_restart:
            self._session_started = False
            await self._ensure_started()

        await self._send_client(
            {"type": "session.updated", "session": self._session_payload()}
        )

    async def _handle_item_create(self, ev: dict[str, Any]) -> None:
        item = ev.get("item")
        if not isinstance(item, dict):
            await self._send_error("invalid_request", "Missing 'item' object.")
            return
        item_id = str(item.get("id") or _id("item"))
        item_type = str(item.get("type") or "message")
        await self._send_client(
            {"type": "conversation.item.created", "item": {"id": item_id, **item}}
        )

        if item_type == "function_call_output":
            call_id = str(item.get("call_id") or "")
            output = str(item.get("output") or "")
            if self._turn_detection_enabled and self._turn_create_response:
                rep = await self._send_tool_response(
                    call_id=call_id,
                    output=output,
                    force_speak=True,
                    generate_audio=self._generate_audio,
                )
                if rep is not None:
                    await self._continue_until_turn_end(
                        rep, generate_audio=self._generate_audio
                    )
                    self._just_answered_tool_call = True
            else:
                self._pending_tool_responses.append((call_id, output))
            return

        self._just_answered_tool_call = False
        if item_type == "message" and item.get("role") == "user":
            for part in item.get("content") or []:
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type")
                if ptype in ("input_text", "text") and isinstance(
                    part.get("text"), str
                ):
                    self._pending_text.append(part["text"])
                elif ptype == "input_audio" and isinstance(part.get("audio"), str):
                    try:
                        self._append_audio_bytes(base64.b64decode(part["audio"]))
                    except Exception:
                        pass

    async def _send_tool_response(
        self,
        *,
        call_id: str,
        output: str,
        force_speak: bool,
        generate_audio: bool,
    ) -> dict[str, Any] | None:
        await self._ensure_started()
        cmd: dict[str, Any] = {
            "type": "input.tool_response",
            "output": output,
            "force_speak": force_speak,
            "generate_audio": generate_audio,
        }
        if call_id:
            cmd["call_id"] = call_id
        rep = await self._call_upstream(cmd, "tool_response failed")
        if rep is not None:
            await self._emit_slot_output(rep, generate_audio=generate_audio)
        return rep

    def _has_interrupting_event(self) -> bool:
        # Yield turn-based continuation only when live audio or an explicit
        # cancel/reconfigure/disconnect event is waiting in the queue.
        pending = getattr(self._queue, "_queue", ())
        return any(ev_type in _INTERRUPTING_EVENTS for ev_type, _ in pending)

    async def _continue_until_turn_end(
        self, res: dict[str, Any], *, generate_audio: bool
    ) -> None:
        slots_left = _MAX_CONTINUE_SLOTS - 1
        while (
            slots_left > 0
            and not res.get("end_of_turn", True)
            and self._resp is not None
            and not self._has_interrupting_event()
            and (
                self._max_output_tokens is None
                or self._resp.tokens < self._max_output_tokens
            )
        ):
            slots_left -= 1
            nxt = await self._run_slot(
                pcm=None,
                video=None,
                text_event=None,
                force_speak=False,
                generate_audio=generate_audio,
            )
            if nxt is None or nxt.get("decision") != "speak":
                break
            res = nxt
        if self._resp is not None:
            await self._finish_response(status="completed")

    async def _handle_response_create(self, ev: dict[str, Any]) -> None:
        resp_cfg = ev.get("response") if isinstance(ev.get("response"), dict) else {}
        mods = resp_cfg.get("modalities") or resp_cfg.get("output_modalities")
        gen_audio = (
            ("audio" in mods) if isinstance(mods, list) else self._generate_audio
        )

        pcm = bytes(self._audio_buf) if self._audio_buf else None
        self._audio_buf.clear()
        video = self._take_pending_video()
        text_ev = "\n".join(self._pending_text) if self._pending_text else None
        self._pending_text.clear()
        pending_tools = list(self._pending_tool_responses)
        self._pending_tool_responses.clear()

        # Standard OpenAI Realtime SDKs often send `conversation.item.create(function_call_output)`
        # immediately followed by an empty `response.create`. If we already spoke the tool result
        # under `turn_detection.create_response=True`, avoid generating a duplicate empty turn.
        if self._just_answered_tool_call and not (
            pcm or video or text_ev or pending_tools
        ):
            self._just_answered_tool_call = False
            return
        self._just_answered_tool_call = False

        if pending_tools and not (pcm or video or text_ev):
            last_rep: dict[str, Any] | None = None
            for idx, (cid, out_s) in enumerate(pending_tools):
                last_rep = await self._send_tool_response(
                    call_id=cid,
                    output=out_s,
                    force_speak=idx == len(pending_tools) - 1,
                    generate_audio=gen_audio,
                )
            if last_rep is not None:
                await self._continue_until_turn_end(last_rep, generate_audio=gen_audio)
            return

        # Run initial forced-speak slot, then continue up to end_of_turn if client
        # isn't streaming live audio (turn-based response.create).
        res = await self._run_slot(
            pcm=pcm,
            video=video,
            text_event=text_ev,
            force_speak=True,
            generate_audio=gen_audio,
        )
        if res is not None:
            await self._continue_until_turn_end(res, generate_audio=gen_audio)

    async def _handle_response_cancel(self) -> None:
        self._clear_audio()
        self._just_answered_tool_call = False
        if self._session_started:
            await self._upstream_rpc({"type": "input.barge_in"})
        if self._resp is not None:
            await self._finish_response(status="cancelled")

    async def _run_slot(
        self,
        *,
        pcm: bytes | None,
        video: dict[str, Any] | None,
        text_event: str | None,
        force_speak: bool,
        generate_audio: bool,
    ) -> dict[str, Any] | None:
        await self._ensure_started()
        if pcm or video or text_event:
            self._just_answered_tool_call = False
        cmd: dict[str, Any] = {
            "type": "input.slot",
            "sample_rate": self._input_sr,
            "generate_audio": generate_audio,
            "force_speak": force_speak,
        }
        if pcm:
            cmd["audio_pcm16_b64"] = base64.b64encode(pcm).decode("ascii")
        if video and video.get("video_rgb_b64"):
            cmd["video_rgb_b64"] = video["video_rgb_b64"]
            cmd["video_width"] = video["video_width"]
            cmd["video_height"] = video["video_height"]
        if text_event:
            cmd["text"] = text_event

        rep = await self._call_upstream(cmd, "slot failed")
        if rep is not None:
            await self._emit_slot_output(rep, generate_audio=generate_audio)
        return rep

    # ------------------------------------------------------------------
    # Response & output item emission
    # ------------------------------------------------------------------

    async def _emit_slot_output(
        self, rep: dict[str, Any], *, generate_audio: bool
    ) -> None:
        if rep.get("type") != "slot.output":
            return
        decision = rep.get("decision")
        tool_calls = rep.get("tool_calls") or []

        if decision == "listen":
            # Natural full-duplex barge-in: model chose to stop speaking and listen.
            if self._resp is not None:
                await self._send_client(
                    {
                        "type": "input_audio_buffer.speech_started",
                        "item_id": _id("item"),
                    }
                )
                await self._finish_response(status="cancelled")
            # Even during a listen slot, <ai_non_spoken_slot> may emit silent tool calls!
            if tool_calls:
                await self._ensure_response_created(generate_audio=generate_audio)
                await self._emit_function_calls(tool_calls)
                await self._finish_response(status="completed")
            return

        resp = await self._ensure_response_created(generate_audio=generate_audio)
        audio_b64 = rep.get("audio_pcm16_b64") or ""
        text = _clean_spoken_text(rep.get("text") or "")
        resp.tokens += int(rep.get("n_spoken_tokens") or 0)

        if audio_b64 or text or not tool_calls:
            item_id, out_idx = await self._ensure_message_item(resp)
            if resp.audio_mode and audio_b64:
                await self._send_content_event(
                    self._ev("audio.delta"), resp.id, item_id, out_idx, delta=audio_b64
                )
            if text:
                resp.transcript.append(text)
                ev_name = self._ev(
                    "audio_transcript.delta" if resp.audio_mode else "text.delta"
                )
                await self._send_content_event(
                    ev_name, resp.id, item_id, out_idx, delta=text
                )

        if tool_calls:
            await self._emit_function_calls(tool_calls)

        if rep.get("end_of_turn") or (tool_calls and not audio_b64 and not text):
            await self._finish_response(status="completed")

    async def _ensure_response_created(
        self, *, generate_audio: bool
    ) -> _ActiveResponse:
        if self._resp is not None:
            return self._resp
        resp = _ActiveResponse(id=_id("resp"), audio_mode=generate_audio)
        self._resp = resp
        await self._send_client(
            {
                "type": "response.created",
                "response": {
                    "id": resp.id,
                    "object": "realtime.response",
                    "status": "in_progress",
                    "conversation_id": self._conv_id,
                    "output": [],
                },
            }
        )
        return resp

    async def _ensure_message_item(self, resp: _ActiveResponse) -> tuple[str, int]:
        if resp.msg_item_id is not None and resp.msg_output_index is not None:
            return resp.msg_item_id, resp.msg_output_index
        item_id = _id("item")
        out_idx = len(resp.output_items)
        resp.msg_item_id = item_id
        resp.msg_output_index = out_idx
        resp.output_items.append({"__placeholder_msg__": True})
        await self._send_client(
            {
                "type": "response.output_item.added",
                "response_id": resp.id,
                "output_index": out_idx,
                "item": {
                    "id": item_id,
                    "object": "realtime.item",
                    "type": "message",
                    "status": "in_progress",
                    "role": "assistant",
                    "content": [],
                },
            }
        )
        part = (
            {"type": "audio", "transcript": ""}
            if resp.audio_mode
            else {"type": "text", "text": ""}
        )
        await self._send_content_event(
            "response.content_part.added", resp.id, item_id, out_idx, part=part
        )
        return item_id, out_idx

    async def _emit_function_calls(self, tool_calls: list[dict[str, Any]]) -> None:
        resp = self._resp
        if resp is None:
            return
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            name = str(tc.get("name") or "").strip()
            if not name:
                continue
            call_id = str(tc.get("id") or _id("call"))
            arguments = tc.get("arguments")
            if not isinstance(arguments, str):
                arguments = json.dumps(
                    arguments if arguments is not None else {}, separators=(",", ":")
                )
            fc_item_id = _id("item")
            out_idx = len(resp.output_items)
            in_prog_item = {
                "id": fc_item_id,
                "object": "realtime.item",
                "type": "function_call",
                "status": "in_progress",
                "call_id": call_id,
                "name": name,
                "arguments": "",
            }
            done_item = {**in_prog_item, "status": "completed", "arguments": arguments}
            resp.output_items.append(done_item)

            base = {"response_id": resp.id, "output_index": out_idx}
            await self._send_client(
                {"type": "response.output_item.added", **base, "item": in_prog_item}
            )
            await self._send_client(
                {
                    "type": "response.function_call_arguments.delta",
                    **base,
                    "item_id": fc_item_id,
                    "call_id": call_id,
                    "delta": arguments,
                }
            )
            await self._send_client(
                {
                    "type": "response.function_call_arguments.done",
                    **base,
                    "item_id": fc_item_id,
                    "call_id": call_id,
                    "name": name,
                    "arguments": arguments,
                }
            )
            await self._send_client(
                {"type": "response.output_item.done", **base, "item": done_item}
            )

    async def _finish_response(self, *, status: str) -> None:
        resp = self._resp
        if resp is None:
            return
        self._resp = None
        full_text = "".join(resp.transcript)

        if resp.msg_item_id is not None and resp.msg_output_index is not None:
            item_id = resp.msg_item_id
            out_idx = resp.msg_output_index
            if resp.audio_mode:
                await self._send_content_event(
                    self._ev("audio.done"), resp.id, item_id, out_idx
                )
                await self._send_content_event(
                    self._ev("audio_transcript.done"),
                    resp.id,
                    item_id,
                    out_idx,
                    transcript=full_text,
                )
                part: dict[str, Any] = {"type": "audio", "transcript": full_text}
            else:
                await self._send_content_event(
                    self._ev("text.done"),
                    resp.id,
                    item_id,
                    out_idx,
                    text=full_text,
                )
                part = {"type": "text", "text": full_text}

            await self._send_content_event(
                "response.content_part.done", resp.id, item_id, out_idx, part=part
            )
            msg_obj = {
                "id": item_id,
                "object": "realtime.item",
                "type": "message",
                "status": status,
                "role": "assistant",
                "content": [part],
            }
            resp.output_items[out_idx] = msg_obj
            await self._send_client(
                {
                    "type": "response.output_item.done",
                    "response_id": resp.id,
                    "output_index": out_idx,
                    "item": msg_obj,
                }
            )

        await self._send_client(
            {
                "type": "response.done",
                "response": {
                    "id": resp.id,
                    "object": "realtime.response",
                    "status": status,
                    "conversation_id": self._conv_id,
                    "output": resp.output_items,
                },
            }
        )
