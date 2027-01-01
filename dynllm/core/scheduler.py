"""Return expired loans before checking ordinary idle timeouts."""

from __future__ import annotations

import asyncio
import logging
import math
from datetime import datetime, timezone
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from dynllm.core.config import Settings
    from dynllm.core.vram_manager import VRAMManager
    from dynllm.db.manager import StateManager

logger = logging.getLogger(__name__)

_DEFAULT_CHECK_INTERVAL = 30.0
# With a VRAM lender configured the loop also times lease holds, so it has to
# tick faster than ``lease_hold_seconds``.
_MIN_LEASE_CHECK_INTERVAL = 2.0


class IdleScheduler:
    def __init__(
        self,
        vram_manager: "VRAMManager",
        state: "StateManager",
        idle_timeout: float,
        settings: "Settings | None" = None,
        check_interval: float = _DEFAULT_CHECK_INTERVAL,
    ) -> None:
        self._vram = vram_manager
        self._state = state
        self._idle_timeout = idle_timeout
        self._settings = settings
        self._check_interval = check_interval
        if settings is not None and any(m.lease is not None for m in settings.models):
            holds = [settings.lease_hold_seconds]
            holds.extend(
                m.lease_hold for m in settings.models if m.lease_hold is not None
            )
            self._check_interval = min(
                check_interval, max(_MIN_LEASE_CHECK_INTERVAL, min(holds) / 3.0)
            )
        self._running = False

    async def run(self) -> None:
        """Main scheduler loop. Run as an asyncio task."""
        self._running = True
        logger.info(
            "Idle scheduler started (timeout=%ds, check_interval=%ds)",
            self._idle_timeout,
            self._check_interval,
        )
        while self._running:
            await asyncio.sleep(self._check_interval)
            if not self._running:
                break
            try:
                await self._check_idle()
            except Exception:
                logger.exception("Idle check failed, will retry on the next tick")

        logger.info("Idle scheduler stopped")

    def stop(self) -> None:
        """Signal the scheduler loop to exit after the next sleep."""
        self._running = False

    def _effective_timeout(self, model_name: str) -> float:
        if self._settings is not None:
            model_cfg = self._settings.model_by_name(model_name)
            if model_cfg is not None and model_cfg.unload_time is not None:
                return model_cfg.unload_time
        return self._idle_timeout

    async def _check_idle(self) -> None:
        """Unload any model whose last_used_at is older than its effective idle timeout."""
        try:
            await self._vram.release_expired_loans()
        except Exception as exc:
            logger.error("Error returning an expired VRAM loan: %s", exc)

        loaded = await self._state.get_loaded()
        now = datetime.now(timezone.utc)
        for model in loaded:
            name = model.name
            if self._vram.is_lending(name) or self._vram.active_count(name):
                continue
            timeout = self._effective_timeout(name)
            idle = model.idle_seconds(now)
            if idle is None or math.isinf(timeout) or idle < timeout:
                continue

            logger.info(
                "Auto-unloading idle model '%s' (idle for %.0fs, timeout=%.0fs)",
                name,
                idle,
                timeout,
            )
            try:
                # The manager rechecks activity and timestamps under its lock.
                await self._vram.unload_if_idle(model)
            except Exception as exc:
                logger.error("Error auto-unloading model '%s': %s", name, exc)
