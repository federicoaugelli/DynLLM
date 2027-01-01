"""Shared worker accounting for local HTTP, realtime and privacy requests."""

import anyio
from fastapi import HTTPException

from dynllm.core.config import ModelConfig
from dynllm.core.leases import LeaseBusyError
from dynllm.core.vram_manager import VRAMManager
from dynllm.db.manager import StateManager


async def acquire_model(model_cfg: ModelConfig, vram: VRAMManager) -> int:
    try:
        return await vram.acquire(model_cfg)
    except LeaseBusyError as exc:
        # The GPU is busy on the other side of a VRAM loan (the big model is
        # generating, or a guest still holds the memory): retry later.
        raise HTTPException(
            status_code=503,
            detail=str(exc),
            headers={"Retry-After": str(max(1, int(exc.retry_after)))},
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


async def finish_request(name: str, state: StateManager, vram: VRAMManager) -> None:
    # A lender can be waiting under the lifecycle lock. Finishing an
    # inference must never need that lock, even on client disconnect.
    with anyio.CancelScope(shield=True):
        try:
            await state.touch(name)
        finally:
            await vram.decrement_active(name)
