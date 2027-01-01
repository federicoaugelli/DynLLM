"""Serialized SQLite access for the model lifecycle and VRAM ledger."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from sqlmodel import Session, SQLModel, create_engine, func, select, update

from dynllm.db.models import ModelState, ModelStatus

logger = logging.getLogger(__name__)


class StateManager:
    """Return detached snapshots and commit each transition atomically."""

    def __init__(self, db_path: str | Path) -> None:
        self._engine = create_engine(
            f"sqlite:///{db_path}", connect_args={"check_same_thread": False}
        )
        self._lock = asyncio.Lock()
        SQLModel.metadata.create_all(self._engine)
        logger.info("StateManager initialised with database: %s", db_path)

    @asynccontextmanager
    async def _edit(self, name: str) -> AsyncIterator[ModelState]:
        """Create missing rows only for explicit lifecycle transitions."""
        async with self._lock:
            with Session(self._engine) as session, session.begin():
                row = session.get(ModelState, name)
                if row is None:
                    row = ModelState(name=name)
                    session.add(row)
                yield row

    async def get(self, name: str) -> ModelState | None:
        async with self._lock:
            with Session(self._engine) as session:
                return session.get(ModelState, name)

    async def get_all(self) -> list[ModelState]:
        async with self._lock:
            with Session(self._engine) as session:
                return list(session.exec(select(ModelState)))

    async def get_loaded(self) -> list[ModelState]:
        async with self._lock:
            with Session(self._engine) as session:
                query = select(ModelState).where(
                    ModelState.status == ModelStatus.loaded
                )
                return list(session.exec(query))

    async def next_load_order(self) -> int:
        async with self._lock:
            with Session(self._engine) as session:
                last = session.exec(select(func.max(ModelState.load_order))).one()
                return (last or 0) + 1

    async def set_loading(self, name: str, backend: str, vram_mb: int) -> None:
        async with self._edit(name) as row:
            row.status = ModelStatus.loading
            row.backend = backend
            row.vram_mb = vram_mb

    async def record_process(self, name: str, pid: int, port: int) -> None:
        """Remember a spawned process even during a long readiness wait."""
        async with self._edit(name) as row:
            row.pid, row.port = pid, port

    async def set_loaded(self, name: str, pid: int, port: int, load_order: int) -> None:
        async with self._edit(name) as row:
            row.mark_loaded(pid, port, load_order)

    async def set_unloading(self, name: str) -> None:
        async with self._edit(name) as row:
            row.status = ModelStatus.unloading

    async def set_unloaded(self, name: str) -> None:
        async with self._edit(name) as row:
            row.mark_unloaded()

    async def set_error(self, name: str) -> None:
        async with self._edit(name) as row:
            row.mark_error()

    async def touch(self, name: str) -> None:
        """Update the idle timer in one statement. Missing rows stay absent."""
        async with self._lock:
            with self._engine.begin() as connection:
                connection.execute(
                    update(ModelState)
                    .where(ModelState.name == name)
                    .values(last_used_at=datetime.now(timezone.utc))
                )

    async def total_loaded_vram(self) -> int:
        """Declared VRAM stays reserved until the backend actually stops."""
        reserved = (ModelStatus.loading, ModelStatus.loaded, ModelStatus.unloading)
        async with self._lock:
            with Session(self._engine) as session:
                query = select(func.sum(ModelState.vram_mb)).where(
                    ModelState.status.in_(reserved)
                )
                return session.exec(query).one() or 0
