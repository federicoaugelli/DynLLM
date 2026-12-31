"""
Orchestrator: model load/unload decisions and VRAM accounting.

Rules:
   1. Before loading a model, check that enough VRAM is free.
   2. If not, evict idle models LIFO — other guests first, then big models
      that cannot lend memory.
   3. A ``lane: big`` model with a ``lease`` is never evicted for a guest.
      The guest borrows VRAM through the backend's lease protocol instead
      (``dynllm/core/leases.py``): the big model stays on the GPU with a
      smaller expert pool. The loan ends when the big model is next asked
      for, when the guests have been idle for ``lease_hold`` seconds, or when
      the last guest that used it is unloaded.
   4. A model idle past its effective timeout is unloaded by the scheduler.

Each loaded model owns its own backend instance; all state transitions are
serialised through an internal lock so the on-disk state can never disagree
with the running processes.
"""

from __future__ import annotations

import asyncio
import logging
import os
import socket
import time
from datetime import datetime, timezone
from typing import Optional

import anyio

from dynllm.backends import (
    Backend,
    BackendRegistry,
    InProcessBackend,
    SubprocessBackend,
)
from dynllm.core.config import Lane, LeaseRelease, ModelConfig, ModelType, Settings
from dynllm.core.leases import (
    LeaseBusyError,
    Loan,
    VramLeaseError,
    VramLeaseState,
    read_mem_available_mb,
)
from dynllm.db.manager import StateManager
from dynllm.db.models import ModelState, ModelStatus

logger = logging.getLogger(__name__)

# Readiness budget per workload; ASR models load slowly.
_READY_TIMEOUT = 60.0
_READY_TIMEOUT_TRANSCRIPTION = 300.0

# ns-server applies a loan between requests. When the lender is idle the
# call returns in ~1 ms; a longer wait means a generation slipped in, and
# the state is then read back instead (vram_loan_spec.md §3.3).
_LEASE_HTTP_TIMEOUT = 5.0
# Grow-back is synchronous and re-stages gigabytes: median 0.7 s, up to
# ~7 s cold, and it fails with 503 while a guest still holds the memory.
_REFILL_HTTP_TIMEOUT = 30.0
_REFILL_BUDGET_SECONDS = 30.0
_REFILL_RETRY_DELAY = 2.0  # ns-server's Retry-After
# A grow-back that failed is retried before the lender's next request, but
# briefly and not more often than this: the request is served either way.
_REFILL_RETRY_BUDGET_SECONDS = 5.0
_REFILL_RETRY_BACKOFF_SECONDS = 30.0
_IDLE_POLL = 0.5


class RequestTracker:
    """Counts in-flight inference requests per model (non-blocking reads)."""

    def __init__(self) -> None:
        self._counts: dict[str, int] = {}
        self._lock = asyncio.Lock()

    async def increment(self, model_name: str) -> None:
        async with self._lock:
            self._counts[model_name] = self._counts.get(model_name, 0) + 1

    async def decrement(self, model_name: str) -> None:
        async with self._lock:
            count = self._counts.get(model_name, 0)
            if count > 1:
                self._counts[model_name] = count - 1
            else:
                self._counts.pop(model_name, None)

    def count(self, model_name: str) -> int:
        return self._counts.get(model_name, 0)


class PortAllocator:
    """Sequential port allocator within a configured range."""

    def __init__(self, start: int, end: int) -> None:
        self._start = start
        self._end = end
        self._next = start
        self._lock = asyncio.Lock()

    @staticmethod
    def _available(port: int) -> bool:
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                return False
            return True

    async def allocate(self, reserved: set[int] | None = None) -> int:
        async with self._lock:
            for _ in range(self._end - self._start + 1):
                port = self._next
                self._next = port + 1 if port < self._end else self._start
                if (reserved is None or port not in reserved) and self._available(port):
                    return port
            raise RuntimeError(f"No free backend port in {self._start}-{self._end}.")


class VRAMManager:
    """Owns backend instances and decides what stays resident in VRAM."""

    def __init__(self, settings: Settings, state: StateManager) -> None:
        self._settings = settings
        self._state = state
        self._registry = BackendRegistry(settings)
        self._ports = PortAllocator(
            settings.backend.port_range_start,
            settings.backend.port_range_end,
        )
        self._lock = asyncio.Lock()
        self._instances: dict[str, Backend] = {}
        self._requests = RequestTracker()
        # Active VRAM loan (see dynllm/core/leases.py). In-memory only: after
        # a restart the state is rebuilt from the engine (reconcile_leases).
        self._loan: Optional[Loan] = None
        self._releasing = False
        # Lender whose grow-back failed; retried before its next request.
        self._pending_refill: Optional[str] = None
        # (expert_cache_full_mib, floor_mib) per lender, as last reported by
        # the engine: how much a guest can still be lent is decided from it.
        self._lender_capacity: dict[str, tuple[int, int]] = {}
        # Guest currently being admitted: evicting another borrower must not
        # return a loan the new guest is about to use.
        self._admitting: Optional[str] = None
        # Earliest time a failed grow-back is retried on a lender request.
        self._next_refill_attempt = 0.0

    def exclude_worker_env(self, names: set[str]) -> None:
        """Also exclude credentials from retired gateway configurations."""
        self._registry.excluded_env.update(names)

    # ------------------------------------------------------------------
    # Request tracking (delegated to the tracker)
    # ------------------------------------------------------------------

    async def increment_active(self, model_name: str) -> None:
        await self._requests.increment(model_name)

    async def decrement_active(self, model_name: str) -> None:
        await self._requests.decrement(model_name)

    def active_count(self, model_name: str) -> int:
        return self._requests.count(model_name)

    # ------------------------------------------------------------------
    # Public lifecycle API
    # ------------------------------------------------------------------

    async def ensure_loaded(self, model: ModelConfig) -> int:
        """Ensure *model* is loaded and return its listening port."""
        async with self._lock:
            return await self._ensure_loaded_locked(model)

    async def acquire(self, model: ModelConfig) -> int:
        """Load and count an inference as active before eviction can run."""
        async with self._lock:
            port = await self._ensure_loaded_locked(model)
            await self.increment_active(model.name)
            return port

    async def _ensure_loaded_locked(self, model: ModelConfig) -> int:
        await self._reap_exited()
        state = await self._state.get(model.name)

        if state is not None and state.status == ModelStatus.loaded:
            if model.name not in self._instances or state.port is None:
                raise RuntimeError(f"No verified backend for '{model.name}'.")
            if self._is_lender(model.name):
                await self._serve_lender(model)
            await self._state.touch(model.name)
            return state.port

        if state is not None and state.status == ModelStatus.unloading:
            # Retry a previous failed stop before reusing this model's name.
            await self._unload_by_name(model.name)
        if state is not None and state.status == ModelStatus.loading:
            raise RuntimeError(
                f"Model '{model.name}' is currently transitioning "
                f"(status={state.status.value}). Retry shortly."
            )

        backend = self._registry.create(model.backend)
        backend.preflight(model)
        self._admitting = model.name
        try:
            await self._evict_for(self._total_vram_mb(model), requester=model)
            return await self._load(model, backend)
        except BaseException:
            # A guest that never came up must not keep borrowed VRAM.
            if model.name not in self._instances:
                with anyio.CancelScope(shield=True):
                    await self._forget_borrower(model.name)
            raise
        finally:
            self._admitting = None

    def _busy(self, name: str) -> bool:
        """Stopping a lender also stops all its borrowers."""
        return self.active_count(name) > 0 or (
            self._loan is not None
            and self._loan.lender == name
            and any(self.active_count(guest) for guest in self._loan.borrowers)
        )

    async def unload(self, model_name: str) -> None:
        """Explicitly unload an idle model by name."""
        async with self._lock:
            if self._busy(model_name):
                raise LeaseBusyError(
                    f"Model '{model_name}' or one of its borrowers is busy."
                )
            await self._unload_by_name(model_name)

    async def unload_if_idle(self, snapshot: ModelState) -> None:
        """Revalidate the scheduler's idle snapshot under the eviction lock."""
        async with self._lock:
            current = await self._state.get(snapshot.name)
            if (
                current is not None
                and current.status == ModelStatus.loaded
                and current.last_used_at == snapshot.last_used_at
                and not self._busy(snapshot.name)
                and not self.is_lending(snapshot.name)
            ):
                await self._unload_by_name(snapshot.name)

    async def unload_all(self) -> None:
        """Stop each backend independently. Shutdown never needs a refill."""
        async with self._lock:
            self._releasing = True
            try:
                for name in list(self._instances):
                    try:
                        await self._stop_backend(name)
                    except Exception:
                        logger.exception("Could not stop '%s' during shutdown", name)
            finally:
                self._releasing = False

    async def get_port(self, model_name: str) -> Optional[int]:
        """Return the port of a loaded model, or ``None`` if not loaded."""
        state = await self._state.get(model_name)
        backend = self._instances.get(model_name)
        if (
            state is not None
            and state.status == ModelStatus.loaded
            and backend
            and not backend.has_exited
        ):
            return state.port
        return None

    def get_instance(self, model_name: str) -> Optional[Backend]:
        """Return the live backend instance for *model_name*, if loaded."""
        return self._instances.get(model_name)

    # ------------------------------------------------------------------
    # Public lease API
    # ------------------------------------------------------------------

    def is_lending(self, model_name: str) -> bool:
        """Whether *model_name* is the lender of the active loan."""
        return self._loan is not None and self._loan.lender == model_name

    def active_loan(self) -> Optional[Loan]:
        return self._loan

    async def vram_summary(self) -> dict:
        """Ledger for ``GET /admin/vram``."""
        async with self._lock:
            loaded = await self._resident()
            used = self._used_vram(loaded)
            loan = self._loan
            return {
                "total_vram_mb": self._settings.total_vram_mb,
                "used_mb": used,
                "free_mb": max(0, self._settings.total_vram_mb - used),
                "loaned_mb": loan.loaned_mib if loan is not None else 0,
                "loan": loan.summary() if loan is not None else None,
                "pending_refill": self._pending_refill,
                "host_mem_available_mb": read_mem_available_mb(),
            }

    async def release_expired_loans(self) -> None:
        """Return the loan once its guests have been idle for ``lease_hold``.

        Called by the idle scheduler. A guest with a request in flight keeps
        the loan, whatever its age.
        """
        async with self._lock:
            await self._reap_exited()
            loan = self._loan
            if loan is None or self._releasing:
                return
            if self.active_count(loan.lender):
                # The engine only resizes between generations.
                return
            if not loan.borrowers:
                await self._release_loan("no guest is using the loan")
                return

            now = datetime.now(timezone.utc)
            for name in list(loan.borrowers):
                if self.active_count(name):
                    continue
                guest = await self._state.get(name)
                if guest is None or guest.last_used_at is None:
                    continue
                last_use = guest.last_used_at
                if last_use.tzinfo is None:
                    last_use = last_use.replace(tzinfo=timezone.utc)
                if (now - last_use).total_seconds() >= self._hold_seconds(name):
                    logger.info("VRAM lease hold expired for '%s'", name)
                    await self._unload_by_name(name)

    async def _reap_exited(self) -> None:
        """A child can die after readiness. Never forward to its stale port."""
        for name, backend in list(self._instances.items()):
            if backend.has_exited and self._instances.get(name) is backend:
                logger.warning("Backend for '%s' exited unexpectedly", name)
                # The engine is already gone. Its guests can keep running.
                await self._stop_backend(name)

    @staticmethod
    def _pid_exists(pid: int | None) -> bool:
        if not pid or pid < 1:
            return False
        if os.name != "posix":
            return True
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            pass
        return True

    async def recover_backends(self) -> None:
        """Reconcile persisted processes before preloading or returning loans."""
        async with self._lock:
            for row in await self._state.get_all():
                if row.status not in (
                    ModelStatus.loaded,
                    ModelStatus.loading,
                    ModelStatus.unloading,
                ):
                    continue
                if row.name in self._instances:
                    continue
                if not self._pid_exists(row.pid):
                    await self._state.set_unloaded(row.name)
                    continue
                model = self._config_of(row.name)
                if (
                    model
                    and model.backend.value == row.backend
                    and self._registry.is_enabled(model.backend)
                    and row.pid
                    and row.port
                ):
                    backend = self._registry.create(model.backend)
                    if isinstance(backend, SubprocessBackend) and backend.recover(
                        model, row.pid, row.port
                    ):
                        self._instances[row.name] = backend
                        if row.status != ModelStatus.loaded:
                            await self._stop_backend(row.name)
                        continue
                # Do not signal a recycled PID, proxy to its port, or assume
                # it freed memory that may still belong to an old engine.
                logger.warning(
                    "Cannot verify '%s' (PID %s), keeping its VRAM reserved",
                    row.name,
                    row.pid,
                )
                await self._state.set_unloading(row.name)

    async def reconcile_leases(self) -> None:
        """
        Rebuild loan state after a DynLLM restart.

        A loan lives in the engine, not in DynLLM's database, and engines can
        outlive the proxy. Every lender recorded as loaded is asked for its
        pool state; a reduced pool is refilled (the guests that borrowed it
        are gone or idle and get evicted on a 503). A live lender that
        times out gets another refill attempt before its next request.
        """
        lenders = [m for m in self._settings.models if m.lease is not None]
        if not lenders:
            return
        async with self._lock:
            for model in lenders:
                state = await self._state.get(model.name)
                if (
                    state is None
                    or state.status != ModelStatus.loaded
                    or state.port is None
                ):
                    continue
                backend = self._instances.get(model.name)
                if backend is None:
                    logger.warning("Skipping unverified lender '%s'", model.name)
                    continue
                if not backend.supports_vram_lease:
                    logger.warning(
                        "Model '%s' declares lease=%s but its backend cannot "
                        "lend VRAM; guests will not be able to borrow",
                        model.name,
                        model.lease.value,
                    )
                    continue
                try:
                    current = await backend.vram_lease_state(
                        state.port, timeout=_LEASE_HTTP_TIMEOUT
                    )
                except VramLeaseError as exc:
                    if (
                        isinstance(backend, SubprocessBackend)
                        and backend.pid
                        and not backend.has_exited
                    ):
                        logger.warning(
                            "Live lender '%s' did not answer: %s", model.name, exc
                        )
                        self._pending_refill = model.name
                        continue
                    logger.warning(
                        "Model '%s' is recorded as loaded on port %d but does "
                        "not answer (%s); it will be reloaded on first use",
                        model.name,
                        state.port,
                        exc,
                    )
                    await self._stop_backend(model.name)
                    continue
                if current is None:
                    logger.warning(
                        "Model '%s' declares lease=%s but the engine reports "
                        "no loanable expert store",
                        model.name,
                        model.lease.value,
                    )
                    continue
                self._lender_capacity[model.name] = (
                    current.expert_cache_full_mib,
                    current.floor_mib,
                )
                if current.is_full:
                    continue
                logger.info(
                    "Restart reconciliation: '%s' still has a reduced expert "
                    "pool (%d of %d MiB); returning it",
                    model.name,
                    current.expert_cache_mib,
                    current.expert_cache_full_mib,
                )
                self._loan = Loan(
                    lender=model.name,
                    reserve_mib=current.reserve_mib,
                    loaned_mib=current.loaned_mib,
                )
                self._releasing = True
                try:
                    await self._refill(model.name, reason="restart reconciliation")
                finally:
                    self._releasing = False
                    self._loan = None

    # ------------------------------------------------------------------
    # Internals (must be called with self._lock held)
    # ------------------------------------------------------------------

    @staticmethod
    def _total_vram_mb(model: ModelConfig) -> int:
        return model.vram_mb + (model.draft_model_vram_mb or 0)

    def _config_of(self, name: str) -> Optional[ModelConfig]:
        return self._settings.model_by_name(name)

    def _lane_of(self, name: str) -> Lane:
        cfg = self._config_of(name)
        return cfg.lane if cfg is not None else Lane.guest

    def _is_lender(self, name: str) -> bool:
        cfg = self._config_of(name)
        return cfg is not None and cfg.lane == Lane.big and cfg.lease is not None

    def _hold_seconds(self, guest_name: str) -> float:
        cfg = self._config_of(guest_name)
        if cfg is not None and cfg.lease_hold is not None:
            return cfg.lease_hold
        return self._settings.lease_hold_seconds

    def _effective_vram_mb(self, state: ModelState) -> int:
        """Declared footprint minus whatever the model currently lends."""
        if self.is_lending(state.name):
            assert self._loan is not None
            return max(0, state.vram_mb - self._loan.loaned_mib)
        return state.vram_mb

    async def _resident(self) -> list[ModelState]:
        # A failed stop remains retryable and still occupies VRAM and a port.
        return [
            m
            for m in await self._state.get_all()
            if m.status in (ModelStatus.loaded, ModelStatus.unloading)
        ]

    def _used_vram(self, resident: list[ModelState]) -> int:
        return sum(self._effective_vram_mb(m) for m in resident)

    def _free_vram(self, resident: list[ModelState]) -> int:
        return max(0, self._settings.total_vram_mb - self._used_vram(resident))

    def _host_ram_ok(self, model: ModelConfig) -> bool:
        if model.ram_mb is None:
            return True
        available = read_mem_available_mb()
        if available is None:
            return True
        return available - model.ram_mb >= self._settings.host_ram_reserve_mb

    async def _serve_lender(self, model: ModelConfig) -> None:
        """Called before a loaded lender answers: get its VRAM back."""
        loan = self._loan
        if loan is not None and loan.lender == model.name:
            if model.lease_release == LeaseRelease.request:
                await self._release_loan(f"request for '{model.name}'")
            else:
                logger.debug(
                    "'%s' answers at a reduced pool (%d MiB lent, lease_release=idle)",
                    model.name,
                    loan.loaned_mib,
                )
        elif (
            self._pending_refill == model.name
            and not self.active_count(model.name)
            and time.monotonic() >= self._next_refill_attempt
        ):
            await self._refill(
                model.name,
                reason="retrying a failed grow-back",
                budget=_REFILL_RETRY_BUDGET_SECONDS,
            )

    async def _evict_for(
        self, required_mb: int, requester: Optional[ModelConfig] = None
    ) -> None:
        """
        Make room for *required_mb* of VRAM (and, for a guest that declares
        ``ram_mb``, for its host RAM).

        Idle models are evicted LIFO, guests before big models. The lender of
        a loan is never evicted for a guest: the guest borrows from it
        instead. Models with in-flight requests are never evicted.
        """
        if required_mb > self._settings.total_vram_mb:
            raise RuntimeError(
                await self._no_room_message(
                    required_mb, self._free_vram(await self._resident()), requester
                )
            )

        borrowed = False
        while True:
            resident = await self._resident()
            free = self._free_vram(resident)
            available_after_refill = free
            loan = self._loan
            if loan is not None and required_mb:
                # A non-borrower must still fit once all borrowers leave
                # and the pool regains its full size.
                available_after_refill = self._settings.total_vram_mb - sum(
                    m.vram_mb for m in resident if m.name not in loan.borrowers
                )
                if not self._may_borrow(requester):
                    free = min(free, max(0, available_after_refill))
            vram_short = free < required_mb
            ram_short = requester is not None and not self._host_ram_ok(requester)
            if not vram_short and not ram_short:
                # Rounding can leave enough borrowed space for a guest
                # without another POST. It still depends on the loan.
                if (
                    loan is not None
                    and required_mb > available_after_refill
                    and requester is not None
                    and requester.lane == Lane.guest
                ):
                    loan.borrowers[requester.name] = required_mb
                if (
                    loan is not None
                    and not loan.borrowers
                    and not self.active_count(loan.lender)
                ):
                    await self._release_loan("admission no longer needs the loan")
                return

            # 1. Borrowing keeps warm guests; the lender only slows a little.
            if (
                vram_short
                and not ram_short
                and not borrowed
                and self._may_borrow(requester)
            ):
                lender = await self._find_lender()
                if lender is not None and self._loan_can_cover(
                    lender[0], required_mb, free
                ):
                    borrowed = True
                    if await self._borrow(requester, required_mb, free):
                        continue

            # 2. Idle guests go first (LIFO), then big models that cannot lend.
            victim = await self._pick_victim(requester, ram_pressure=ram_short)
            if victim is not None:
                logger.info(
                    "VRAM pressure: evicting model '%s' (%d MB) to free space for "
                    "incoming request (need %d MB, have %d MB free)",
                    victim.name,
                    victim.vram_mb,
                    required_mb,
                    free,
                )
                await self._unload_by_name(victim.name)
                # The situation changed: a loan that was out of reach may fit.
                borrowed = False
                continue

            # 3. Nothing left to evict.
            if ram_short:
                # Fail before borrowing VRAM the guest could not use anyway.
                raise RuntimeError(self._no_host_ram_message(requester, free))
            message = await self._no_room_message(required_mb, free, requester)
            if self._may_borrow(requester) and await self._find_lender() is not None:
                # The lender is there but has nothing more to give: retrying
                # later (or a smaller guest) is the only way.
                raise LeaseBusyError(message, retry_after=30.0)
            raise RuntimeError(message)

    def _may_borrow(self, requester: Optional[ModelConfig]) -> bool:
        return (
            requester is not None
            and requester.lane == Lane.guest
            and self._total_vram_mb(requester) > 0
        )

    def _loan_can_cover(self, lender: str, required_mb: int, free: int) -> bool:
        """Whether the lender can still give up ``required_mb − free``.

        Unknown until the engine reported its floor at least once; then the
        guest is only sent to the engine when the loan can actually succeed.
        """
        capacity = self._lender_capacity.get(lender)
        if capacity is None:
            return True
        full_mib, floor_mib = capacity
        loaned = self._loan.loaned_mib if self._loan is not None else 0
        return required_mb - free <= (full_mib - floor_mib) - loaned

    async def _pick_victim(
        self, requester: Optional[ModelConfig], *, ram_pressure: bool
    ) -> Optional[ModelState]:
        """Most recently loaded idle model that may give way to *requester*.

        Guests go first. Include zero-VRAM guests only under RAM pressure.
        Only another big model can displace a lender.
        """
        from_big = requester is not None and requester.lane == Lane.big
        candidates: list[tuple[int, int, ModelState]] = []
        for m in await self._resident():
            if requester is not None and m.name == requester.name:
                continue
            if self._busy(m.name) or (
                m.status == ModelStatus.unloading
                and m.name not in self._instances
                and self._pid_exists(m.pid)
            ):
                continue
            lane = self._lane_of(m.name)
            if lane == Lane.cpu:
                continue  # never evicted
            if not from_big and (
                self._is_lender(m.name) or (ram_pressure and lane == Lane.big)
            ):
                continue  # Only another big model can displace a lender.
            if m.vram_mb <= 0 and not ram_pressure:
                continue  # cannot free GPU memory
            # Under RAM pressure every guest is a candidate, whatever its
            # VRAM: the most recent one goes first.
            group = 0 if lane == Lane.guest else 2
            candidates.append((group, -m.load_order, m))
        if not candidates:
            return None
        candidates.sort(key=lambda item: (item[0], item[1]))
        return candidates[0][2]

    def _no_host_ram_message(self, requester: ModelConfig, free: int) -> str:
        available = read_mem_available_mb()
        return (
            f"Not enough host RAM for '{requester.name}': MemAvailable is "
            f"{available} MB, the model needs {requester.ram_mb} MB and "
            f"{self._settings.host_ram_reserve_mb} MB must stay free. No idle "
            f"guest could be evicted ({free} MB of VRAM free)."
        )

    async def _no_room_message(
        self, required_mb: int, free: int, requester: Optional[ModelConfig]
    ) -> str:
        loaded = await self._state.get_loaded()
        busy = [m.name for m in loaded if self.active_count(m.name) > 0]
        zero_vram = [
            m.name for m in loaded if m.vram_mb == 0 and self.active_count(m.name) == 0
        ]
        detail = ""
        if busy:
            detail += f" Busy models: {busy}."
        if zero_vram:
            detail += (
                f" Models using no VRAM cannot be evicted for GPU space: {zero_vram}."
            )
        if requester is None or requester.lane == Lane.guest:
            for m in loaded:
                if not self._is_lender(m.name):
                    continue
                capacity = self._lender_capacity.get(m.name)
                if capacity is None:
                    detail += (
                        f" Resident model '{m.name}' keeps the GPU and has no more "
                        "VRAM to lend."
                    )
                    continue
                full_mib, floor_mib = capacity
                lent = (
                    self._loan.loaned_mib
                    if self._loan is not None and self._loan.lender == m.name
                    else 0
                )
                detail += (
                    f" Resident model '{m.name}' keeps the GPU and can lend at "
                    f"most {full_mib - floor_mib} MB in total ({lent} MB already "
                    "lent)."
                )
        return (
            f"Not enough VRAM: need {required_mb} MB but only {free} MB "
            f"free. No loaded model can free GPU memory.{detail}"
        )

    # -- loan protocol ---------------------------------------------------

    async def _find_lender(self) -> Optional[tuple[str, int, Backend]]:
        """The loaded model that can lend VRAM now: ``(name, port, backend)``."""
        chosen: Optional[ModelState] = None
        for m in await self._state.get_loaded():
            if not self._is_lender(m.name) or m.port is None:
                continue
            if self._loan is not None and self._loan.lender == m.name:
                chosen = m
                break
            if chosen is None or m.load_order > chosen.load_order:
                chosen = m
        if chosen is None:
            return None
        backend = self._instances.get(chosen.name)
        if backend is None or not backend.supports_vram_lease:
            logger.warning(
                "'%s' is configured as a VRAM lender but its backend cannot lend",
                chosen.name,
            )
            return None
        return chosen.name, chosen.port, backend

    async def _probe_lender(
        self, backend: Backend, port: int, name: str
    ) -> Optional[VramLeaseState]:
        try:
            return await backend.vram_lease_state(port, timeout=_LEASE_HTTP_TIMEOUT)
        except VramLeaseError as exc:
            logger.warning("Could not read the VRAM state of '%s': %s", name, exc)
            return None

    async def _wait_idle(self, names: list[str], budget: float) -> bool:
        """Wait until none of *names* has a request in flight."""
        deadline = time.monotonic() + budget
        while any(self.active_count(name) > 0 for name in names):
            if time.monotonic() >= deadline:
                return False
            await asyncio.sleep(min(_IDLE_POLL, deadline - time.monotonic()))
        return True

    async def _borrow(
        self, requester: ModelConfig, required_mb: int, free: int
    ) -> bool:
        """Take VRAM from the lender for *requester*; ``False`` if none exists."""
        lender = await self._find_lender()
        if lender is None:
            return False
        lender_name, port, backend = lender

        if self.active_count(lender_name) > 0:
            idle = await self._wait_idle(
                [lender_name], self._settings.lease_wait_seconds
            )
            if not idle:
                raise LeaseBusyError(
                    f"'{requester.name}' needs {required_mb} MB of VRAM and only "
                    f"{free} MB is free; the resident model '{lender_name}' can "
                    "lend it but is still generating. Retry when it is idle.",
                    retry_after=5.0,
                )
            free = self._free_vram(await self._resident())

        shortfall = required_mb - free
        previous = self._loan
        base = previous.loaned_mib if previous is not None else 0
        target = base + shortfall
        state: Optional[VramLeaseState]
        # An interrupted POST may already have shrunk the pool. Account for
        # the full footprint until there is a confirmed loan or grow-back.
        if previous is None:
            self._pending_refill = lender_name
            self._next_refill_attempt = 0.0
        try:
            state = await backend.vram_lease_reserve(
                port, target, timeout=_LEASE_HTTP_TIMEOUT
            )
        except VramLeaseError as exc:
            if exc.status_code != 0:
                if previous is None:
                    self._pending_refill = None
                raise RuntimeError(
                    f"Resident model '{lender_name}' refused the VRAM loan: {exc}"
                ) from exc
            # No answer within the budget: a generation may have slipped in
            # ahead of the resize. Read the state back before giving up.
            state = await self._probe_lender(backend, port, lender_name)
            if state is None:
                raise LeaseBusyError(
                    f"'{requester.name}' needs {required_mb} MB of VRAM and only "
                    f"{free} MB is free; resident model '{lender_name}' did not "
                    "answer the loan request in time. Retry shortly.",
                    retry_after=5.0,
                ) from exc
        assert state is not None
        self._lender_capacity[lender_name] = (
            state.expert_cache_full_mib,
            state.floor_mib,
        )

        gained = state.loaned_mib - base
        if gained < shortfall:
            # The engine reached its floor (or the ledger over-reported free
            # memory): undo what this call changed and let the caller evict
            # guests instead.
            if previous is None:
                await self._refill(lender_name, reason="loan too small for the guest")
            else:
                await self._restore_reserve(backend, port, lender_name, previous)
            logger.warning(
                "'%s' could lend only %d MiB more (reserve %d MiB); '%s' needs %d MiB",
                lender_name,
                gained,
                target,
                requester.name,
                required_mb,
            )
            return False

        if previous is None:
            self._loan = Loan(
                lender=lender_name,
                reserve_mib=target,
                loaned_mib=state.loaned_mib,
            )
        else:
            previous.reserve_mib = target
            previous.loaned_mib = state.loaned_mib
        self._loan.borrowers[requester.name] = required_mb
        self._pending_refill = None
        logger.info(
            "VRAM loan: '%s' lends %d MiB (reserve %d MiB, at_floor=%s) to "
            "'%s', which needs %d MiB with %d MiB free",
            lender_name,
            state.loaned_mib,
            target,
            state.at_floor,
            requester.name,
            required_mb,
            free,
        )
        return True

    async def _restore_reserve(
        self, backend: Backend, port: int, lender: str, previous: Loan
    ) -> None:
        """Grow the pool back to a loan's previous size (best effort)."""
        try:
            state = await backend.vram_lease_reserve(
                port, previous.reserve_mib, timeout=_REFILL_HTTP_TIMEOUT
            )
            previous.loaned_mib = state.loaned_mib
        except VramLeaseError as exc:
            logger.warning(
                "Could not restore '%s' to reserve %d MiB: %s",
                lender,
                previous.reserve_mib,
                exc,
            )

    async def _release_loan(self, reason: str) -> None:
        """Unload the guests that borrowed VRAM, then refill the lender."""
        loan = self._loan
        if loan is None or self._releasing:
            return
        self._releasing = True
        try:
            busy = [name for name in loan.borrowers if self.active_count(name) > 0]
            if busy and not await self._wait_idle(
                busy, self._settings.lease_wait_seconds
            ):
                logger.warning(
                    "Returning VRAM lent by '%s' (%s) while %s still have "
                    "requests in flight: the big model has priority",
                    loan.lender,
                    reason,
                    busy,
                )
            for name in list(loan.borrowers):
                await self._unload_by_name(name)
            # After the last stop a grow-back may succeed even if its
            # response is lost. Never spend the old loan again.
            self._loan = None
            await self._refill(loan.lender, reason=reason)
        finally:
            self._releasing = False

    async def _refill(
        self, lender: str, reason: str, budget: Optional[float] = None
    ) -> bool:
        """Grow the lender's expert pool back; retry 503s while a guest exits."""
        backend = self._instances.get(lender)
        state = await self._state.get(lender)
        if (
            backend is None
            or state is None
            or state.status != ModelStatus.loaded
            or state.port is None
            or not backend.supports_vram_lease
        ):
            return False
        port = state.port
        self._pending_refill = lender
        self._next_refill_attempt = 0.0
        budget = _REFILL_BUDGET_SECONDS if budget is None else budget
        deadline = time.monotonic() + budget
        while (remaining := deadline - time.monotonic()) > 0:
            try:
                async with asyncio.timeout(remaining):
                    result = await backend.vram_lease_reserve(
                        port, 0, timeout=min(remaining, _REFILL_HTTP_TIMEOUT)
                    )
                if result.is_full:
                    self._pending_refill = None
                    self._lender_capacity[lender] = (
                        result.expert_cache_full_mib,
                        result.floor_mib,
                    )
                    logger.info(
                        "VRAM returned to '%s' (%s): expert pool back to %d MiB "
                        "in %s ms",
                        lender,
                        reason,
                        result.expert_cache_mib,
                        result.applied_ms,
                    )
                    return True
                logger.warning(
                    "'%s' is still reduced after the release (%d of %d MiB, "
                    "%d slots of %d)",
                    lender,
                    result.expert_cache_mib,
                    result.expert_cache_full_mib,
                    result.expert_slots,
                    result.expert_slots_full,
                )
            except TimeoutError:
                break
            except VramLeaseError as exc:
                if time.monotonic() >= deadline:
                    break
                if exc.kind == "vram_unavailable":
                    # A process still holds the memory. Borrowers are already
                    # gone; evict an idle GPU guest if there is one, then
                    # retry: the driver frees memory shortly after exit.
                    await self._evict_for_refill(lender)
                elif exc.status_code == 0:
                    try:
                        async with asyncio.timeout(deadline - time.monotonic()):
                            current = await self._probe_lender(backend, port, lender)
                    except TimeoutError:
                        break
                    if current is not None and current.is_full:
                        self._pending_refill = None
                        logger.info(
                            "VRAM returned to '%s' (%s): pool already full (%d MiB)",
                            lender,
                            reason,
                            current.expert_cache_mib,
                        )
                        return True
                    logger.warning(
                        "No answer to the grow-back of '%s' (%s): %s",
                        lender,
                        reason,
                        exc,
                    )
                else:
                    logger.error(
                        "'%s' refused the grow-back (%s): %s", lender, reason, exc
                    )
                    break
            if time.monotonic() >= deadline:
                break
            await asyncio.sleep(min(_REFILL_RETRY_DELAY, deadline - time.monotonic()))

        self._pending_refill = lender
        self._next_refill_attempt = time.monotonic() + _REFILL_RETRY_BACKOFF_SECONDS
        logger.warning(
            "Could not refill '%s' in %.0fs (%s); it keeps serving at the "
            "reduced pool and the grow-back is retried in %.0fs",
            lender,
            budget,
            reason,
            _REFILL_RETRY_BACKOFF_SECONDS,
        )
        return False

    async def _evict_for_refill(self, lender: str) -> bool:
        """Unload the most recent idle GPU guest so the lender can refill."""
        for m in sorted(await self._state.get_loaded(), key=lambda m: -m.load_order):
            if m.name == lender or m.vram_mb <= 0 or self.active_count(m.name) > 0:
                continue
            if self._lane_of(m.name) in (Lane.big, Lane.cpu):
                continue
            logger.info("Evicting '%s' so '%s' can take its VRAM back", m.name, lender)
            await self._unload_by_name(m.name)
            return True
        return False

    async def _forget_borrower(self, name: str) -> None:
        """Drop *name* from the loan; return the VRAM when nobody uses it."""
        loan = self._loan
        if loan is None:
            return
        loan.borrowers.pop(name, None)
        if loan.borrowers or self._releasing or self.active_count(loan.lender):
            return
        if self._admitting is not None and self._admitting != name:
            # Another guest is being admitted and may reuse the loan; the
            # scheduler returns it if that guest does not take it.
            return
        await self._release_loan(f"last borrower '{name}' is gone")

    # -- load / unload ---------------------------------------------------

    async def _load(self, model: ModelConfig, backend: Backend) -> int:
        if isinstance(backend, InProcessBackend):
            port = 0
        else:
            reserved = {m.port for m in await self._resident() if m.port is not None}
            reserved.add(self._settings.server.port)
            port = await self._ports.allocate(reserved)
        load_order = await self._state.next_load_order()
        await self._state.set_loading(
            model.name, model.backend.value, self._total_vram_mb(model)
        )
        self._instances[model.name] = backend
        try:
            await backend.start(model, port)
            if isinstance(backend, SubprocessBackend) and backend.pid:
                await self._state.record_process(model.name, backend.pid, port)
            timeout = backend.ready_timeout_seconds or (
                _READY_TIMEOUT_TRANSCRIPTION
                if model.model_type == ModelType.transcription
                else _READY_TIMEOUT
            )
            if not await backend.is_ready(port, model, timeout) or backend.has_exited:
                raise RuntimeError(
                    f"Backend for model '{model.name}' did not become ready."
                )
            await self._state.set_loaded(model.name, backend.pid or 0, port, load_order)
        except BaseException as exc:
            await self._stop_backend(model.name, failed_load=True)
            if not isinstance(exc, Exception):
                raise
            raise RuntimeError(
                f"Failed to start backend for '{model.name}': {exc}"
            ) from exc

        logger.info(
            "Model '%s' loaded on port %d (PID %s, VRAM %d MB%s)",
            model.name,
            port,
            backend.pid,
            self._total_vram_mb(model),
            f" + {model.draft_model_vram_mb} MB draft"
            if model.draft_model_vram_mb
            else "",
        )
        return port

    async def _unload_by_name(self, model_name: str) -> None:
        state = await self._state.get(model_name)
        if state is None or state.status not in (
            ModelStatus.loaded,
            ModelStatus.unloading,
        ):
            return

        if model_name not in self._instances and self._pid_exists(state.pid):
            raise RuntimeError(
                f"Cannot verify the process for '{model_name}' (PID {state.pid})."
            )

        loan = self._loan
        if loan is not None and loan.lender == model_name:
            # The lender is going away, and with it the memory its guests run
            # on: unload them first so their processes have exited before
            # whatever replaces the lender allocates.
            self._releasing = True
            try:
                for borrower in list(loan.borrowers):
                    await self._unload_by_name(borrower)
            finally:
                self._releasing = False
            logger.info("Unloading '%s' together with the VRAM it had lent", model_name)

        await self._stop_backend(model_name)

    async def _stop_backend(
        self, model_name: str, *, failed_load: bool = False
    ) -> None:
        # Keep the lifecycle lock until the process and ledger agree, even
        # when the scheduler or the requesting task is cancelled mid-stop.
        with anyio.CancelScope(shield=True):
            task = asyncio.create_task(self._finish_stop(model_name, failed_load))
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                await task
                raise

    async def _finish_stop(self, model_name: str, failed_load: bool) -> None:
        backend = self._instances.get(model_name)
        # A failed load can be caused by a database write error. Stop its
        # process before attempting any further writes in that case.
        if not failed_load:
            await self._state.set_unloading(model_name)
        if backend is not None:
            try:
                await backend.stop()
            except Exception as exc:
                if failed_load:
                    await self._state.set_unloading(model_name)
                raise RuntimeError(
                    f"Failed to stop backend for '{model_name}': {exc}"
                ) from exc

        if failed_load:
            await self._state.set_error(model_name)
        else:
            await self._state.set_unloaded(model_name)
        self._instances.pop(model_name, None)
        if self.is_lending(model_name):
            self._loan = None
        if self._pending_refill == model_name:
            self._pending_refill = None
            self._next_refill_attempt = 0.0
        self._lender_capacity.pop(model_name, None)
        await self._forget_borrower(model_name)
        logger.info("Model '%s' unloaded", model_name)
