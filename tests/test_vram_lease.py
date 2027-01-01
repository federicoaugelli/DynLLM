"""VRAM loans between a ``lane: big`` model and its guests (dynllm/core/leases.py)."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import httpx
import pytest

import dynllm.backends.neutronstar as neutronstar_module
import dynllm.core.leases as leases_module
import dynllm.core.vram_manager as vram_manager_module
from dynllm.backends.base import Backend, SubprocessBackend
from dynllm.core.config import (
    BackendType,
    Lane,
    LeaseRelease,
    ModelConfig,
    ModelType,
    Settings,
)
from dynllm.core.leases import (
    LeaseBusyError,
    VramLeaseError,
    VramLeaseState,
    read_mem_available_mb,
)
from dynllm.core.scheduler import IdleScheduler
from dynllm.core.vram_manager import VRAMManager
from dynllm.db.models import ModelState, ModelStatus

# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeState:
    """In-memory stand-in for StateManager (only what VRAMManager calls)."""

    def __init__(self) -> None:
        self.rows: dict[str, ModelState] = {}
        self.events: list[str] = []

    def _row(self, name: str) -> ModelState:
        return self.rows.setdefault(name, ModelState(name=name))

    async def get(self, name: str) -> Optional[ModelState]:
        return self.rows.get(name)

    async def get_all(self) -> list[ModelState]:
        return list(self.rows.values())

    async def get_loaded(self) -> list[ModelState]:
        return [r for r in self.rows.values() if r.status == ModelStatus.loaded]

    async def total_loaded_vram(self) -> int:
        return sum(r.vram_mb for r in await self.get_loaded())

    async def next_load_order(self) -> int:
        return max((r.load_order for r in self.rows.values()), default=0) + 1

    async def set_loading(self, name: str, backend: str, vram_mb: int) -> None:
        row = self._row(name)
        row.status, row.backend, row.vram_mb = ModelStatus.loading, backend, vram_mb

    async def set_loaded(self, name: str, pid: int, port: int, load_order: int) -> None:
        self._row(name).mark_loaded(pid, port, load_order)

    async def set_unloading(self, name: str) -> None:
        self._row(name).status = ModelStatus.unloading
        self.events.append(f"unloading:{name}")

    async def set_unloaded(self, name: str) -> None:
        self._row(name).mark_unloaded()
        self.events.append(f"unloaded:{name}")

    async def set_error(self, name: str) -> None:
        self._row(name).mark_error()

    async def touch(self, name: str) -> None:
        if name in self.rows:
            self.rows[name].touch()

    def loaded(self) -> set[str]:
        return {r.name for r in self.rows.values() if r.status == ModelStatus.loaded}

    def age(self, name: str, seconds: float) -> None:
        """Pretend the model was last used *seconds* ago."""
        self.rows[name].last_used_at = datetime.now(timezone.utc) - timedelta(
            seconds=seconds
        )


class FakeBackend(Backend):
    """Lender backend whose expert pool shrinks in 1 GiB chunks like ns-server."""

    supports_vram_lease = True

    def __init__(self, *, full_mib: int = 8601, floor_mib: int = 1023) -> None:
        self.full_mib = full_mib
        self.floor_mib = floor_mib
        self.chunk_mib = 1024
        self.cache_mib = full_mib
        self.reserve_mib = 0
        self.calls: list[tuple[str, Optional[int]]] = []
        self.scripts: list[object] = []  # exceptions raised by the next calls
        self.stopped = False
        self.fail_loads: set[str] = set()

    @property
    def backend_type(self) -> BackendType:
        return BackendType.neutronstar

    @property
    def pid(self) -> Optional[int]:
        return 4242

    async def start(self, model: ModelConfig, port: int) -> None:
        pass

    async def stop(self) -> None:
        self.stopped = True

    async def is_ready(self, port: int, model: ModelConfig, timeout: float) -> bool:
        return model.name not in self.fail_loads

    def state(self, freed_mib: int = 0, applied_ms: int = 1) -> VramLeaseState:
        slots_full = 3289
        slots = round(slots_full * self.cache_mib / self.full_mib)
        return VramLeaseState(
            reserve_mib=self.reserve_mib,
            loan_active=self.cache_mib < self.full_mib,
            expert_slots=slots,
            expert_slots_full=slots_full,
            expert_cache_mib=self.cache_mib,
            expert_cache_full_mib=self.full_mib,
            loaned_mib=self.full_mib - self.cache_mib,
            freed_mib=freed_mib,
            floor_mib=self.floor_mib,
            at_floor=self.cache_mib == self.floor_mib
            and self.reserve_mib > self.full_mib - self.floor_mib,
            applied_ms=applied_ms,
        )

    def _maybe_fail(self) -> None:
        if self.scripts:
            item = self.scripts.pop(0)
            if isinstance(item, Exception):
                raise item

    async def vram_lease_state(
        self, port: int, timeout: float = 5.0
    ) -> Optional[VramLeaseState]:
        self.calls.append(("GET", None))
        self._maybe_fail()
        return self.state(applied_ms=0)

    async def vram_lease_reserve(
        self, port: int, reserve_mib: int, timeout: float = 5.0
    ) -> VramLeaseState:
        self.calls.append(("POST", reserve_mib))
        self._maybe_fail()
        before = self.cache_mib
        if reserve_mib == 0:
            self.cache_mib = self.full_mib
        else:
            wanted = self.full_mib - reserve_mib
            if wanted <= self.floor_mib:
                self.cache_mib = self.floor_mib
            else:
                self.cache_mib = max(
                    self.floor_mib, (wanted // self.chunk_mib) * self.chunk_mib
                )
        self.reserve_mib = reserve_mib
        return self.state(freed_mib=max(0, before - self.cache_mib))


class LeaseManager(VRAMManager):
    """VRAMManager with the process launching replaced by the fakes above."""

    def __init__(
        self, settings: Settings, state: FakeState, lender: Optional[FakeBackend] = None
    ) -> None:
        super().__init__(settings, state)
        self._lender_backend = lender or FakeBackend()
        self.fail_loads: set[str] = set()

        self._registry.create = self._fake_backend
        self._ports._available = lambda port: True

    def _fake_backend(self, kind: BackendType) -> FakeBackend:
        if kind == BackendType.neutronstar:
            return self._lender_backend
        backend = FakeBackend()
        backend.fail_loads = self.fail_loads
        return backend


def _lender(vram_mb: int = 15000, **extra) -> ModelConfig:
    return ModelConfig(
        name="big",
        path=Path("/models/nemochonk"),
        backend=BackendType.neutronstar,
        vram_mb=vram_mb,
        lane="big",
        lease="neutronstar",
        **extra,
    )


def _guest(name: str = "ocr", vram_mb: int = 2500, **extra) -> ModelConfig:
    return ModelConfig(
        name=name,
        path=Path(f"/models/{name}"),
        backend=BackendType.openvino,
        model_type=ModelType.ocr,
        vram_mb=vram_mb,
        **extra,
    )


def _settings(
    models: list[ModelConfig],
    total_vram_mb: int = 15000,
    lease_wait_seconds: float = 0.3,
    **extra,
) -> Settings:
    return Settings(
        enabled_backends=[BackendType.neutronstar, BackendType.openvino],
        models=models,
        total_vram_mb=total_vram_mb,
        lease_wait_seconds=lease_wait_seconds,
        **extra,
    )


def _posts(backend: FakeBackend) -> list[Optional[int]]:
    return [arg for method, arg in backend.calls if method == "POST"]


@pytest.fixture
def fast_refill(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vram_manager_module, "_REFILL_RETRY_DELAY", 0.01)
    monkeypatch.setattr(vram_manager_module, "_REFILL_BUDGET_SECONDS", 0.2)
    monkeypatch.setattr(vram_manager_module, "_REFILL_RETRY_BUDGET_SECONDS", 0.2)


# ---------------------------------------------------------------------------
# Admission: a guest borrows instead of evicting the big model
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_guest_borrows_from_idle_lender() -> None:
    lender, ocr = _lender(), _guest()
    state, backend = FakeState(), FakeBackend()
    manager = LeaseManager(_settings([lender, ocr]), state, backend)

    await manager.ensure_loaded(lender)
    port = await manager.ensure_loaded(ocr)

    loan = manager.active_loan()
    assert loan is not None
    assert loan.lender == "big"
    assert loan.borrowers == {"ocr": 2500}
    assert state.loaded() == {"big", "ocr"}
    assert backend.calls == [("POST", 2500)]
    # 8601 - 2500 = 6101 MiB wanted -> rounded down to five 1 GiB chunks.
    assert loan.loaned_mib == 8601 - 5 * 1024 == 3481
    assert port == 9101

    summary = await manager.vram_summary()
    assert summary["free_mb"] == 3481 - 2500
    assert summary["loaned_mb"] == 3481
    assert summary["loan"]["borrowers"] == {"ocr": 2500}


@pytest.mark.asyncio
async def test_guest_that_fits_in_free_vram_does_not_borrow() -> None:
    lender, ocr = _lender(vram_mb=10000), _guest()
    state, backend = FakeState(), FakeBackend()
    manager = LeaseManager(_settings([lender, ocr]), state, backend)

    await manager.ensure_loaded(lender)
    await manager.ensure_loaded(ocr)

    assert backend.calls == []
    assert manager.active_loan() is None
    assert state.loaded() == {"big", "ocr"}


@pytest.mark.asyncio
async def test_busy_lender_gives_retry_later_and_is_not_evicted() -> None:
    lender, ocr = _lender(), _guest()
    state, backend = FakeState(), FakeBackend()
    manager = LeaseManager(_settings([lender, ocr]), state, backend)
    await manager.ensure_loaded(lender)
    await manager.increment_active("big")  # a generation is in flight

    with pytest.raises(LeaseBusyError, match="still generating") as exc_info:
        await manager.ensure_loaded(ocr)

    assert exc_info.value.retry_after == 5.0
    assert backend.calls == []
    assert state.loaded() == {"big"}
    assert manager.active_loan() is None


@pytest.mark.asyncio
async def test_second_guest_borrows_more_on_the_same_loan() -> None:
    lender, ocr, asr = _lender(), _guest(), _guest("asr", vram_mb=1500)
    state, backend = FakeState(), FakeBackend()
    manager = LeaseManager(_settings([lender, ocr, asr]), state, backend)

    await manager.ensure_loaded(lender)
    await manager.ensure_loaded(ocr)
    await manager.ensure_loaded(asr)

    loan = manager.active_loan()
    assert loan is not None
    assert loan.borrowers == {"ocr": 2500, "asr": 1500}
    # 2500 first; then 981 MiB were still free, so 1500 - 981 = 519 more
    # were needed on top of the 3481 already lent.
    assert _posts(backend) == [2500, 3481 + 1500 - 981]
    assert state.loaded() == {"big", "ocr", "asr"}


@pytest.mark.asyncio
async def test_loan_is_never_taken_below_the_lender_floor() -> None:
    lender, flux = _lender(), _guest("flux", vram_mb=10000)
    state, backend = FakeState(), FakeBackend()
    manager = LeaseManager(_settings([lender, flux]), state, backend)
    await manager.ensure_loaded(lender)

    with pytest.raises(LeaseBusyError, match="can lend at most 7578 MB") as exc_info:
        await manager.ensure_loaded(flux)

    assert exc_info.value.retry_after == 30.0
    # The pool went to its floor for nothing, so it was refilled at once.
    assert _posts(backend) == [10000, 0]
    assert backend.cache_mib == 8601
    assert manager.active_loan() is None
    assert state.loaded() == {"big"}


@pytest.mark.asyncio
async def test_lender_refusing_the_loan_is_an_error_not_an_eviction() -> None:
    lender, ocr = _lender(), _guest()
    state, backend = FakeState(), FakeBackend()
    manager = LeaseManager(_settings([lender, ocr]), state, backend)
    await manager.ensure_loaded(lender)
    backend.scripts.append(
        VramLeaseError("unsupported", status_code=409, kind="loan_unsupported")
    )

    with pytest.raises(RuntimeError, match="refused the VRAM loan"):
        await manager.ensure_loaded(ocr)

    assert state.loaded() == {"big"}
    assert manager.active_loan() is None


@pytest.mark.asyncio
async def test_unanswered_loan_request_is_read_back_then_retried() -> None:
    lender, ocr = _lender(), _guest()
    state, backend = FakeState(), FakeBackend()
    manager = LeaseManager(_settings([lender, ocr]), state, backend)
    await manager.ensure_loaded(lender)
    # The POST times out, the state read-back has no answer either.
    backend.scripts.extend(
        [
            VramLeaseError("timed out", kind="transport"),
            VramLeaseError("timed out", kind="transport"),
        ]
    )

    with pytest.raises(LeaseBusyError, match="did not answer"):
        await manager.ensure_loaded(ocr)

    assert [method for method, _ in backend.calls] == ["POST", "GET"]
    assert state.loaded() == {"big"}


# ---------------------------------------------------------------------------
# Who is evicted: guests LIFO, never the lender; big models without a lease
# keep the full-unload behaviour
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_second_guest_borrows_more_instead_of_evicting_the_first() -> None:
    lender, ocr, flux = _lender(), _guest(), _guest("flux", vram_mb=3000)
    state, backend = FakeState(), FakeBackend()
    manager = LeaseManager(_settings([lender, ocr, flux]), state, backend)

    await manager.ensure_loaded(lender)
    await manager.ensure_loaded(ocr)
    await manager.ensure_loaded(flux)

    loan = manager.active_loan()
    assert loan is not None
    # Both guests stay: 981 MiB were still free, so 2019 MiB more were asked
    # on top of the 3481 MiB already lent (chunk-rounded to 5529).
    assert loan.borrowers == {"ocr": 2500, "flux": 3000}
    assert state.loaded() == {"big", "ocr", "flux"}
    assert _posts(backend) == [2500, 3481 + 2019]
    assert loan.loaned_mib == 8601 - 3 * 1024 == 5529


@pytest.mark.asyncio
async def test_guest_evicts_other_guests_once_the_lender_is_at_its_floor() -> None:
    lender, ocr = _lender(), _guest()
    flux = _guest("flux", vram_mb=7000)  # needs more than the floor leaves
    state, backend = FakeState(), FakeBackend()
    manager = LeaseManager(_settings([lender, ocr, flux]), state, backend)

    await manager.ensure_loaded(lender)
    await manager.ensure_loaded(ocr)
    await manager.ensure_loaded(flux)

    loan = manager.active_loan()
    assert loan is not None
    assert loan.borrowers == {"flux": 7000}
    assert state.loaded() == {"big", "flux"}
    # ocr gave way; the loan it used was kept for flux instead of being
    # refilled and borrowed again. The reserve is absolute: 7000 MiB handed
    # back in total, on top of nothing.
    assert state.events.count("unloaded:ocr") == 1
    assert _posts(backend) == [2500, 7000]
    assert backend.cache_mib == 1024  # one 1 GiB chunk left; 7577 MiB lent


@pytest.mark.asyncio
async def test_guest_unloads_a_big_model_that_cannot_lend() -> None:
    qwen = ModelConfig(
        name="qwen",
        path=Path("/models/qwen4"),
        backend=BackendType.strata,
        vram_mb=14500,
        lane=Lane.big,
    )
    ocr = _guest()
    settings = _settings([qwen, ocr])
    settings.enabled_backends.append(BackendType.strata)
    state, backend = FakeState(), FakeBackend()
    manager = LeaseManager(settings, state, backend)

    await manager.ensure_loaded(qwen)
    await manager.ensure_loaded(ocr)

    assert state.loaded() == {"ocr"}
    assert "unloaded:qwen" in state.events
    assert backend.calls == []


@pytest.mark.asyncio
async def test_big_model_taking_the_gpu_unloads_the_lender_and_its_guests() -> None:
    lender, ocr = _lender(), _guest()
    qwen = ModelConfig(
        name="qwen",
        path=Path("/models/qwen4"),
        backend=BackendType.strata,
        vram_mb=14500,
        lane=Lane.big,
    )
    settings = _settings([lender, ocr, qwen])
    settings.enabled_backends.append(BackendType.strata)
    state, backend = FakeState(), FakeBackend()
    manager = LeaseManager(settings, state, backend)

    await manager.ensure_loaded(lender)
    await manager.ensure_loaded(ocr)
    await manager.ensure_loaded(qwen)

    assert state.loaded() == {"qwen"}
    # The guests go first (their VRAM is the lender's), then the lender; no
    # time is wasted refilling a pool that is about to be unloaded.
    assert state.events.index("unloaded:ocr") < state.events.index("unloaded:big")
    assert _posts(backend) == [2500]
    assert manager.active_loan() is None


# ---------------------------------------------------------------------------
# Release: big-model request, lease_hold, load failure, manual unload
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_big_model_request_releases_the_loan_before_forwarding() -> None:
    lender, ocr = _lender(), _guest()
    state, backend = FakeState(), FakeBackend()
    manager = LeaseManager(_settings([lender, ocr]), state, backend)
    await manager.ensure_loaded(lender)
    await manager.ensure_loaded(ocr)
    guest_backend = manager.get_instance("ocr")
    assert isinstance(guest_backend, FakeBackend)

    port = await manager.ensure_loaded(lender)

    assert port == 9100
    assert guest_backend.stopped  # the process exited before the refill
    assert _posts(backend) == [2500, 0]
    assert backend.cache_mib == 8601
    assert manager.active_loan() is None
    assert state.loaded() == {"big"}

    # The next big request does not talk to the engine again.
    await manager.ensure_loaded(lender)
    assert len(backend.calls) == 2


@pytest.mark.asyncio
async def test_release_waits_for_a_busy_guest_up_to_the_wait_budget() -> None:
    lender, ocr = _lender(), _guest()
    state, backend = FakeState(), FakeBackend()
    manager = LeaseManager(
        _settings([lender, ocr], lease_wait_seconds=5.0), state, backend
    )
    await manager.ensure_loaded(lender)
    await manager.ensure_loaded(ocr)
    guest_backend = manager.get_instance("ocr")
    assert isinstance(guest_backend, FakeBackend)
    await manager.increment_active("ocr")  # a transcription is in flight

    release = asyncio.create_task(manager.ensure_loaded(lender))
    await asyncio.sleep(0.1)
    assert not release.done()  # the big request waits for the guest
    assert not guest_backend.stopped

    await manager.decrement_active("ocr")
    port = await release

    assert port == 9100
    assert guest_backend.stopped
    assert _posts(backend) == [2500, 0]


@pytest.mark.asyncio
async def test_release_goes_ahead_when_the_guest_never_goes_idle() -> None:
    lender, ocr = _lender(), _guest()
    state, backend = FakeState(), FakeBackend()
    manager = LeaseManager(
        _settings([lender, ocr], lease_wait_seconds=0.1), state, backend
    )
    await manager.ensure_loaded(lender)
    await manager.ensure_loaded(ocr)
    await manager.increment_active("ocr")  # never finishes

    await manager.ensure_loaded(lender)

    assert state.loaded() == {"big"}  # the big model has priority
    assert _posts(backend) == [2500, 0]


@pytest.mark.asyncio
async def test_refill_retries_after_503_until_the_guest_memory_is_free(
    fast_refill: None,
) -> None:
    lender, ocr = _lender(), _guest()
    state, backend = FakeState(), FakeBackend()
    manager = LeaseManager(_settings([lender, ocr]), state, backend)
    await manager.ensure_loaded(lender)
    await manager.ensure_loaded(ocr)
    backend.scripts.append(
        VramLeaseError("grow needs 4159 MiB", status_code=503, kind="vram_unavailable")
    )

    await manager.ensure_loaded(lender)

    assert _posts(backend) == [2500, 0, 0]
    assert backend.cache_mib == 8601
    assert manager._pending_refill is None


@pytest.mark.asyncio
async def test_failed_refill_keeps_serving_and_is_retried_later(
    fast_refill: None,
) -> None:
    lender, ocr = _lender(), _guest()
    state, backend = FakeState(), FakeBackend()
    manager = LeaseManager(_settings([lender, ocr]), state, backend)
    await manager.ensure_loaded(lender)
    await manager.ensure_loaded(ocr)

    def refuse_forever() -> None:
        backend.scripts.extend(
            VramLeaseError("busy", status_code=503, kind="vram_unavailable")
            for _ in range(50)
        )

    refuse_forever()
    port = await manager.ensure_loaded(lender)  # forwarded anyway, slower

    assert port == 9100
    assert state.loaded() == {"big"}
    assert manager.active_loan() is None
    assert manager._pending_refill == "big"
    assert backend.cache_mib == 5120  # still shrunk, still consistent
    posts_after_failure = len(_posts(backend))

    # Within the backoff window a lender request is served without waiting.
    refuse_forever()
    await manager.ensure_loaded(lender)
    assert len(_posts(backend)) == posts_after_failure
    assert manager._pending_refill == "big"

    # After it, a bounded retry: a failure keeps the model usable...
    manager._next_refill_attempt = 0.0
    await manager.ensure_loaded(lender)
    assert len(_posts(backend)) > posts_after_failure
    assert manager._pending_refill == "big"

    # ...and a success clears the pending refill for good.
    manager._next_refill_attempt = 0.0
    backend.scripts.clear()
    await manager.ensure_loaded(lender)
    assert backend.cache_mib == 8601
    assert manager._pending_refill is None
    calls_now = len(backend.calls)
    await manager.ensure_loaded(lender)
    assert len(backend.calls) == calls_now


@pytest.mark.asyncio
async def test_guest_load_failure_returns_the_loan() -> None:
    lender, ocr = _lender(), _guest()
    state, backend = FakeState(), FakeBackend()
    manager = LeaseManager(_settings([lender, ocr]), state, backend)
    await manager.ensure_loaded(lender)
    manager.fail_loads.add("ocr")

    with pytest.raises(RuntimeError, match="did not become ready"):
        await manager.ensure_loaded(ocr)

    assert _posts(backend) == [2500, 0]
    assert backend.cache_mib == 8601
    assert manager.active_loan() is None
    assert state.rows["ocr"].status == ModelStatus.error


@pytest.mark.asyncio
async def test_failed_admission_after_evicting_a_borrower_returns_the_loan() -> None:
    lender, ocr = _lender(), _guest()
    flux = _guest("flux", vram_mb=12000)  # more than the lender can ever lend
    state, backend = FakeState(), FakeBackend()
    manager = LeaseManager(_settings([lender, ocr, flux]), state, backend)
    await manager.ensure_loaded(lender)
    await manager.ensure_loaded(ocr)

    with pytest.raises(RuntimeError, match="Not enough VRAM"):
        await manager.ensure_loaded(flux)

    assert state.loaded() == {"big"}
    assert _posts(backend) == [2500, 0]
    assert manager.active_loan() is None


@pytest.mark.asyncio
async def test_unloading_the_last_borrower_returns_the_loan() -> None:
    lender, ocr = _lender(), _guest()
    state, backend = FakeState(), FakeBackend()
    manager = LeaseManager(_settings([lender, ocr]), state, backend)
    await manager.ensure_loaded(lender)
    await manager.ensure_loaded(ocr)

    await manager.unload("ocr")

    assert _posts(backend) == [2500, 0]
    assert manager.active_loan() is None
    assert state.loaded() == {"big"}


@pytest.mark.asyncio
async def test_idle_release_mode_keeps_the_guests_while_the_big_model_answers() -> None:
    lender, ocr = _lender(lease_release="idle"), _guest()
    state, backend = FakeState(), FakeBackend()
    manager = LeaseManager(_settings([lender, ocr]), state, backend)
    await manager.ensure_loaded(lender)
    await manager.ensure_loaded(ocr)

    await manager.ensure_loaded(lender)
    await manager.ensure_loaded(lender)

    assert _posts(backend) == [2500]  # no refill between big requests
    assert state.loaded() == {"big", "ocr"}
    assert manager.active_loan() is not None


# ---------------------------------------------------------------------------
# lease_hold expiry (idle scheduler) and restart reconciliation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_loan_is_returned_after_lease_hold_without_guest_requests() -> None:
    lender, ocr = _lender(), _guest()
    state, backend = FakeState(), FakeBackend()
    manager = LeaseManager(
        _settings([lender, ocr], lease_hold_seconds=60), state, backend
    )
    await manager.ensure_loaded(lender)
    await manager.ensure_loaded(ocr)

    state.age("ocr", 30)
    await manager.release_expired_loans()
    assert manager.active_loan() is not None

    state.age("ocr", 90)
    await manager.release_expired_loans()

    assert _posts(backend) == [2500, 0]
    assert state.loaded() == {"big"}


@pytest.mark.asyncio
async def test_loan_outlives_its_hold_while_a_guest_request_is_in_flight() -> None:
    lender, ocr = _lender(), _guest()
    state, backend = FakeState(), FakeBackend()
    manager = LeaseManager(
        _settings([lender, ocr], lease_hold_seconds=60), state, backend
    )
    await manager.ensure_loaded(lender)
    await manager.ensure_loaded(ocr)
    state.age("ocr", 600)
    await manager.increment_active("ocr")

    await manager.release_expired_loans()
    assert manager.active_loan() is not None

    await manager.decrement_active("ocr")
    await manager.release_expired_loans()
    assert manager.active_loan() is None


@pytest.mark.asyncio
async def test_per_guest_lease_hold_overrides_the_global_one() -> None:
    lender, ocr = _lender(), _guest(lease_hold=10)
    state, backend = FakeState(), FakeBackend()
    manager = LeaseManager(
        _settings([lender, ocr], lease_hold_seconds=600), state, backend
    )
    await manager.ensure_loaded(lender)
    await manager.ensure_loaded(ocr)

    state.age("ocr", 30)
    await manager.release_expired_loans()

    assert _posts(backend) == [2500, 0]


def test_scheduler_checks_lease_holds_more_often_when_a_lender_exists() -> None:
    settings = _settings([_lender(), _guest()], lease_hold_seconds=12)
    scheduler = IdleScheduler(
        VRAMManager(settings, FakeState()), FakeState(), 300, settings
    )
    assert scheduler._check_interval == 4.0

    plain = _settings([_guest()])
    scheduler = IdleScheduler(VRAMManager(plain, FakeState()), FakeState(), 300, plain)
    assert scheduler._check_interval == 30.0


@pytest.mark.asyncio
async def test_guest_idle_timeout_without_a_loan() -> None:
    cpu = _guest("cpu", vram_mb=0, target_device="CPU", unload_time=30)
    gpu = _guest("gpu", target_device="GPU", unload_time=30, lease_hold=15)
    settings = _settings([cpu, gpu])
    state = FakeState()
    manager = LeaseManager(settings, state)
    scheduler = IdleScheduler(manager, state, 600, settings)
    await manager.ensure_loaded(cpu)
    await manager.ensure_loaded(gpu)
    state.age("cpu", 31)
    state.age("gpu", 20)
    await scheduler._check_idle()
    assert state.loaded() == {"gpu"}

    state.age("gpu", 31)
    await scheduler._check_idle()
    assert not state.loaded()


@pytest.mark.asyncio
async def test_scheduler_keeps_a_lending_model_alive_past_its_idle_timeout() -> None:
    lender, ocr = _lender(), _guest()
    settings = _settings([lender, ocr], lease_hold_seconds=600)
    state, backend = FakeState(), FakeBackend()
    manager = LeaseManager(settings, state, backend)
    await manager.ensure_loaded(lender)
    await manager.ensure_loaded(ocr)
    state.age("big", 1000)  # idle for longer than idle_timeout_seconds
    scheduler = IdleScheduler(manager, state, 300, settings)

    await scheduler._check_idle()

    # The guests are recent, so the loan stays and the lender counts as in use.
    assert state.loaded() == {"big", "ocr"}
    assert backend.calls == [("POST", 2500)]


@pytest.mark.asyncio
async def test_scheduler_returns_expired_loans_then_applies_idle_timeout() -> None:
    lender, ocr = _lender(), _guest()
    settings = _settings([lender, ocr], lease_hold_seconds=60)
    state, backend = FakeState(), FakeBackend()
    manager = LeaseManager(settings, state, backend)
    await manager.ensure_loaded(lender)
    await manager.ensure_loaded(ocr)
    state.age("ocr", 600)
    state.age("big", 1000)
    scheduler = IdleScheduler(manager, state, 300, settings)

    await scheduler._check_idle()

    # The loan is returned first; with no guest left the lender is just an
    # idle model and goes away like any other.
    assert _posts(backend) == [2500, 0]
    assert state.loaded() == set()


@pytest.mark.asyncio
async def test_scheduler_unloads_a_lender_once_it_no_longer_lends() -> None:
    lender = _lender()
    settings = _settings([lender])
    state, backend = FakeState(), FakeBackend()
    manager = LeaseManager(settings, state, backend)
    await manager.ensure_loaded(lender)
    state.age("big", 1000)
    scheduler = IdleScheduler(manager, state, 300, settings)

    await scheduler._check_idle()

    assert state.loaded() == set()


@pytest.mark.asyncio
async def test_restart_reconciliation_refills_a_reduced_pool() -> None:
    lender = _lender()
    state, backend = FakeState(), FakeBackend()
    manager = LeaseManager(_settings([lender]), state, backend)
    # A previous DynLLM process lent VRAM and died; the engine survived.
    await state.set_loaded("big", 4242, 9100, 1)
    manager._instances["big"] = backend
    backend.cache_mib, backend.reserve_mib = 5120, 3481

    await manager.reconcile_leases()

    assert backend.calls == [("GET", None), ("POST", 0)]
    assert backend.cache_mib == 8601
    assert manager.active_loan() is None
    assert manager._lender_capacity["big"] == (8601, 1023)


@pytest.mark.asyncio
async def test_restart_reconciliation_reloads_a_lender_that_does_not_answer() -> None:
    lender = _lender()
    state, backend = FakeState(), FakeBackend()
    manager = LeaseManager(_settings([lender]), state, backend)
    await state.set_loaded("big", 4242, 9100, 1)
    manager._instances["big"] = backend
    backend.scripts.append(VramLeaseError("refused", kind="transport"))

    await manager.reconcile_leases()

    assert "big" not in state.loaded()
    assert state.rows["big"].status == ModelStatus.unloaded
    assert "big" not in manager._instances


@pytest.mark.asyncio
async def test_restart_reconciliation_leaves_a_full_pool_alone() -> None:
    lender = _lender()
    state, backend = FakeState(), FakeBackend()
    manager = LeaseManager(_settings([lender]), state, backend)
    await state.set_loaded("big", 4242, 9100, 1)
    manager._instances["big"] = backend

    await manager.reconcile_leases()

    assert backend.calls == [("GET", None)]


# ---------------------------------------------------------------------------
# Host RAM admission
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_guest_is_refused_when_host_ram_is_too_low(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lender, ocr = _lender(), _guest(ram_mb=3000)
    state, backend = FakeState(), FakeBackend()
    manager = LeaseManager(_settings([lender, ocr]), state, backend)
    await manager.ensure_loaded(lender)
    monkeypatch.setattr(vram_manager_module, "read_mem_available_mb", lambda: 4000)

    with pytest.raises(RuntimeError, match="Not enough host RAM"):
        await manager.ensure_loaded(ocr)

    assert backend.calls == []  # refused before any VRAM was borrowed
    assert state.loaded() == {"big"}

    monkeypatch.setattr(vram_manager_module, "read_mem_available_mb", lambda: 6000)
    await manager.ensure_loaded(ocr)
    assert state.loaded() == {"big", "ocr"}


@pytest.mark.asyncio
async def test_low_host_ram_evicts_idle_guests_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lender, ocr, asr = _lender(), _guest(), _guest("asr", vram_mb=0, ram_mb=3000)
    state, backend = FakeState(), FakeBackend()
    manager = LeaseManager(
        _settings([lender, ocr, asr], total_vram_mb=20000), state, backend
    )
    await manager.ensure_loaded(lender)
    await manager.ensure_loaded(ocr)
    # ocr holds 3 GB of host RSS; evicting it makes room for asr.
    monkeypatch.setattr(
        vram_manager_module,
        "read_mem_available_mb",
        lambda: 4000 if "ocr" in state.loaded() else 7000,
    )

    await manager.ensure_loaded(asr)

    assert state.loaded() == {"big", "asr"}
    assert "unloaded:ocr" in state.events
    assert backend.calls == []


@pytest.mark.asyncio
async def test_low_host_ram_evicts_the_most_recent_guest_whatever_its_vram(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lender, ocr = _lender(), _guest()
    guard = _guest("guard", vram_mb=0, ram_mb=500)  # tiny, but uses host RAM
    asr = _guest("asr", vram_mb=0, ram_mb=3000)
    state, backend = FakeState(), FakeBackend()
    manager = LeaseManager(
        _settings([lender, ocr, guard, asr], total_vram_mb=20000), state, backend
    )
    await manager.ensure_loaded(lender)
    await manager.ensure_loaded(ocr)
    await manager.ensure_loaded(guard)
    monkeypatch.setattr(
        vram_manager_module,
        "read_mem_available_mb",
        lambda: 4000 if "guard" in state.loaded() else 7000,
    )

    await manager.ensure_loaded(asr)

    assert state.loaded() == {"big", "ocr", "asr"}
    assert "unloaded:guard" in state.events
    assert "unloaded:ocr" not in state.events
    assert backend.calls == []


def test_read_mem_available_mb_parses_proc_meminfo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "meminfo"
    path.write_text("MemTotal:       100 kB\nMemAvailable:    6144 kB\n")
    monkeypatch.setattr(leases_module, "_MEMINFO", str(path))

    assert read_mem_available_mb() == 6

    monkeypatch.setattr(leases_module, "_MEMINFO", str(tmp_path / "missing"))
    assert read_mem_available_mb() is None


# ---------------------------------------------------------------------------
# ns-server /v1/vram client
# ---------------------------------------------------------------------------


_REAL_HTTPX_CLIENT = httpx.AsyncClient


def _mock_ns_server(
    monkeypatch: pytest.MonkeyPatch, replies: list[httpx.Response | Exception]
) -> list[httpx.Request]:
    """Route the backend's HTTP calls to canned replies; returns the requests seen."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        neutronstar_module.httpx,
        "AsyncClient",
        lambda **kwargs: _REAL_HTTPX_CLIENT(transport=transport, **kwargs),
    )
    return seen


_HEALTH = {
    "status": "ok",
    "engine": "nemochonk-compact",
    "reserve_mib": 4096,
    "loan_active": True,
    "expert_slots": 1454,
    "expert_slots_full": 3289,
    "expert_cache_mib": 4093,
    "expert_cache_full_mib": 8601,
    "loaned_mib": 4508,
    "freed_mib": 4508,
    "floor_mib": 1023,
    "at_floor": False,
    "chunks": 4,
    "pinned_host_mib": 21831,
    "include_draft": False,
    "include_prefill": False,
    "applied_ms": 0,
}


@pytest.mark.asyncio
async def test_vram_state_is_parsed_from_the_ns_server_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _mock_ns_server(monkeypatch, [httpx.Response(200, json=_HEALTH)])
    backend = neutronstar_module.NeutronStarBackend(binary="ns-server")

    state = await backend.vram_lease_state(9100)

    assert seen[0].method == "GET" and seen[0].url.path == "/v1/vram"
    assert state is not None
    assert state.loaned_mib == 4508 and state.loan_active
    assert state.is_reduced and not state.is_full
    assert state.loanable_mib == 8601 - 1023
    assert state.pinned_host_mib == 21831
    assert (state.expert_slots, state.expert_slots_full) == (1454, 3289)


@pytest.mark.asyncio
async def test_vram_reserve_posts_an_integer_reserve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _mock_ns_server(
        monkeypatch,
        [httpx.Response(200, json={**_HEALTH, "applied_ms": 3577})],
    )
    backend = neutronstar_module.NeutronStarBackend(binary="ns-server")

    state = await backend.vram_lease_reserve(9100, 4096)

    assert seen[0].method == "POST"
    assert json.loads(seen[0].content) == {"reserve_mib": 4096}
    assert state.freed_mib == 4508 and state.applied_ms == 3577

    with pytest.raises(ValueError):
        await backend.vram_lease_reserve(9100, -1)


@pytest.mark.asyncio
async def test_vram_errors_keep_the_ns_server_status_and_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = neutronstar_module.NeutronStarBackend(binary="ns-server")

    _mock_ns_server(
        monkeypatch,
        [
            httpx.Response(
                503,
                json={
                    "error": {"type": "vram_unavailable", "message": "grow needs"},
                    "expert_slots": 1454,
                    "expert_cache_mib": 4093,
                    "loan_active": False,
                },
                headers={"Retry-After": "2"},
            )
        ],
    )
    with pytest.raises(VramLeaseError) as refused:
        await backend.vram_lease_reserve(9100, 0)
    assert (refused.value.status_code, refused.value.kind) == (503, "vram_unavailable")

    _mock_ns_server(
        monkeypatch,
        [httpx.Response(409, json={"error": {"type": "loan_unsupported"}})],
    )
    with pytest.raises(VramLeaseError) as unsupported:
        await backend.vram_lease_reserve(9100, 1024)
    assert (unsupported.value.status_code, unsupported.value.kind) == (
        409,
        "loan_unsupported",
    )

    # A GET on a model without a loanable store is not an error: no lender.
    _mock_ns_server(
        monkeypatch,
        [httpx.Response(409, json={"error": {"type": "loan_unsupported"}})],
    )
    assert await backend.vram_lease_state(9100) is None


@pytest.mark.asyncio
async def test_vram_timeout_is_reported_as_no_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = neutronstar_module.NeutronStarBackend(binary="ns-server")
    _mock_ns_server(monkeypatch, [httpx.ReadTimeout("read timed out")])

    with pytest.raises(VramLeaseError) as timed_out:
        await backend.vram_lease_state(9100, timeout=1.0)

    assert timed_out.value.status_code == 0
    assert timed_out.value.kind == "transport"


def test_state_defaults_treat_missing_full_figures_as_full_pool() -> None:
    state = VramLeaseState.from_json(
        {"status": "ok", "expert_cache_mib": 8390, "expert_slots": 3140}
    )
    assert state.is_full and state.loaned_mib == 0


# ---------------------------------------------------------------------------
# CPU lane pinning
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cpu_lane_pins_the_subprocess_to_the_configured_cores() -> None:
    core = sorted(os.sched_getaffinity(0))[0]

    class _Sleeper(SubprocessBackend):
        @property
        def backend_type(self) -> BackendType:
            return BackendType.llamacpp

        def _build_command(self, model, port, workdir):
            return [sys.executable, "-c", "import time; time.sleep(30)"]

        async def is_ready(self, port, model, timeout):
            return True

    model = ModelConfig(
        name="guard",
        path=Path("/models/guard"),
        backend=BackendType.llamacpp,
        vram_mb=0,
        lane="cpu",
        cpu_cores=[core],
    )
    backend = _Sleeper(binary=sys.executable, install_hint="")
    try:
        await backend.start(model, 9199)
        assert os.sched_getaffinity(backend._proc.pid) == {core}
    finally:
        await backend.stop()


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------


def test_lease_requires_a_big_lane_and_the_matching_backend() -> None:
    with pytest.raises(ValueError, match="lease is only supported for lane=big"):
        _guest(lease="neutronstar")

    with pytest.raises(ValueError, match="lease: neutronstar requires"):
        ModelConfig(
            name="bad",
            path=Path("/models/x"),
            backend=BackendType.strata,
            vram_mb=14000,
            lane="big",
            lease="neutronstar",
        )

    with pytest.raises(ValueError, match="lane=big must declare vram_mb"):
        ModelConfig(
            name="bad",
            path=Path("/models/x"),
            backend=BackendType.neutronstar,
            vram_mb=0,
            lane="big",
        )


def test_cpu_lane_rules() -> None:
    with pytest.raises(ValueError, match="lane=cpu must declare vram_mb: 0"):
        ModelConfig(
            name="bad",
            path=Path("/models/x"),
            backend=BackendType.llamacpp,
            vram_mb=512,
            lane="cpu",
        )

    with pytest.raises(ValueError, match="cpu_cores is only supported for lane=cpu"):
        _guest(cpu_cores=[0, 1])

    cpu = ModelConfig(
        name="ok",
        path=Path("/models/x"),
        backend=BackendType.llamacpp,
        vram_mb=0,
        lane="cpu",
        cpu_cores=[2, 3],
    )
    assert cpu.lane == Lane.cpu and cpu.cpu_cores == [2, 3]


def test_lease_release_and_hold_are_scoped() -> None:
    with pytest.raises(ValueError, match="lease_hold is only supported for lane=guest"):
        _lender(lease_hold=10)

    with pytest.raises(ValueError, match="lease_release requires lease"):
        ModelConfig(
            name="bad",
            path=Path("/models/x"),
            backend=BackendType.strata,
            vram_mb=14000,
            lane="big",
            lease_release="idle",
        )

    assert _lender(lease_release="idle").lease_release == LeaseRelease.idle
    assert _lender().lease_release == LeaseRelease.request


# ---------------------------------------------------------------------------
# API surface
# ---------------------------------------------------------------------------


class _BusyVRAM:
    async def acquire(self, model):
        raise LeaseBusyError("resident model 'big' is still generating", 7)

    async def increment_active(self, name):
        pass

    async def decrement_active(self, name):
        pass


class _NoState:
    async def touch(self, name):
        pass


_LENDER_YAML = """
db_path: %(db)s
total_vram_mb: 15000
enabled_backends:
  - neutronstar
  - openvino
models:
  - name: big
    path: /models/nemochonk
    backend: neutronstar
    vram_mb: 15000
    lane: big
    lease: neutronstar
  - name: ocr
    path: /models/ocr
    backend: openvino
    model_type: ocr
    vram_mb: 2500
"""


def test_busy_lender_answers_503_with_retry_after(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from dynllm.main import create_app

    config_path = tmp_path / "config.yaml"
    config_path.write_text(_LENDER_YAML % {"db": tmp_path / "state.db"})
    app = create_app(str(config_path))
    app.state.vram_manager = _BusyVRAM()
    app.state.state_manager = _NoState()
    client = TestClient(app)

    resp = client.post(
        "/v1/chat/completions",
        json={"model": "big", "messages": [{"role": "user", "content": "hi"}]},
    )

    assert resp.status_code == 503
    assert resp.headers["retry-after"] == "7"
    assert "still generating" in resp.json()["detail"]


def test_admin_vram_shows_the_loan_and_admin_models_the_lanes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from dynllm.main import create_app

    config_path = tmp_path / "config.yaml"
    config_path.write_text(_LENDER_YAML % {"db": tmp_path / "state.db"})
    app = create_app(str(config_path))

    lender, ocr = _lender(), _guest()
    state, backend = FakeState(), FakeBackend()
    manager = LeaseManager(app.state.settings, state, backend)
    app.state.vram_manager = manager
    app.state.state_manager = state
    client = TestClient(app)

    assert client.get("/admin/vram").json()["loan"] is None

    async def load_both() -> None:
        await manager.ensure_loaded(lender)
        await manager.ensure_loaded(ocr)

    asyncio.run(load_both())

    summary = client.get("/admin/vram").json()
    assert summary["loan"]["lender"] == "big"
    assert summary["loan"]["borrowers"] == {"ocr": 2500}
    assert summary["free_mb"] == 3481 - 2500

    rows = {m["name"]: m for m in client.get("/admin/models").json()}
    assert rows["big"]["lane"] == "big"
    assert rows["ocr"]["lane"] == "guest"
    assert rows["big"]["status"] == "loaded"


@pytest.mark.asyncio
async def test_guest_using_chunk_remainder_stays_on_the_loan() -> None:
    lender, ocr, tiny = _lender(), _guest(), _guest("tiny", vram_mb=500)
    state, backend = FakeState(), FakeBackend()
    manager = LeaseManager(_settings([lender, ocr, tiny]), state, backend)
    for model in (lender, ocr, tiny):
        await manager.ensure_loaded(model)

    await manager.unload("ocr")
    assert _posts(backend) == [2500]
    assert manager.active_loan().borrowers == {"tiny": 500}

    await manager.ensure_loaded(lender)
    assert state.loaded() == {"big"}
    assert _posts(backend) == [2500, 0]


@pytest.mark.asyncio
async def test_each_borrower_expires_on_its_own_timer() -> None:
    lender, ocr, asr = _lender(), _guest(lease_hold=10), _guest("asr", lease_hold=300)
    state, backend = FakeState(), FakeBackend()
    settings = _settings([lender, ocr, asr], lease_hold_seconds=600)
    manager = LeaseManager(settings, state, backend)
    for model in (lender, ocr, asr):
        await manager.ensure_loaded(model)

    state.age("ocr", 60)
    state.age("asr", 60)
    await manager.release_expired_loans()
    assert state.loaded() == {"big", "asr"}
    assert manager.active_loan().borrowers == {"asr": 2500}
    assert _posts(backend)[-1] != 0

    state.age("asr", 301)
    await manager.release_expired_loans()
    assert state.loaded() == {"big"}
    assert _posts(backend)[-1] == 0
    assert IdleScheduler(manager, state, 300, settings)._check_interval <= 10


@pytest.mark.asyncio
async def test_failed_big_switch_preserves_busy_borrower_and_loan() -> None:
    lender, ocr = _lender(), _guest()
    other = _guest("other", vram_mb=14500, lane="big")
    state, backend = FakeState(), FakeBackend()
    manager = LeaseManager(_settings([lender, ocr, other]), state, backend)
    await manager.ensure_loaded(lender)
    await manager.ensure_loaded(ocr)
    await manager.increment_active("ocr")
    with pytest.raises(RuntimeError, match="Not enough VRAM"):
        await manager.ensure_loaded(other)

    assert state.loaded() == {"big", "ocr"}
    assert manager.active_loan().borrowers == {"ocr": 2500}
    assert (await manager.vram_summary())["pending_refill"] is None
    await manager.decrement_active("ocr")
    await manager.ensure_loaded(other)
    assert state.loaded() == {"other"}
    assert (await manager.vram_summary())["pending_refill"] is None
    assert _posts(backend) == [2500]


@pytest.mark.asyncio
@pytest.mark.parametrize("shutdown", [True, False])
async def test_stopping_lender_skips_refill(shutdown: bool) -> None:
    lender, ocr = _lender(), _guest()
    state, backend = FakeState(), FakeBackend()
    manager = LeaseManager(_settings([lender, ocr]), state, backend)
    await manager.ensure_loaded(lender)
    await manager.ensure_loaded(ocr)
    if shutdown:
        await manager.unload_all()
    else:
        await manager.unload("big")
    assert state.loaded() == set()
    assert manager.active_loan() is None
    assert _posts(backend) == [2500]


@pytest.mark.asyncio
async def test_expiry_during_lender_generation_defers_refill() -> None:
    lender, ocr = _lender(lease_release="idle"), _guest()
    state, backend = FakeState(), FakeBackend()
    manager = LeaseManager(_settings([lender, ocr]), state, backend)
    await manager.ensure_loaded(lender)
    await manager.ensure_loaded(ocr)
    await manager.increment_active("big")
    state.age("ocr", 600)
    await manager.release_expired_loans()
    assert _posts(backend) == [2500]
    await manager.decrement_active("big")
    await manager.release_expired_loans()
    assert _posts(backend) == [2500, 0]


@pytest.mark.asyncio
async def test_cpu_host_pressure_cannot_evict_a_lender(monkeypatch) -> None:
    lender, cpu = _lender(), _guest("cpu", vram_mb=0, lane="cpu", ram_mb=3000)
    state = FakeState()
    manager = LeaseManager(_settings([lender, cpu]), state)
    await manager.ensure_loaded(lender)
    monkeypatch.setattr(vram_manager_module, "read_mem_available_mb", lambda: 4000)
    with pytest.raises(RuntimeError, match="Not enough host RAM"):
        await manager.ensure_loaded(cpu)
    assert state.loaded() == {"big"}


@pytest.mark.asyncio
async def test_cancelled_loan_release_preserves_ledger(monkeypatch) -> None:
    lender, guest = _lender(), _guest()
    state, backend = FakeState(), FakeBackend()
    manager = LeaseManager(_settings([lender, guest]), state, backend)
    await manager.ensure_loaded(lender)
    await manager.ensure_loaded(guest)
    await manager.increment_active(guest.name)
    waiting = asyncio.Event()

    async def stalled(names, budget):
        waiting.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(manager, "_wait_idle", stalled)
    task = asyncio.create_task(manager.ensure_loaded(lender))
    await waiting.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert manager.active_loan().borrowers == {"ocr": 2500}
    assert _posts(backend) == [2500]
    await manager.decrement_active(guest.name)
    await manager.ensure_loaded(lender)
    assert _posts(backend) == [2500, 0]


@pytest.mark.asyncio
async def test_failed_borrower_stop_does_not_refill_or_drop_loan(monkeypatch) -> None:
    lender, guest = _lender(), _guest()
    state, backend = FakeState(), FakeBackend()
    manager = LeaseManager(_settings([lender, guest]), state, backend)
    await manager.ensure_loaded(lender)
    await manager.ensure_loaded(guest)

    async def stop_failed():
        raise OSError("still running")

    with monkeypatch.context() as patch:
        patch.setattr(manager.get_instance(guest.name), "stop", stop_failed)
        with pytest.raises(RuntimeError, match="still running"):
            await manager.ensure_loaded(lender)
    assert manager.active_loan().borrowers == {"ocr": 2500}
    assert _posts(backend) == [2500]
    await manager.ensure_loaded(lender)
    assert _posts(backend) == [2500, 0]


@pytest.mark.asyncio
@pytest.mark.parametrize("during_refill", [True, False])
async def test_cancel_after_engine_resize_never_spends_unconfirmed_vram(
    monkeypatch, during_refill
):
    lender, guest = _lender(), _guest()
    state, backend = FakeState(), FakeBackend()
    manager = LeaseManager(_settings([lender, guest]), state, backend)
    await manager.ensure_loaded(lender)
    if during_refill:
        await manager.ensure_loaded(guest)

    applied = asyncio.Event()
    real_resize = backend.vram_lease_reserve

    async def lose_answer(*args, **kwargs):
        await real_resize(*args, **kwargs)
        applied.set()
        await asyncio.Event().wait()

    with monkeypatch.context() as patch:
        patch.setattr(backend, "vram_lease_reserve", lose_answer)
        task = asyncio.create_task(
            manager.ensure_loaded(lender if during_refill else guest)
        )
        await applied.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    summary = await manager.vram_summary()
    assert summary["free_mb"] == 0
    assert summary["loan"] is None
    assert summary["pending_refill"] == "big"
    await manager.ensure_loaded(lender)
    assert backend.cache_mib == backend.full_mib
    assert (await manager.vram_summary())["pending_refill"] is None


@pytest.mark.asyncio
async def test_shutdown_stops_other_processes_even_if_one_fails(monkeypatch):
    lender, ocr, cpu = _lender(), _guest(), _guest("cpu", vram_mb=0, lane="cpu")
    state, backend = FakeState(), FakeBackend()
    manager = LeaseManager(_settings([lender, ocr, cpu]), state, backend)
    for model in (cpu, lender, ocr):
        await manager.ensure_loaded(model)

    async def stop_failed():
        raise OSError("still running")

    monkeypatch.setattr(manager.get_instance("cpu"), "stop", stop_failed)
    await manager.unload_all()
    assert manager.get_instance("cpu") is not None
    assert state.rows["cpu"].status == ModelStatus.unloading
    assert backend.stopped
    assert _posts(backend) == [2500]
    assert manager.get_instance("ocr") is None
