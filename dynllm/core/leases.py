"""
VRAM loans: bookkeeping types shared by the orchestrator and the backends.

A *loan* lets a ``lane: big`` model lend part of its GPU memory to
``lane: guest`` models without leaving the GPU itself.  The engine side is
implemented by NeutronStar (``ns-server`` ``GET/POST /v1/vram``, contract in
``/root/NeutronStar/vram_loan_spec.md`` §3); DynLLM only decides who
borrows, for how long, and when the memory goes back (§10 of the spec).

Three kinds of object live here:

``VramLeaseState``
    The engine's answer, parsed.  ``is_reduced`` is the single test the
    orchestrator needs: the pool may be smaller than at load time even when
    ``loan_active`` is false (a grow-back that failed while a guest still
    held the memory).
``Loan``
    DynLLM's own record of one active loan: the lender, the reservation it
    asked for, what the engine really gave up, and which guests are running
    on it.  Lives in memory only; after a restart the orchestrator rebuilds
    the picture from ``GET /v1/vram``.
``LeaseBusyError`` / ``VramLeaseError``
    "Retry later" and "the backend refused" conditions, kept apart so the
    API layer can answer 503 + ``Retry-After`` for the first.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

_MEMINFO = "/proc/meminfo"


class LeaseBusyError(RuntimeError):
    """The other side of a loan cannot go idle in time; retry later."""

    def __init__(self, message: str, retry_after: float = 5.0) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class VramLeaseError(RuntimeError):
    """A backend refused, or could not apply, a VRAM request."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 0,
        kind: str = "",
    ) -> None:
        super().__init__(message)
        # 0 = no HTTP answer at all (connect/read timeout, connection reset).
        self.status_code = status_code
        # ns-server's error ``type`` (loan_unsupported, vram_unavailable,
        # pool_error, invalid_request_error) or ``transport``.
        self.kind = kind


@dataclass(frozen=True)
class VramLeaseState:
    """Engine-side pool state (field names follow the ns-server JSON)."""

    reserve_mib: int = 0
    loan_active: bool = False
    expert_slots: int = 0
    expert_slots_full: int = 0
    expert_cache_mib: int = 0
    expert_cache_full_mib: int = 0
    loaned_mib: int = 0
    freed_mib: int = 0
    floor_mib: int = 0
    at_floor: bool = False
    pinned_host_mib: Optional[int] = None
    applied_ms: Optional[int] = None

    @property
    def is_full(self) -> bool:
        """Pool back at its load-time size."""
        return (
            self.expert_cache_mib >= self.expert_cache_full_mib
            and self.expert_slots >= self.expert_slots_full
        )

    @property
    def is_reduced(self) -> bool:
        """Part of the pool is given up, with or without an active loan."""
        return not self.is_full

    @property
    def loanable_mib(self) -> int:
        """Most VRAM the engine can hand back (full pool minus its floor)."""
        return max(0, self.expert_cache_full_mib - self.floor_mib)

    @classmethod
    def from_json(cls, payload: dict) -> "VramLeaseState":
        def _int(key: str, default: Optional[int] = None) -> int:
            value = payload.get(key)
            if value is None:
                return default if default is not None else 0
            return int(value)

        cache = _int("expert_cache_mib")
        slots = _int("expert_slots")
        return cls(
            reserve_mib=_int("reserve_mib"),
            loan_active=bool(payload.get("loan_active", False)),
            expert_slots=slots,
            # When the engine omits the "full" figures, assume the pool is
            # at its full size rather than reporting a phantom reduction.
            expert_slots_full=_int("expert_slots_full", slots),
            expert_cache_mib=cache,
            expert_cache_full_mib=_int("expert_cache_full_mib", cache),
            loaned_mib=_int(
                "loaned_mib", max(0, _int("expert_cache_full_mib", cache) - cache)
            ),
            freed_mib=_int("freed_mib"),
            floor_mib=_int("floor_mib"),
            at_floor=bool(payload.get("at_floor", False)),
            pinned_host_mib=(
                int(payload["pinned_host_mib"])
                if payload.get("pinned_host_mib") is not None
                else None
            ),
            applied_ms=(
                int(payload["applied_ms"])
                if payload.get("applied_ms") is not None
                else None
            ),
        )


@dataclass
class Loan:
    """One active loan: a lender, what it gave up, and who is using it."""

    lender: str
    reserve_mib: int
    """Last desired-state value sent to the engine (MiB it must hand back)."""

    loaned_mib: int
    """What the engine reports giving up (chunk-rounded, so ≥ reserve)."""

    borrowers: dict[str, int] = field(default_factory=dict)
    """Guest name → MB of VRAM covered by the loan. Empty once every guest
    that used the loan is gone; the orchestrator then refills the pool."""

    acquired_at: float = field(default_factory=time.monotonic)

    def summary(self) -> dict:
        return {
            "lender": self.lender,
            "reserve_mib": self.reserve_mib,
            "loaned_mib": self.loaned_mib,
            "borrowers": dict(self.borrowers),
        }


def read_mem_available_mb() -> Optional[int]:
    """
    ``MemAvailable`` from ``/proc/meminfo`` in MiB, or ``None`` where the
    file does not exist (non-Linux) so callers skip the host RAM check.

    ``MemAvailable`` (not ``MemFree``) is the right figure: it already
    accounts for the lender's pinned host tier, which the kernel cannot
    reclaim and which barely shows in process RSS.
    """
    try:
        with open(_MEMINFO) as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) // 1024
    except OSError:
        return None
    return None
