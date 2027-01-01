"""
Backend abstraction.

A *backend* owns the runtime resource for exactly one loaded model.  The
orchestrator creates a fresh instance per load and drops it on unload, so a
backend never has to juggle more than one model.

Two families are provided:

``SubprocessBackend``
    Runs an external HTTP server (``llama-server``, ``ovms``, …) as a child
    process and proxies inference to it.
``InProcessBackend``
    Answers directly without an HTTP server. The privacy filter runs a
    local pipeline or delegates classification to a GPU worker over pipes.
"""

from __future__ import annotations

import abc
import asyncio
import logging
import os
import select
import shutil
import signal
import tempfile
from pathlib import Path
from typing import Optional

from dynllm.core.config import BackendType, ModelConfig
from dynllm.core.leases import VramLeaseError, VramLeaseState

logger = logging.getLogger(__name__)


class Backend(abc.ABC):
    """Lifecycle interface shared by every backend."""

    @property
    @abc.abstractmethod
    def backend_type(self) -> BackendType:
        """The type identifier for this backend."""

    @property
    def pid(self) -> Optional[int]:
        """OS PID of the backing process, or ``None`` for in-process backends."""
        return None

    @property
    def has_exited(self) -> bool:
        """Whether the backing process is known to have died."""
        return False

    @property
    def ready_timeout_seconds(self) -> Optional[float]:
        """
        Readiness budget override for this backend, in seconds.

        ``None`` lets the orchestrator pick the default for the model type.
        Subprocess backends with very long cold starts (model compilation,
        weight staging) override this to raise the budget.
        """
        return None

    def preflight(self, model: ModelConfig) -> None:
        """Check static prerequisites before evicting any resident models."""

    @abc.abstractmethod
    async def start(self, model: ModelConfig, port: int) -> None:
        """Acquire the resource for *model* and bind it to *port*."""

    @abc.abstractmethod
    async def stop(self) -> None:
        """Release the resource. Must not raise if it is already gone."""

    @abc.abstractmethod
    async def is_ready(self, port: int, model: ModelConfig, timeout: float) -> bool:
        """Poll until the backend accepts requests or *timeout* expires."""

    # ------------------------------------------------------------------
    # VRAM lease (optional)
    # ------------------------------------------------------------------

    supports_vram_lease: bool = False
    """Whether this backend can lend VRAM to other models (see ModelConfig.lease)."""

    async def vram_lease_state(
        self, port: int, timeout: float = 5.0
    ) -> Optional[VramLeaseState]:
        """
        Return the lender's current pool state, ``None`` when the engine
        reports no loanable store (ns-server answers 409 for those).
        """
        return None

    async def vram_lease_reserve(
        self, port: int, reserve_mib: int, timeout: float = 5.0
    ) -> VramLeaseState:
        """
        Ask the backend to hand back ``reserve_mib`` MiB of its expert pool
        (``0`` = give everything back and refill). The request is a desired
        state, so repeating it is safe. Raises :class:`VramLeaseError` when
        the engine refuses or does not answer in time.
        """
        raise VramLeaseError(
            f"{self.backend_type.value} does not support VRAM leases",
            status_code=409,
            kind="loan_unsupported",
        )


def _workdir_prefix(model: ModelConfig) -> str:
    return f"dynllm_{model.backend.value}_{model.name.replace(os.sep, '_')}_"


class _RecoveredProcess:
    """Linux handle for a server that outlived its original parent."""

    def __init__(self, pid: int, fd: int) -> None:
        self.pid = pid
        self._fd = fd
        self._poll = select.poll()
        self._poll.register(fd, select.POLLIN)

    @property
    def returncode(self) -> int | None:
        # Only the old parent could collect the actual exit code.
        return 0 if self._poll.poll(0) else None

    def send_signal(self, sig: int) -> None:
        signal.pidfd_send_signal(self._fd, sig)

    async def wait(self) -> None:
        while self.returncode is None:
            await asyncio.sleep(0.05)

    def close(self) -> None:
        os.close(self._fd)


class SubprocessBackend(Backend):
    """Base class for backends backed by an external HTTP server process."""

    def __init__(self, binary: str, install_hint: str) -> None:
        self.excluded_env: set[str] = set()
        self._binary = shutil.which(binary) or binary
        self._install_hint = install_hint
        self._proc: asyncio.subprocess.Process | _RecoveredProcess | None = None
        self._workdir: Optional[tempfile.TemporaryDirectory] = None

    @property
    def pid(self) -> Optional[int]:
        return self._proc.pid if self._proc is not None else None

    @property
    def has_exited(self) -> bool:
        return self._proc is not None and self._proc.returncode is not None

    def recover(self, model: ModelConfig, pid: int, port: int) -> bool:
        """Validate a saved PID against our private log and server argv.

        A PID or a responding port alone can belong to a different process.
        Hold a pidfd across verification and use it for all subsequent signals.
        """
        if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
            return False
        proc = Path("/proc") / str(pid)
        try:
            fd = os.pidfd_open(pid)
            try:
                log = (proc / "fd/2").readlink()
                if log.name != "stderr.log" or not log.parent.name.startswith(
                    _workdir_prefix(model)
                ):
                    return False
                argv = (proc / "cmdline").read_bytes().split(b"\0")
                flag = (
                    b"--rest_port"
                    if model.backend == BackendType.openvino
                    else b"--port"
                )
                if (flag, str(port).encode()) not in zip(argv, argv[1:]):
                    return False
                self._proc = _RecoveredProcess(pid, fd)
                return True
            finally:
                if self._proc is None:
                    os.close(fd)
        except OSError:
            return False

    @abc.abstractmethod
    def _build_command(self, model: ModelConfig, port: int, workdir: Path) -> list[str]:
        """Return the argv used to launch the backend for *model*."""

    def _build_env(self, model: ModelConfig) -> Optional[dict[str, str]]:
        """
        Return the full environment for the child process, or ``None`` to
        inherit DynLLM's environment untouched.  Override to inject backend
        tuning variables on top of ``os.environ``.
        """
        return None

    @abc.abstractmethod
    async def is_ready(self, port: int, model: ModelConfig, timeout: float) -> bool:
        """Poll the backend's readiness endpoint."""

    def _validate(self, model: ModelConfig) -> None:
        """Validate the model before launching (override when a path is required)."""

    def preflight(self, model: ModelConfig) -> None:
        self._validate(model)
        self._binary = self._require_binary()

    async def start(self, model: ModelConfig, port: int) -> None:
        # A long wait for VRAM may separate admission from launch.
        self.preflight(model)
        self._workdir = tempfile.TemporaryDirectory(prefix=_workdir_prefix(model))
        workdir = Path(self._workdir.name)
        cmd = self._build_command(model, port, workdir)
        # Pin before the engine creates its worker threads. Changing just
        # the leader's affinity after startup misses existing Linux threads.
        taskset = shutil.which("taskset") if model.cpu_cores else None
        if taskset and hasattr(os, "sched_getaffinity"):
            cores = sorted(set(model.cpu_cores) & os.sched_getaffinity(0))
            if cores:
                cmd = [taskset, "--cpu-list", ",".join(map(str, cores)), *cmd]

        logger.info(
            "Starting %s for '%s' on port %d: %s",
            self.backend_type.value,
            model.name,
            port,
            " ".join(cmd),
        )

        env = self._build_env(model)
        if self.excluded_env:
            env = dict(os.environ if env is None else env)
            for key in self.excluded_env:
                env.pop(key, None)
        stderr_path = workdir / "stderr.log"
        with open(stderr_path, "wb") as stderr_file:
            self._proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=stderr_file,
                env=env,
                start_new_session=os.name == "posix",
            )

        # Catch binaries that die immediately (bad flags, missing model, …).
        try:
            await asyncio.wait_for(self._proc.wait(), timeout=1.5)
        except asyncio.TimeoutError:
            self._pin_to_cores(model)
            return

        error = stderr_path.read_text(errors="replace").strip()
        self._cleanup()
        raise RuntimeError(
            f"{self.backend_type.value} exited immediately for model "
            f"'{model.name}': {error}"
        )

    async def stop(self) -> None:
        proc = self._proc
        if proc is not None:
            # Wrappers such as Strata spawn an engine that owns the VRAM.
            # Only signal the private process group created by start().
            def signal_group(sig: int) -> None:
                try:
                    if isinstance(proc, _RecoveredProcess):
                        proc.send_signal(sig)
                    elif os.name == "posix":
                        os.killpg(proc.pid, sig)
                    elif sig == signal.SIGTERM:
                        proc.terminate()
                    else:
                        proc.kill()
                except ProcessLookupError:
                    pass

            if proc.returncode is None:
                logger.info("Stopping %s (PID %d)", self.backend_type.value, proc.pid)
                signal_group(signal.SIGTERM)
                try:
                    await asyncio.wait_for(proc.wait(), timeout=10.0)
                except asyncio.TimeoutError:
                    logger.warning(
                        "Force-killing %s (PID %d)", self.backend_type.value, proc.pid
                    )
                    signal_group(getattr(signal, "SIGKILL", 9))
                    await proc.wait()
            if isinstance(proc, _RecoveredProcess):
                proc.close()
            elif os.name == "posix":
                # Once the leader has exited, its PID may have been reused.
                # Only a group without a live leader can be our old group.
                try:
                    os.kill(proc.pid, 0)
                except ProcessLookupError:
                    signal_group(signal.SIGKILL)
                except PermissionError:
                    pass
            self._proc = None
        self._cleanup()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _pin_to_cores(self, model: ModelConfig) -> None:
        """Pin the child to ``model.cpu_cores`` (``lane: cpu``), best effort."""
        if not model.cpu_cores or self._proc is None:
            return
        if not hasattr(os, "sched_setaffinity"):
            logger.warning(
                "cpu_cores for '%s' ignored: no CPU affinity on this platform",
                model.name,
            )
            return
        try:
            os.sched_setaffinity(self._proc.pid, set(model.cpu_cores))
            logger.info(
                "Pinned %s (PID %d) for '%s' to cores %s",
                self.backend_type.value,
                self._proc.pid,
                model.name,
                sorted(set(model.cpu_cores)),
            )
        except OSError as exc:
            logger.warning(
                "Could not pin '%s' to cores %s: %s",
                model.name,
                model.cpu_cores,
                exc,
            )

    def _cleanup(self) -> None:
        if self._workdir is not None:
            self._workdir.cleanup()
            self._workdir = None

    def _require_binary(self) -> str:
        resolved = shutil.which(self._binary)
        if resolved is not None:
            return resolved

        path = Path(self._binary).expanduser()
        if path.exists() and not path.is_file():
            raise RuntimeError(
                f"Backend binary path is not a file: '{path}'. "
                "Point the config at an executable binary."
            )
        if path.is_file():
            raise RuntimeError(
                f"Backend binary exists but is not executable: '{path}'. "
                "Fix permissions or point the config at an executable file."
            )
        raise RuntimeError(f"{self._install_hint} Configured binary: '{self._binary}'.")


class InProcessBackend(Backend):
    """Base class for backends called directly without a listening port."""

    @property
    @abc.abstractmethod
    def loaded(self) -> bool:
        """Whether the model is currently resident."""

    @abc.abstractmethod
    async def _load(self, model: ModelConfig) -> None:
        """Load the model into memory."""

    @abc.abstractmethod
    async def _unload(self) -> None:
        """Free the model from memory."""

    async def start(self, model: ModelConfig, port: int) -> None:
        await self._load(model)

    async def stop(self) -> None:
        await self._unload()

    async def is_ready(self, port: int, model: ModelConfig, timeout: float) -> bool:
        return self.loaded
