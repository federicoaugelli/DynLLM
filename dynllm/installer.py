"""
Basic backend availability checker.

Checks whether the configured backend binaries are available on PATH.
If a binary is missing the user is warned but startup is NOT aborted —
they may only use the backends whose binaries are present, or may have
both binaries but not listed certain backends in enabled_backends.

A --install flag is NOT provided because both llama.cpp and OVMS require
custom compilation tuned to the user's hardware.  Instead we print
instructions for the user to follow.
"""

from __future__ import annotations

import logging
import shutil
from importlib.util import find_spec
from pathlib import Path

from dynllm.core.config import BackendType, Settings

logger = logging.getLogger(__name__)

_INSTALL_HINTS: dict[BackendType, str] = {
    BackendType.llamacpp: (
        "llama-server not found on PATH.\n"
        "  Build llama.cpp from source:\n"
        "    git clone https://github.com/ggerganov/llama.cpp && cd llama.cpp\n"
        "    cmake -B build -DLLAMA_CUDA=ON   # or -DLLAMA_VULKAN=ON etc.\n"
        "    cmake --build build --config Release -j$(nproc)\n"
        "    sudo cp build/bin/llama-server /usr/local/bin/\n"
        "  Or set 'backend.llamacpp_binary' in your config to the full path."
    ),
    BackendType.openvino: (
        "ovms not found on PATH.\n"
        "  Install OpenVINO Model Server:\n"
        "    https://docs.openvino.ai/2024/ovms_docs_deploying_server.html\n"
        "  Build from source:\n"
        "    https://github.com/openvinotoolkit/model_server\n"
        "  Or set 'backend.ovms_binary' in your config to the full path."
    ),
    BackendType.privacy_filter: (
        "privacy_filter requires transformers, accelerate and torch.\n"
        "  Install a PyTorch build for the selected device, then run:\n"
        "    uv pip install transformers accelerate\n"
        "  The model will be auto-downloaded from HuggingFace on first load."
    ),
    BackendType.neutronstar: (
        "ns-server not found on PATH.\n"
        "  NeutronStar requires a hardware-tuned build; from the NeutronStar\n"
        "  repo checkout:\n"
        "    cargo build --release --bin ns-server\n"
        "    sudo scripts/deploy.sh   # symlinks into /usr/local/bin\n"
        "  Requires the OpenVINO runtime and Intel GPU compute-runtime.\n"
        "  Or set 'backend.neutronstar_binary' in your config to the full path."
    ),
    BackendType.ns_omni: (
        "ns-omni not found on PATH.\n"
        "  Build the NeutronStar full-duplex omni server from the NeutronStar repo:\n"
        "    cargo build --release --bin ns-omni\n"
        "  Or set 'backend.ns_omni_binary' in your config to the full path."
    ),
    BackendType.strata: (
        "Strata server wrapper not found.\n"
        "  Build the SYCL engine under /opt/strata (docs/QWEN4_35B.md there):\n"
        "    cmake -S engine -B build-sycl -G Ninja -DSTRATA_ENABLE_SYCL=ON ...\n"
        "  and point 'backend.strata_binary' at run-server.sh.\n"
        "  The engine needs oneAPI's SYCL runtime and the vendored Level Zero\n"
        "  loader under /opt/strata/l0/lib."
    ),
}


def detect_execution_backends() -> list[str]:
    """Return the torch execution backends available in this environment."""
    backends = ["cpu"]
    try:
        import torch
    except Exception:
        return backends

    checks = [
        ("cuda", getattr(torch, "cuda", None)),
        ("xpu", getattr(torch, "xpu", None)),
    ]
    for name, module in checks:
        is_available = getattr(module, "is_available", None)
        if callable(is_available):
            try:
                if is_available():
                    backends.append(name)
            except Exception:
                continue

    mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
    mps_available = getattr(mps_backend, "is_available", None)
    if callable(mps_available):
        try:
            if mps_available():
                backends.append("mps")
        except Exception:
            pass

    return backends


def check_backends(settings: Settings) -> None:
    """
    Warn if any enabled backend binary is not found.

    Does NOT raise – the proxy can still start; errors will surface
    when a model using the missing backend is first requested.
    """
    binary_map: dict[BackendType, str] = {
        BackendType.llamacpp: settings.backend.llamacpp_binary,
        BackendType.openvino: settings.backend.ovms_binary,
        BackendType.neutronstar: settings.backend.neutronstar_binary,
        BackendType.ns_omni: settings.backend.ns_omni_binary,
        BackendType.strata: settings.backend.strata_binary,
    }

    for backend_type in settings.enabled_backends:
        if backend_type == BackendType.privacy_filter:
            # Keep the optional inference libraries lazy until the first request.
            packages = ("transformers", "accelerate", "torch")
            missing = [name for name in packages if find_spec(name) is None]
            if missing:
                logger.warning(
                    "Backend 'privacy_filter' missing packages: %s\n%s",
                    ", ".join(missing),
                    _INSTALL_HINTS[backend_type],
                )
            continue

        binary = binary_map.get(backend_type)
        if binary is None:
            continue

        resolved = shutil.which(binary)
        configured_path = Path(binary).expanduser()
        if resolved is None and configured_path.is_file():
            logger.warning(
                "Backend binary '%s' for '%s' exists but is not executable.",
                configured_path,
                backend_type.value,
            )
            continue

        if resolved is None:
            hint = _INSTALL_HINTS.get(backend_type, "")
            logger.warning(
                "Backend binary '%s' for '%s' not found on PATH.\n%s",
                binary,
                backend_type.value,
                hint,
            )
        else:
            logger.info(
                "Backend '%s' binary found: %s",
                backend_type.value,
                resolved,
            )
