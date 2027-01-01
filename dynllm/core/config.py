"""
Configuration system for DynLLM.

Config is loaded from a YAML file (default: ``config.yaml`` in the working
directory, overridable via the ``DYNLLM_CONFIG`` env var).
"""

from __future__ import annotations

import math
import os
from enum import Enum
from functools import cached_property
from pathlib import Path
from typing import Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

from dynllm.core.gateway_config import (
    AliasConfig,
    ChatTarget,
    ClientConfig,
    EnvName,
    Name,
    ProviderConfig,
    RemoteModelConfig,
    Seconds,
)


class BackendType(str, Enum):
    llamacpp = "llamacpp"
    openvino = "openvino"
    privacy_filter = "privacy_filter"
    neutronstar = "neutronstar"
    ns_omni = "ns_omni"
    strata = "strata"


NEUTRONSTAR_BACKENDS = frozenset({BackendType.neutronstar, BackendType.ns_omni})

_LLM_SERVICES = {
    BackendType.openvino: {"responses", "completions", "embeddings", "kserve"},
    BackendType.llamacpp: {"completions", "embeddings", "rerank"},
}


class ModelType(str, Enum):
    llm = "llm"
    decision = "decision"
    transcription = "transcription"
    speech = "speech"
    embedding = "embedding"
    rerank = "rerank"
    classification = "classification"
    detection = "detection"
    segmentation = "segmentation"
    ocr = "ocr"
    image_generation = "image_generation"


# Which model types each backend can serve (order is used in error messages).
_SUPPORTED_MODEL_TYPES: dict[BackendType, tuple[ModelType, ...]] = {
    BackendType.llamacpp: (
        ModelType.llm,
        ModelType.decision,
        ModelType.embedding,
        ModelType.rerank,
    ),
    BackendType.openvino: (
        ModelType.llm,
        ModelType.transcription,
        ModelType.speech,
        ModelType.embedding,
        ModelType.rerank,
        ModelType.classification,
        ModelType.detection,
        ModelType.segmentation,
        ModelType.ocr,
        ModelType.image_generation,
    ),
    BackendType.privacy_filter: (ModelType.classification,),
    BackendType.neutronstar: (ModelType.llm,),
    BackendType.ns_omni: (ModelType.llm,),
    BackendType.strata: (ModelType.llm,),
}


class Lane(str, Enum):
    """How a model competes for GPU memory with the other loaded models."""

    big = "big"
    """A resident model that takes most of the GPU. Never evicted for a *guest*
    as long as it can lend the guest VRAM (see ``lease``)."""

    guest = "guest"
    """Default. Evicted LIFO under VRAM pressure; may borrow VRAM from a
    ``big`` model that offers a lease."""

    cpu = "cpu"
    """CPU-only: never evicted (declares ``vram_mb: 0``), optionally pinned to
    ``cpu_cores``."""


class LeaseBackend(str, Enum):
    """Protocol a ``big`` model speaks to lend VRAM to guests."""

    neutronstar = "neutronstar"
    """``ns-server`` ``GET/POST /v1/vram``: the expert pool shrinks while a
    guest runs and is refilled on release; the model never leaves the GPU."""


class LeaseRelease(str, Enum):
    """When a lender takes its borrowed VRAM back (see ModelConfig.lease_release)."""

    request = "request"
    """Before forwarding the lender's next request (guests are unloaded first)."""

    idle = "idle"
    """Only when the guests have been idle for ``lease_hold``; meanwhile the
    lender answers at the reduced pool."""


# Fields that only make sense for an OpenVINO LLM (speculative decoding,
# KV-cache and scheduling knobs).
_OVMS_LLM_ONLY_FIELDS = (
    "draft_model",
    "draft_model_vram_mb",
    "kv_cache_precision",
    "cache_size",
    "enable_prefix_caching",
    "max_num_seqs",
    "max_num_batched_tokens",
    "dynamic_split_fuse",
    "model_distribution_policy",
)


def _join(values: list[str]) -> str:
    if len(values) == 1:
        return values[0]
    return ", ".join(values[:-1]) + f", and {values[-1]}"


class ModelConfig(BaseModel):
    """Declaration of a single model available to the proxy."""

    name: str
    """Physical model identifier used by the worker and resource manager."""

    alias: Name | None = None
    """Optional replacement for the model name in public inference requests."""

    @property
    def public_name(self) -> str:
        return self.alias or self.name

    path: Path
    """Absolute or relative path to the model directory/file."""

    backend: BackendType
    """Which backend should serve this model."""

    model_type: ModelType = ModelType.llm
    """What kind of workload this model serves."""

    chat: ChatTarget = Field(default_factory=ChatTarget)
    """Public chat limits and capabilities when this model is an alias target."""

    service_operations: frozenset[
        Literal["responses", "completions", "embeddings", "rerank", "kserve"]
    ] = frozenset()
    """Explicit local service grants for LLMs, separate from chat profiles."""

    vram_mb: int = Field(ge=0)
    """Estimated VRAM this model consumes when loaded, in megabytes."""

    target_device: str = "CPU"
    """OpenVINO device or PyTorch placement for the privacy filter."""

    privacy_env: dict[str, str] = Field(default_factory=dict)
    """Environment overrides confined to the privacy filter GPU worker."""

    # --- llama.cpp specific ---
    n_gpu_layers: int = -1
    """Number of layers to offload to GPU (-1 = all). llama.cpp only."""

    context_size: int = 4096
    """Context window size. llama.cpp only."""

    mmproj: Path | None = None
    """
    Path to a multimodal projector GGUF. llama.cpp only.

    Required for decision models that read images/audio (e.g. Clef).  Passed to
    llama-server as ``--mmproj``.
    """

    extra_args: list[str] = Field(default_factory=list)
    """
    Additional raw arguments appended to the backend server command.
    llama.cpp, OpenVINO and NeutronStar only.  Useful for flags DynLLM does
    not model explicitly (e.g. ``["--batch-size", "2048"]``).
    """

    # --- OVMS specific ---
    ovms_shape: str | None = None
    """Optional shape hint for OVMS (e.g. 'auto'). OpenVINO only."""

    ovms_binary: str | None = None
    """
    Per-model OVMS executable override. OpenVINO only.

    Useful when one model needs a different OVMS/OpenVINO release than the
    deployment default (e.g. a weekly build for a newly supported model).
    """

    ovms_env: dict[str, str] = Field(default_factory=dict)
    """
    Extra environment variables for this model's OVMS subprocess. OpenVINO only.

    Example: ``OVMS_MEDIA_URL_ALLOW_REDIRECTS: "1"``.
    """

    # --- NeutronStar specific ---
    ns_max_seq: int | None = Field(default=None, gt=0)
    """KV capacity passed to ns-server as ``--max-seq`` (server default: 16384)."""

    ns_env: dict[str, str] = Field(default_factory=dict)
    """``NS3_*`` tuning variables exported to the ns-server subprocess."""

    # --- Strata (SYCL) specific ---
    strata_config: Path | None = None
    """
    Engine config JSON (``exe``, ``args``, ``env``, ``sampling``) for Strata.

    Passed to ``server_intel.py --config``; the engine argv itself lives there,
    so switching quant or context size never needs a DynLLM config edit.
    """

    strata_env: dict[str, str] = Field(default_factory=dict)
    """Extra environment variables for the Strata server subprocess."""

    # --- OpenVINO LLM tool calling / reasoning ---
    tool_parser: str | None = None
    """Tool-call parser (llama3, hermes3, phi4, mistral, gptoss, qwen3coder, devstral, lfm2)."""

    reasoning_parser: str | None = None
    """Reasoning-content parser (qwen3, gptoss)."""

    enable_tool_guided_generation: bool | None = None
    """Guide generation to follow the tool-call schema."""

    # --- OpenVINO LLM speculative decoding ---
    draft_model: Path | None = None
    """Path to an OpenVINO IR draft model for speculative decoding."""

    draft_model_vram_mb: int | None = Field(default=None, ge=0)
    """Extra VRAM (MB) used by the draft model; added to ``vram_mb``."""

    # --- OpenVINO LLM KV cache optimization ---
    kv_cache_precision: str | None = None
    """KV cache precision; ``"u8"`` halves KV cache memory."""

    cache_size: int | None = Field(default=None, ge=0)
    """Fixed KV cache size in GB (default: dynamic)."""

    enable_prefix_caching: bool | None = None
    """Cache repeated prompt prefixes (default: enabled in OVMS)."""

    # --- OpenVINO LLM scheduling / batching ---
    max_num_seqs: int | None = Field(default=None, ge=1)
    """Max sequences processed simultaneously (default in OVMS: 256)."""

    max_num_batched_tokens: int | None = Field(default=None, ge=1)
    """Max tokens (prefill + decode) batched in a single scheduler step."""

    dynamic_split_fuse: bool | None = None
    """Split prefill/decode across batches (default: enabled in OVMS)."""

    # --- OpenVINO multi-device ---
    model_distribution_policy: str | None = None
    """``"TENSOR_PARALLEL"`` or ``"PIPELINE_PARALLEL"`` for multi-device setups."""

    # --- Idle unload ---
    unload_time: float | None = None
    """
    Per-model idle timeout in seconds before automatic unload.

    ``null`` inherits the global ``idle_timeout_seconds``; a positive number is
    used as-is; ``-1``/``inf`` means never auto-unload.
    """

    # --- VRAM lane / lease (see Lane above) ---
    lane: Lane = Lane.guest
    """``big``, ``guest`` (default) or ``cpu``."""

    lease: LeaseBackend | None = None
    """
    Marks a ``lane: big`` model as able to lend VRAM to guests through its
    backend's lease protocol. ``neutronstar`` uses ``ns-server``'s
    ``/v1/vram``; the model stays loaded while guests borrow its expert pool.
    """

    lease_hold: float | None = Field(default=None, gt=0)
    """
    Guest only: seconds this model may stay loaded with borrowed VRAM after
    its last request. Overrides the global ``lease_hold_seconds``. After the
    hold expires the guest is unloaded and the VRAM returned; any request for
    the lending ``big`` model returns it sooner.
    """

    lease_release: LeaseRelease = LeaseRelease.request
    """
    Lender only: when borrowed VRAM is given back. ``request`` (default)
    unloads the guests and refills the pool before the lender's next request
    is forwarded, so the big model always answers at full speed. ``idle``
    keeps the guests and serves the lender at the reduced pool until
    ``lease_hold`` expires — for agent loops that alternate between the big
    model and a guest every few seconds.
    """

    ram_mb: int | None = Field(default=None, ge=0)
    """
    Estimated host RAM (RSS) this model needs once loaded. Guests are
    admitted only while ``MemAvailable − ram_mb`` stays above
    ``host_ram_reserve_mb``; the lender's pinned host tier is already
    visible in ``MemAvailable``.
    """

    cpu_cores: list[int] | None = None
    """
    CPU lane only: CPU core IDs the backend subprocess is pinned to
    (``sched_setaffinity``). Keeps an always-on CPU model off the cores used
    by GPU-feeding threads.
    """

    # ------------------------------------------------------------------
    # Validators
    # ------------------------------------------------------------------

    @field_validator("unload_time", mode="before")
    @classmethod
    def parse_unload_time(cls, v: object) -> float | None:
        if v is None:
            return None
        if isinstance(v, str) and v.lower() in ("inf", "infinity", "never"):
            return math.inf
        val = float(v)  # type: ignore[arg-type]
        if val == -1:
            return math.inf
        if val <= 0:
            raise ValueError(
                "unload_time must be a positive number, -1 (never), or inf"
            )
        return val

    @field_validator("path", mode="before")
    @classmethod
    def expand_path(cls, v: object) -> Path:
        return Path(str(v)).expanduser()

    @field_validator("draft_model", mode="before")
    @classmethod
    def expand_draft_model_path(cls, v: object) -> Path | None:
        if v is None:
            return None
        return Path(str(v)).expanduser()

    @field_validator("strata_config", "mmproj", mode="before")
    @classmethod
    def expand_optional_path(cls, v: object) -> Path | None:
        if v is None or (isinstance(v, str) and not v.strip()):
            return None
        return Path(str(v)).expanduser()

    @field_validator("ovms_binary", mode="before")
    @classmethod
    def normalize_ovms_binary(cls, v: object) -> str | None:
        if v is None:
            return None
        value = str(v).strip()
        return value or None

    @field_validator("ovms_env", "strata_env", mode="before")
    @classmethod
    def normalize_worker_env(cls, v: object, info: ValidationInfo) -> dict[str, str]:
        if v is None:
            return {}
        if not isinstance(v, dict):
            raise ValueError(
                f"{info.field_name} must be a mapping of environment variables"
            )
        return {str(key): str(value) for key, value in v.items()}

    @field_validator("target_device")
    @classmethod
    def normalize_target_device(cls, v: str) -> str:
        value = v.strip().upper()
        if not value:
            raise ValueError("target_device cannot be empty")
        return value

    @field_validator("kv_cache_precision", mode="before")
    @classmethod
    def validate_kv_cache_precision(cls, v: object) -> str | None:
        if v is None:
            return None
        val = str(v)
        if val != "u8":
            raise ValueError(f"kv_cache_precision must be 'u8' or None, got '{val}'")
        return val

    @field_validator("model_distribution_policy", mode="before")
    @classmethod
    def validate_model_distribution_policy(cls, v: object) -> str | None:
        if v is None:
            return None
        val = str(v).strip().upper()
        if val not in ("TENSOR_PARALLEL", "PIPELINE_PARALLEL"):
            raise ValueError(
                "model_distribution_policy must be 'TENSOR_PARALLEL', "
                f"'PIPELINE_PARALLEL', or None, got '{v}'"
            )
        return val

    @model_validator(mode="after")
    def validate_consistency(self) -> "ModelConfig":
        if self.service_operations and (
            self.model_type != ModelType.llm
            or self.service_operations - _LLM_SERVICES.get(self.backend, set())
        ):
            raise ValueError("Unsupported LLM service operation for this backend")
        supported = _SUPPORTED_MODEL_TYPES[self.backend]
        if self.model_type not in supported:
            allowed = _join([mt.value for mt in supported])
            raise ValueError(f"{self.backend.value} supports model_type={allowed}")

        self._validate_privacy()
        self._validate_worker_options()
        self._validate_memory()
        return self

    def _validate_privacy(self) -> None:
        if self.backend == BackendType.privacy_filter:
            if "target_device" not in self.model_fields_set:
                self.target_device = "AUTO" if self.vram_mb else "CPU"
            if self.target_device not in {"CPU", "AUTO", "XPU", "CUDA"}:
                raise ValueError(
                    "privacy_filter target_device must be CPU, AUTO, XPU or CUDA"
                )
            if self.target_device != "CPU" and not self.vram_mb:
                raise ValueError("privacy_filter needs vram_mb > 0 for GPU placement")
        if self.privacy_env and (
            self.backend != BackendType.privacy_filter
            or self.target_device not in {"XPU", "CUDA"}
        ):
            raise ValueError("privacy_env requires a privacy_filter on XPU or CUDA")

    def _validate_worker_options(self) -> None:
        is_ovms_llm = (
            self.backend == BackendType.openvino and self.model_type == ModelType.llm
        )
        if not is_ovms_llm:
            for field in _OVMS_LLM_ONLY_FIELDS:
                if getattr(self, field) is not None:
                    raise ValueError(
                        f"{field} is only supported for openvino backend with "
                        "model_type=llm"
                    )
        elif self.draft_model_vram_mb is not None and self.draft_model is None:
            raise ValueError("draft_model_vram_mb requires draft_model to be set")

        if self.mmproj is not None and self.backend != BackendType.llamacpp:
            raise ValueError("mmproj is only supported for backend=llamacpp")

        if self.extra_args and self.backend == BackendType.privacy_filter:
            raise ValueError(
                "extra_args is only supported for backend=llamacpp, "
                "backend=neutronstar, backend=ns_omni, backend=strata, and backend=openvino"
            )

        if self.backend != BackendType.openvino and (
            self.ovms_binary is not None or self.ovms_env
        ):
            raise ValueError(
                "ovms_binary and ovms_env are only supported for backend=openvino"
            )

        if self.backend not in NEUTRONSTAR_BACKENDS and (
            self.ns_max_seq is not None or self.ns_env
        ):
            raise ValueError(
                "ns_max_seq and ns_env are only supported for backend=neutronstar or backend=ns_omni"
            )

        if self.backend != BackendType.strata and (
            self.strata_config is not None or self.strata_env
        ):
            raise ValueError(
                "strata_config and strata_env are only supported for backend=strata"
            )

    def _validate_memory(self) -> None:
        if self.lease is not None:
            if self.lane != Lane.big:
                raise ValueError("lease is only supported for lane=big")
            if (
                self.lease == LeaseBackend.neutronstar
                and self.backend not in NEUTRONSTAR_BACKENDS
            ):
                raise ValueError(
                    "lease: neutronstar requires backend=neutronstar or backend=ns_omni"
                )
            if self.model_type != ModelType.llm:
                raise ValueError("lease is only supported for model_type=llm")

        if self.lane == Lane.big and self.vram_mb <= 0:
            raise ValueError("lane=big must declare vram_mb > 0")
        if self.lane == Lane.cpu:
            if self.vram_mb != 0 or self.draft_model_vram_mb:
                raise ValueError(
                    "lane=cpu must declare vram_mb: 0 including the draft model"
                )
            if self.backend == BackendType.openvino and self.target_device != "CPU":
                raise ValueError("lane=cpu requires target_device=CPU")
            if self.backend == BackendType.llamacpp:
                if "n_gpu_layers" in self.model_fields_set and self.n_gpu_layers != 0:
                    raise ValueError("lane=cpu requires n_gpu_layers=0")
                self.n_gpu_layers = 0
            if self.lease is not None or self.lease_hold is not None:
                raise ValueError("lease and lease_hold are not supported for lane=cpu")
        if self.lane == Lane.big and self.lease_hold is not None:
            raise ValueError("lease_hold is only supported for lane=guest")
        if self.lease_release != LeaseRelease.request and self.lease is None:
            raise ValueError("lease_release requires lease to be set")
        if self.cpu_cores is not None:
            if self.lane != Lane.cpu:
                raise ValueError("cpu_cores is only supported for lane=cpu")
            if not self.cpu_cores or any(c < 0 for c in self.cpu_cores):
                raise ValueError("cpu_cores must be a non-empty list of core IDs")

    @property
    def total_vram_mb(self) -> int:
        return self.vram_mb + (self.draft_model_vram_mb or 0)


class ServerConfig(BaseModel):
    """DynLLM proxy server settings."""

    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)


class BackendConfig(BaseModel):
    """Backend executables and the port range for subprocesses."""

    llamacpp_binary: str = "llama-server"
    ovms_binary: str = "ovms"
    neutronstar_binary: str = "ns-server"
    ns_omni_binary: str = "ns-omni"
    strata_binary: str = "/opt/strata/run-server.sh"

    port_range_start: int = Field(default=9100, ge=1, le=65535)
    port_range_end: int = Field(default=9200, ge=1, le=65535)

    @model_validator(mode="after")
    def check_range(self) -> "BackendConfig":
        if self.port_range_start > self.port_range_end:
            raise ValueError("port_range_start must not exceed port_range_end")
        return self


class Settings(BaseModel):
    """Top-level application configuration."""

    model_config = ConfigDict(hide_input_in_errors=True)

    server: ServerConfig = Field(default_factory=ServerConfig)
    backend: BackendConfig = Field(default_factory=BackendConfig)

    models_dir: Path | None = None
    """Base directory for relative model paths."""

    total_vram_mb: int = Field(default=8192, gt=0)
    """Total GPU VRAM available in megabytes."""

    idle_timeout_seconds: int = Field(default=300, gt=0)
    """Seconds of inactivity before a model is automatically unloaded."""

    lease_hold_seconds: float = Field(default=60.0, gt=0)
    """
    Default time a guest may keep VRAM borrowed from a ``lane: big`` model
    after its last request. Shorter than ``idle_timeout_seconds`` on purpose:
    while the loan is out the big model runs on a reduced expert pool.
    """

    lease_wait_seconds: float = Field(default=60.0, gt=0)
    """
    How long a request waits for the other side to go idle before a VRAM
    loan is taken or returned (``ns-server`` applies loans only between
    requests). A guest waits for the big model to finish generating and gets
    a 503 + ``Retry-After`` if it does not; a big-model request waits for
    its borrowers and then unloads them anyway (the big model has priority).
    """

    host_ram_reserve_mb: int = Field(default=2048, ge=0)
    """
    Host RAM that must stay available (``MemAvailable``) after a guest
    declares its ``ram_mb``. The lender's pinned host tier is large: on a
    29 GB machine with NemoChonk resident only a few GB are left for guests.
    """

    enabled_backends: list[BackendType] = Field(
        default_factory=lambda: [BackendType.llamacpp, BackendType.openvino]
    )
    """Active backends. Models whose backend is not listed are rejected."""

    models: list[ModelConfig] = Field(default_factory=list)

    providers: dict[Name, ProviderConfig] = Field(default_factory=dict)
    gateway_env_file: Path | None = None
    legacy_local_api: bool = False
    """Keep the original LAN API for local models alongside authenticated cloud chat."""
    remote_models: list[RemoteModelConfig] = Field(default_factory=list)
    aliases: dict[Name, AliasConfig] = Field(default_factory=dict)
    clients: dict[Name, ClientConfig] = Field(default_factory=dict)
    admin_credential_env: EnvName | None = None
    local_credential_env: EnvName | None = None
    privacy_filter_model: Name | None = None
    privacy_timeout_seconds: Seconds = 30

    @property
    def privacy_filters(self) -> list[ModelConfig]:
        """Find enabled filters without loading weights or probing workers."""
        if BackendType.privacy_filter not in self.enabled_backends:
            return []
        return [
            model
            for model in self.models
            if model.backend == BackendType.privacy_filter
        ]

    @property
    def privacy_backend(self) -> ModelConfig | None:
        candidates = self.privacy_filters
        if self.privacy_filter_model:
            return next(
                (m for m in candidates if m.name == self.privacy_filter_model), None
            )
        return candidates[0] if len(candidates) == 1 else None

    @property
    def gateway_enabled(self) -> bool:
        return bool(
            self.providers
            or self.gateway_env_file
            or self.remote_models
            or self.clients
            or self.aliases
            or self.admin_credential_env
            or self.local_credential_env
            or self.privacy_filter_model
        )

    @property
    def gateway_env(self) -> set[str]:
        names = {client.credential_env for client in self.clients.values()}
        for provider in self.providers.values():
            names.update((provider.base_url_env, provider.api_key_env))
        for key in (self.admin_credential_env, self.local_credential_env):
            if key:
                names.add(key)
        return names

    preload_models: list[str] = Field(default_factory=list)
    """Names of models to load automatically on startup."""

    db_path: Path = Field(default=Path("dynllm_state.db"))
    """Path to the SQLite state database."""

    log_level: str = "info"

    @model_validator(mode="after")
    def resolve_model_paths(self) -> "Settings":
        if len({model.name for model in self.models}) != len(self.models):
            raise ValueError("Model names must be unique")
        targets = [*self.models, *self.remote_models]
        physical = {model.name for model in targets}
        if len(physical) != len(targets):
            raise ValueError(
                "Model names must be unique across local and remote models"
            )
        if len({model.public_name for model in targets}) != len(targets):
            raise ValueError("Public model names must be unique")
        for model in targets:
            if model.alias and model.alias != model.name and model.alias in physical:
                raise ValueError("Model alias collides with another physical target")
        if self.models_dir is not None:
            base = self.models_dir.expanduser().resolve()
            for model in self.models:
                if not model.path.is_absolute():
                    model.path = base / model.path
                if model.mmproj is not None and not model.mmproj.is_absolute():
                    model.mmproj = base / model.mmproj

        return self

    @field_validator("db_path", mode="before")
    @classmethod
    def expand_db_path(cls, v: object) -> Path:
        return Path(str(v)).expanduser()

    # Each reload builds a fresh Settings instance. Never resolve public
    # input against the physical index, even as a fallback.
    @cached_property
    def _physical_models(self) -> dict[str, ModelConfig]:
        return {m.name: m for m in self.models}

    @cached_property
    def _public_models(self) -> dict[str, ModelConfig]:
        return {m.public_name: m for m in self.models}

    def model_by_name(self, name: str) -> ModelConfig | None:
        return self._physical_models.get(name)

    def model_by_public_name(self, name: str) -> ModelConfig | None:
        return self._public_models.get(name)


class _ConfigLoader(yaml.SafeLoader):
    """Prevent a repeated YAML key from silently replacing a client or alias."""

    def construct_mapping(self, node, deep=False):
        seen = set()
        for key_node, _ in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge":
                continue
            key = self.construct_object(key_node)
            if key in seen:
                raise ValueError(
                    f"Duplicate YAML key on line {key_node.start_mark.line + 1}"
                )
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def load_config(path: str | Path | None = None) -> Settings:
    """Load and validate configuration from a YAML file.

    Resolution order: the ``path`` argument, ``DYNLLM_CONFIG``, then
    ``config.yaml`` in the current working directory.  A missing file yields an
    empty configuration (no models defined).
    """
    if path is None:
        path = os.environ.get("DYNLLM_CONFIG", "config.yaml")

    config_path = Path(path).expanduser()
    if not config_path.exists():
        return Settings()

    with config_path.open() as fh:
        raw = yaml.load(fh, Loader=_ConfigLoader) or {}

    settings = Settings.model_validate(raw)
    if settings.gateway_env_file is not None:
        settings.gateway_env_file = (
            config_path.absolute().parent / settings.gateway_env_file
        )
    return settings
