"""
OpenVINO Model Server (OVMS) backend.

Spawns one ``ovms`` subprocess per loaded OpenVINO model.  OVMS exposes a REST
API; inference is proxied through its OpenAI-compatible ``/v3/`` endpoints and
the KServe v2 API.

Readiness is detected via the KServe Model Readiness endpoint
(``GET /v2/models/<name>/ready``); audio and image-generation task models, which
do not register a KServe model, are probed through their own endpoints.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import struct
from pathlib import Path
from typing import Optional

import httpx

from dynllm.backends.base import SubprocessBackend
from dynllm.core.config import BackendType, ModelConfig, ModelType

logger = logging.getLogger(__name__)

_POLL_INTERVAL = 0.5

# Model types served through the classic OVMS config-file flow (one IR model).
_CONFIG_MODEL_TYPES = frozenset(
    {
        ModelType.embedding,
        ModelType.rerank,
        ModelType.classification,
        ModelType.detection,
        ModelType.segmentation,
        ModelType.ocr,
    }
)


def _probe_wav(duration_seconds: float = 1.0) -> bytes:
    """Return a valid mono PCM WAV of silence for audio readiness probing."""
    sample_rate = 16000
    channels = 1
    bits_per_sample = 16
    bytes_per_sample = bits_per_sample // 8
    num_samples = int(sample_rate * duration_seconds)
    data = b"\x00" * (num_samples * bytes_per_sample)
    byte_rate = sample_rate * channels * bytes_per_sample
    block_align = channels * bytes_per_sample
    fmt_chunk = struct.pack(
        "<HHIIHH", 1, channels, sample_rate, byte_rate, block_align, bits_per_sample
    )
    return b"".join(
        [
            b"RIFF",
            struct.pack("<I", 36 + len(data)),
            b"WAVE",
            b"fmt ",
            struct.pack("<I", 16),
            fmt_chunk,
            b"data",
            struct.pack("<I", len(data)),
            data,
        ]
    )


class OpenVINOBackend(SubprocessBackend):
    """Backend that manages OVMS subprocesses for OpenVINO IR models."""

    def __init__(self, binary: str = "ovms") -> None:
        super().__init__(
            binary=binary,
            install_hint=(
                "OVMS binary not found. Install OpenVINO Model Server or set "
                "backend.ovms_binary to an absolute executable path."
            ),
        )

    @property
    def backend_type(self) -> BackendType:
        return BackendType.openvino

    # ------------------------------------------------------------------
    # Command construction
    # ------------------------------------------------------------------

    def _validate(self, model: ModelConfig) -> None:
        if not Path(model.path).exists():
            raise RuntimeError(f"Model path not found: {model.path}")
        self._binary = self._binary_for(model)

    def _binary_for(self, model: ModelConfig) -> str:
        """Return this model's OVMS executable, honouring ``ovms_binary``."""
        if model.ovms_binary is None:
            return self._binary

        binary = model.ovms_binary
        resolved = shutil.which(binary)
        if resolved is None:
            path = Path(binary).expanduser()
            if path.is_file() and os.access(path, os.X_OK):
                resolved = str(path)
            elif path.is_file():
                raise RuntimeError(
                    f"OVMS binary for '{model.name}' exists but is not "
                    f"executable: '{path}'."
                )
            else:
                raise RuntimeError(
                    f"OVMS binary for '{model.name}' not found: '{binary}'."
                )
        return resolved

    def _build_env(self, model: ModelConfig) -> Optional[dict[str, str]]:
        if not model.ovms_env:
            return None
        env = dict(os.environ)
        env.update(model.ovms_env)
        return env

    def _build_command(self, model: ModelConfig, port: int, workdir: Path) -> list[str]:
        model_path = Path(model.path)

        if model.model_type == ModelType.llm:
            return self._build_task_command(model, port, model_path, "text_generation")
        if model.model_type in _CONFIG_MODEL_TYPES:
            return self._build_config_command(model, port, model_path, workdir)
        if model.model_type == ModelType.transcription:
            return self._build_task_command(model, port, model_path, "speech2text")
        if model.model_type == ModelType.speech:
            # OVMS defaults to --model_type kokoro; pass extra_args to override
            # (e.g. ["--model_type", "speecht5"]).
            return self._build_task_command(model, port, model_path, "text2speech")
        if model.model_type == ModelType.image_generation:
            return self._build_task_command(model, port, model_path, "image_generation")
        raise RuntimeError(
            f"Unsupported OpenVINO model_type '{model.model_type.value}' "
            f"for '{model.name}'"
        )

    def _prepare_model_repo(self, model_path: Path, workdir: Path) -> Path:
        """Return an OVMS model repository for a single IR model.

        OVMS's config-file flow expects ``<base_path>/<version>/<model>.xml``.
        Hugging Face OpenVINO repos usually ship a flat directory with
        ``openvino_model.xml`` (or a model-specific name like
        ``deimv2_m.xml``).  When no numeric version directory exists, stage the
        IR in a temporary version-1 repository so the flat layout works
        without copying or renaming the model files.
        """
        if any(
            child.is_dir() and child.name.isdigit()
            for child in model_path.iterdir()
        ):
            return model_path

        xml_files = sorted(model_path.glob("*.xml"))
        preferred = model_path / "openvino_model.xml"
        if preferred.is_file():
            xml_file = preferred
        elif len(xml_files) == 1:
            xml_file = xml_files[0]
        else:
            return model_path

        repo_dir = workdir / "ovms_repo"
        version_dir = repo_dir / "1"
        version_dir.mkdir(parents=True, exist_ok=True)

        xml_link = version_dir / xml_file.name
        xml_link.symlink_to(xml_file.resolve())
        bin_file = xml_file.with_suffix(".bin")
        if bin_file.is_file():
            (version_dir / bin_file.name).symlink_to(bin_file.resolve())
        return repo_dir

    def _build_config_command(
        self, model: ModelConfig, port: int, model_path: Path, workdir: Path
    ) -> list[str]:
        repo_path = self._prepare_model_repo(model_path, workdir)
        config = {
            "model_config_list": [
                {
                    "config": {
                        "name": model.name,
                        "base_path": str(repo_path),
                        "target_device": model.target_device,
                        **({"shape": model.ovms_shape} if model.ovms_shape else {}),
                    }
                }
            ]
        }
        config_file = workdir / "config.json"
        config_file.write_text(json.dumps(config, indent=2))
        return [
            self._binary_for(model),
            "--config_path",
            str(config_file),
            "--rest_port",
            str(port),
            "--port",
            "0",
            *model.extra_args,
        ]

    def _build_task_command(
        self, model: ModelConfig, port: int, model_path: Path, task: str
    ) -> list[str]:
        if not model_path.is_dir():
            raise RuntimeError(
                f"OpenVINO model '{model.name}' must point to a directory: {model_path}"
            )
        cmd = [
            self._binary_for(model),
            "--rest_port",
            str(port),
            "--port",
            "0",
            "--model_repository_path",
            str(model_path.parent),
            "--source_model",
            model_path.name,
            "--model_name",
            model.name,
            "--task",
            task,
            "--target_device",
            model.target_device,
            *model.extra_args,
        ]

        optional = [
            (model.tool_parser, "--tool_parser"),
            (model.reasoning_parser, "--reasoning_parser"),
            (model.kv_cache_precision, "--kv_cache_precision"),
            (model.cache_size, "--cache_size"),
            (model.max_num_seqs, "--max_num_seqs"),
            (model.max_num_batched_tokens, "--max_num_batched_tokens"),
            (model.model_distribution_policy, "--model_distribution_policy"),
        ]
        for value, flag in optional:
            if value is not None:
                cmd.extend([flag, str(value)])

        for value, flag in (
            (model.enable_tool_guided_generation, "--enable_tool_guided_generation"),
            (model.enable_prefix_caching, "--enable_prefix_caching"),
            (model.dynamic_split_fuse, "--dynamic_split_fuse"),
        ):
            if value is not None:
                cmd.extend([flag, str(value).lower()])

        if model.draft_model:
            cmd.extend(["--draft_source_model", str(model.draft_model)])

        return cmd

    # ------------------------------------------------------------------
    # Readiness
    # ------------------------------------------------------------------

    async def is_ready(self, port: int, model: ModelConfig, timeout: float) -> bool:
        ready_url = f"http://127.0.0.1:{port}/v2/models/{model.name}/ready"
        deadline = asyncio.get_event_loop().time() + timeout

        async with httpx.AsyncClient(timeout=3.0) as client:
            while asyncio.get_event_loop().time() < deadline:
                if self.has_exited:
                    logger.warning("Backend for '%s' exited during startup", model.name)
                    return False
                try:
                    resp = await client.get(ready_url)
                    if resp.status_code == 200:
                        logger.info(
                            "OVMS on port %d: model '%s' is ready", port, model.name
                        )
                        return True
                    if resp.status_code == 404 and await self._task_model_ready(
                        client, port, model
                    ):
                        return True
                except (httpx.ConnectError, httpx.ReadError, httpx.TimeoutException):
                    pass

                await asyncio.sleep(_POLL_INTERVAL)

        logger.warning(
            "OVMS on port %d: model '%s' did not become ready within %.0fs",
            port,
            model.name,
            timeout,
        )
        return False

    async def _task_model_ready(
        self, client: httpx.AsyncClient, port: int, model: ModelConfig
    ) -> bool:
        """Readiness probe for OVMS task models, which skip KServe registration."""
        if model.model_type == ModelType.transcription:
            return await self._transcription_ready(client, port, model.name)
        if model.model_type == ModelType.speech:
            return await self._speech_ready(client, port, model.name)
        if model.model_type == ModelType.image_generation:
            return await self._image_generation_ready(client, port, model.name)

        logger.debug(
            "OVMS port %d: no task readiness probe for model_type '%s'",
            port,
            model.model_type.value,
        )
        return False

    async def _image_generation_ready(
        self, client: httpx.AsyncClient, port: int, model_name: str
    ) -> bool:
        """Probe image generation without actually generating an image.

        ``OPTIONS /v3/images/generations`` answers 200 as soon as OVMS binds
        the port, before the MediaPipe graph is registered, which made the
        first client request fail with "graph definition ... is not found".
        A POST with only the model field is rejected by the graph with 400
        ("prompt field is missing") once it is live, so use that as the probe.
        """
        try:
            resp = await client.post(
                f"http://127.0.0.1:{port}/v3/images/generations",
                json={"model": model_name},
                timeout=httpx.Timeout(connect=3.0, read=10.0, write=5.0, pool=5.0),
            )
        except (httpx.ConnectError, httpx.ReadError, httpx.TimeoutException):
            return False
        if resp.status_code == 400:
            logger.info(
                "OVMS on port %d: image_generation model '%s' is ready",
                port,
                model_name,
            )
            return True
        return False

    async def _transcription_ready(
        self, client: httpx.AsyncClient, port: int, model_name: str
    ) -> bool:
        """Probe the transcription endpoint with a short silent WAV file.

        OVMS audio task models expose no KServe readiness endpoint, so a real
        request detects when the model is loaded.  ``200/202/400/422`` mean the
        endpoint accepts traffic; ``503/404`` mean it is still loading.
        """
        try:
            resp = await client.post(
                f"http://127.0.0.1:{port}/v3/audio/transcriptions",
                files={"file": ("probe.wav", _probe_wav(), "audio/wav")},
                data={"model": model_name},
                timeout=httpx.Timeout(connect=3.0, read=15.0, write=5.0, pool=5.0),
            )
        except (httpx.ConnectError, httpx.ReadError, httpx.TimeoutException):
            return False
        return resp.status_code in (200, 202, 400, 422)

    async def _speech_ready(
        self, client: httpx.AsyncClient, port: int, model_name: str
    ) -> bool:
        """Probe text-to-speech with a tiny synthesis request.

        ``OPTIONS /v3/audio/speech`` answers 200 as soon as OVMS binds the port,
        before the Kokoro mediapipe graph is registered, which made the first
        client request fail with 404.  A real POST only succeeds once the graph
        is available, so treat 200/202 as ready.  ``400/422`` also prove the
        endpoint is accepting traffic (the probe body may not suit every TTS
        model); ``404/503`` mean it is still loading.
        """
        try:
            resp = await client.post(
                f"http://127.0.0.1:{port}/v3/audio/speech",
                json={
                    "model": model_name,
                    "input": "ready",
                    "voice": "af_alloy",
                    "language": "en-us",
                },
                timeout=httpx.Timeout(connect=3.0, read=15.0, write=5.0, pool=5.0),
            )
        except (httpx.ConnectError, httpx.ReadError, httpx.TimeoutException):
            return False
        return resp.status_code in (200, 202, 400, 422)
