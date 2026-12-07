from __future__ import annotations

from pathlib import Path

import pytest

from dynllm.core.config import BackendType, ModelConfig, ModelType


def test_model_config_defaults_audio_fields() -> None:
    model = ModelConfig(
        name="phi3-ov",
        path=Path("/tmp/phi3-ov"),
        backend=BackendType.openvino,
        vram_mb=0,
    )

    assert model.model_type == ModelType.llm
    assert model.target_device == "CPU"
    assert model.vram_mb == 0


def test_target_device_is_normalized() -> None:
    model = ModelConfig(
        name="whisper-ov",
        path=Path("/tmp/whisper-ov"),
        backend=BackendType.openvino,
        model_type=ModelType.transcription,
        target_device=" gpu ",
        vram_mb=0,
    )

    assert model.target_device == "GPU"


def test_llamacpp_rejects_non_llm_model_type() -> None:
    with pytest.raises(
        ValueError,
        match="llamacpp supports model_type=llm, decision, embedding, and rerank",
    ):
        ModelConfig(
            name="bad-whisper",
            path=Path("/tmp/bad-whisper.gguf"),
            backend=BackendType.llamacpp,
            model_type=ModelType.transcription,
            vram_mb=1,
        )


def test_openvino_accepts_speech_model_type() -> None:
    model = ModelConfig(
        name="kokoro-ov",
        path=Path("/tmp/kokoro-ov"),
        backend=BackendType.openvino,
        model_type=ModelType.speech,
        vram_mb=0,
    )

    assert model.backend == BackendType.openvino
    assert model.model_type == ModelType.speech


def test_neutronstar_accepts_llm_model_type() -> None:
    model = ModelConfig(
        name="ornith",
        path=Path("/tmp/ornith.gguf"),
        backend=BackendType.neutronstar,
        model_type=ModelType.llm,
        vram_mb=13000,
    )
    assert model.backend == BackendType.neutronstar


def test_neutronstar_rejects_non_llm_model_type() -> None:
    with pytest.raises(ValueError, match="neutronstar supports model_type=llm"):
        ModelConfig(
            name="bad-ns",
            path=Path("/tmp/bad-ns"),
            backend=BackendType.neutronstar,
            model_type=ModelType.embedding,
            vram_mb=1,
        )