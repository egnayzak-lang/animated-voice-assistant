"""Typed configuration, loaded from YAML with per-section overrides.

Every knob the app uses lives here, so a config file plus a couple of CLI flags
is enough to run the assistant on a different machine (or point it at a hosted
LLM) without touching code.
"""

from __future__ import annotations

import copy
import dataclasses
import os
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


@dataclass
class AudioConfig:
    """Capture and internal audio format."""

    sample_rate: int = 16000
    frame_ms: int = 20
    max_utterance_s: float = 20.0
    input_gain: float = 1.0


@dataclass
class VADConfig:
    """Energy voice-activity detection with an adaptive noise floor."""

    start_margin_db: float = 9.0
    end_margin_db: float = 5.0
    hangover_ms: int = 450
    min_speech_ms: int = 300
    floor_window_frames: int = 200
    floor_percentile: float = 20.0
    initial_floor_db: float = -58.0


@dataclass
class STTConfig:
    """faster-whisper speech recognition."""

    model_size: str = "base"
    device: str = "cpu"
    compute_type: str = "int8"
    language: str = "ar"
    beam_size: int = 1
    cpu_threads: int = 1
    download_root: str = "models"
    initial_prompt: str = ""
    vad_filter: bool = False


@dataclass
class LLMConfig:
    """Reply generation: a hosted OpenAI-compatible API or the offline backend."""

    backend: str = "offline"  # offline | openai
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float = 0.6
    max_tokens: int = 220
    timeout_s: float = 25.0
    history_turns: int = 6
    language: str = "ar"
    system_prompt: str = (
        "You are a friendly voice assistant with an animated face. "
        "Answer in the language the user speaks, in one or two short spoken "
        "sentences (no lists, no markdown). End every reply with an emotion tag "
        "on its own: one of [[emotion:happy]], [[emotion:neutral]], "
        "[[emotion:thinking]], [[emotion:surprised]], [[emotion:sad]]."
    )


@dataclass
class TTSConfig:
    """Speech synthesis through Microsoft Edge neural voices (edge-tts)."""

    backend: str = "edge"  # edge | null
    voice_ar: str = "ar-EG-SalmaNeural"
    voice_en: str = "en-US-AriaNeural"
    rate: str = "+0%"
    volume: str = "+0%"
    pitch: str = "+0Hz"
    max_clause_chars: int = 120
    timeout_s: float = 25.0


@dataclass
class FaceConfig:
    """The animated face renderer."""

    width: int = 480
    height: int = 480
    fps: int = 30
    supersample: int = 2
    show_hud: bool = True
    blink_interval_s: float = 3.6
    blink_jitter_s: float = 1.4
    seed: int = 7


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    jpeg_quality: int = 78
    face_fps_idle: int = 12
    face_fps_active: int = 30


@dataclass
class AppConfig:
    audio: AudioConfig = field(default_factory=AudioConfig)
    vad: VADConfig = field(default_factory=VADConfig)
    stt: STTConfig = field(default_factory=STTConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    face: FaceConfig = field(default_factory=FaceConfig)
    server: ServerConfig = field(default_factory=ServerConfig)

    # -- loading ---------------------------------------------------------
    @classmethod
    def load(cls, path: Optional[str | Path] = None, overrides: Optional[Dict[str, Any]] = None) -> "AppConfig":
        data: Dict[str, Any] = {}
        config_path = Path(path) if path else DEFAULT_CONFIG_PATH
        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as handle:
                data = yaml.safe_load(handle) or {}
        if not isinstance(data, dict):
            raise ValueError(f"config file {config_path} must contain a mapping")
        if overrides:
            data = _deep_merge(data, overrides)
        return _build(cls, data)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    def with_overrides(self, overrides: Dict[str, Any]) -> "AppConfig":
        return _build(type(self), _deep_merge(self.to_dict(), overrides))

    def save(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            yaml.safe_dump(self.to_dict(), handle, allow_unicode=True, sort_keys=False)

    # -- conveniences ----------------------------------------------------
    @property
    def api_key(self) -> Optional[str]:
        return os.environ.get(self.llm.api_key_env) or None

    def voice_for(self, language: str) -> str:
        return self.tts.voice_ar if (language or "").lower().startswith("ar") else self.tts.voice_en


def _deep_merge(base: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _build(cls: type, data: Dict[str, Any]):
    """Instantiate a dataclass tree from a plain dict, ignoring unknown keys."""
    if not dataclasses.is_dataclass(cls):
        return data
    hints = typing.get_type_hints(cls)
    kwargs: Dict[str, Any] = {}
    for f in dataclasses.fields(cls):
        if f.name not in data:
            continue
        value = data[f.name]
        target = hints.get(f.name)
        if dataclasses.is_dataclass(target) and isinstance(value, dict):
            kwargs[f.name] = _build(target, value)
        elif isinstance(value, dict) and target is not None:
            kwargs[f.name] = value
        else:
            kwargs[f.name] = value
    return cls(**kwargs)
