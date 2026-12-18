from pathlib import Path

import yaml

from voice_assistant.config import AppConfig, AudioConfig, FaceConfig, LLMConfig


def test_defaults_are_sane():
    config = AppConfig()
    assert config.audio.sample_rate == 16000
    assert config.stt.model_size == "base"
    assert config.tts.backend == "edge"
    assert config.llm.backend == "offline"
    assert config.face.fps == 30


def test_load_reads_yaml(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        yaml.safe_dump({"stt": {"model_size": "tiny"}, "face": {"fps": 15}}, allow_unicode=True),
        encoding="utf-8",
    )
    config = AppConfig.load(path)
    assert config.stt.model_size == "tiny"
    assert config.face.fps == 15
    assert config.tts.voice_ar  # untouched keys keep their defaults


def test_project_config_file_loads():
    config = AppConfig.load()
    assert config.face.width == 480
    assert config.server.port == 8000


def test_overrides_merge_deeply():
    config = AppConfig.load(overrides={"tts": {"backend": "null"}, "server": {"port": 9999}})
    assert config.tts.backend == "null"
    assert config.server.port == 9999
    assert config.tts.voice_ar


def test_with_overrides_does_not_mutate_the_original():
    config = AppConfig()
    other = config.with_overrides({"face": {"fps": 5}})
    assert config.face.fps == 30
    assert other.face.fps == 5


def test_voice_for_language():
    config = AppConfig()
    assert config.voice_for("ar") == config.tts.voice_ar
    assert config.voice_for("en-GB") == config.tts.voice_en


def test_api_key_reads_the_environment(monkeypatch):
    monkeypatch.setenv("MY_TEST_KEY", "secret")
    config = AppConfig(llm=LLMConfig(api_key_env="MY_TEST_KEY"))
    assert config.api_key == "secret"


def test_save_roundtrip(tmp_path):
    config = AppConfig(audio=AudioConfig(sample_rate=8000), face=FaceConfig(fps=12))
    path = tmp_path / "out.yaml"
    config.save(path)
    again = AppConfig.load(path)
    assert again.audio.sample_rate == 8000
    assert again.face.fps == 12


def test_unknown_keys_are_ignored(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("face:\n  fps: 20\n  not_a_key: 3\n", encoding="utf-8")
    config = AppConfig.load(path)
    assert config.face.fps == 20
