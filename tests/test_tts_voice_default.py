"""Default edge-tts voice (en-GB-SoniaNeural) is consistent across code, shipped config and the test fixture."""

from __future__ import annotations

from pathlib import Path

import yaml

from jarvice.config import DEFAULT_TTS_VOICE, PROJECT_ROOT, TTSConfig, load_config
from jarvice.paths import AppPaths


def test_default_tts_voice_is_sonia_everywhere() -> None:
    assert DEFAULT_TTS_VOICE == "en-GB-SoniaNeural"
    assert TTSConfig().voice == DEFAULT_TTS_VOICE
    shipped = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    assert shipped["tts"]["voice"] == DEFAULT_TTS_VOICE
    fixture = yaml.safe_load((Path(__file__).parent / "fixtures" / "test_config.yaml").read_text(encoding="utf-8"))
    assert fixture["tts"]["voice"] == DEFAULT_TTS_VOICE
    for src in (PROJECT_ROOT / "jarvice").rglob("*.py"):
        assert "RyanNeural" not in src.read_text(encoding="utf-8"), src


def test_fresh_data_dir_resolves_sonia_and_user_override_still_wins(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    paths = AppPaths(app_dir=tmp_path, resource_dir=tmp_path, data_dir=data, logs_dir=data / "logs",
                     models_dir=tmp_path / "models", default_config_path=PROJECT_ROOT / "config.yaml")
    assert load_config(paths=paths).tts.voice == "en-GB-SoniaNeural"  # no user_config.yaml
    (data / "user_config.yaml").write_text("tts:\n  voice: en-GB-RyanNeural\n", encoding="utf-8")
    assert load_config(paths=paths).tts.voice == "en-GB-RyanNeural"  # personal override still respected
