"""Jarvice Lite packaging spike: source-side fixes found while freezing (run without a build)."""

from __future__ import annotations

import importlib
import importlib.util
import socket
import sys
from pathlib import Path

import pytest

import jarvice.models as models_mod
from jarvice.brain.context import format_boss_reply, retitle_reply
from jarvice.config import PROJECT_ROOT, JarviceConfig
from jarvice.main import _NetworkGuard, build_router, run_model_check
from jarvice.paths import AppPaths
from jarvice.reset_data import run_reset_user_data


# --- neutral title: tool replies hard-code "boss!" -------------------------------------------


def test_retitle_is_noop_for_default_title_and_rewrites_others() -> None:
    for text in ("It's 9 PM, boss!", "Which song, boss?", "Sorry boss, say that again?", "Opening YouTube."):
        assert retitle_reply(text, "boss!") == text
    assert retitle_reply("It's 9 PM, boss!", "boss") == "It's 9 PM, boss."
    assert retitle_reply("App choice memory cleared, boss!", "Sir!") == "App choice memory cleared, Sir!"
    assert retitle_reply("Sorry boss, say that again?", "Captain") == "Sorry Captain, say that again?"
    assert retitle_reply("Laptop locked, boss. Done, boss!", "boss") == "Laptop locked, boss. Done, boss."
    assert format_boss_reply("Which song, boss?", "Captain") == "Which song, Captain?"  # never doubled
    assert format_boss_reply("Opening YouTube.", "boss") == "Opening YouTube, boss."
    assert format_boss_reply("Opening YouTube.", "boss!") == "Opening YouTube, boss!"  # unchanged default


def test_neutral_title_router_never_says_boss_bang(tmp_path: Path) -> None:
    cfg = JarviceConfig(logs_dir=tmp_path / "logs", data_dir=tmp_path / "data")
    cfg.assistant.user_title = "boss"
    _, _, router = build_router(cfg)
    reply = router.handle("what time is it").reply
    assert reply.endswith(", boss.") and "boss!" not in reply
    assert "boss!" not in router.handle("thanks").reply
    router.context.reset_conversation()
    assert router.handle("quit").reply == "Standing by whenever you need me, boss."


# --- openwakeword without scipy/scikit-learn (Lite excludes them) -----------------------------


def test_openwakeword_imports_without_sklearn_via_stub(tmp_path: Path, monkeypatch) -> None:
    def _is_oww(name: str) -> bool:
        return name == "openwakeword" or name.startswith("openwakeword.")

    snapshot = {k: v for k, v in sys.modules.items() if _is_oww(k)}
    for mod in snapshot:
        del sys.modules[mod]
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a, **k: None if name in {"sklearn", "scipy"} else real_find_spec(name, *a, **k))
    monkeypatch.setitem(sys.modules, "sklearn", None)  # any real import attempt now fails
    monkeypatch.setitem(sys.modules, "scipy", None)
    try:
        assert models_mod.ensure_openwakeword_importable() is True
        oww = importlib.import_module("openwakeword")
        assert hasattr(oww, "Model")
        with pytest.raises(RuntimeError, match="scikit-learn"):
            sys.modules["openwakeword.custom_verifier_model"].train_custom_verifier()
        assert models_mod.ensure_openwakeword_importable() is False  # idempotent
    finally:  # never leak the stub (or stub-backed modules) into later tests
        for mod in [k for k in sys.modules if _is_oww(k)]:
            del sys.modules[mod]
        sys.modules.update(snapshot)


def test_stub_never_installed_when_sklearn_present(monkeypatch) -> None:
    monkeypatch.delitem(sys.modules, "openwakeword.custom_verifier_model", raising=False)
    if importlib.util.find_spec("sklearn") is None:  # pragma: no cover
        pytest.skip("sklearn not installed in this env")
    assert models_mod.ensure_openwakeword_importable() is False


# --- --check-models offline self-test ---------------------------------------------------------


def test_network_guard_blocks_and_counts_connections() -> None:
    with _NetworkGuard() as guard:
        with pytest.raises(OSError):
            socket.create_connection(("1.1.1.1", 443), timeout=0.5)
        s = socket.socket()
        with pytest.raises(OSError):
            s.connect(("8.8.8.8", 443))
        s.close()
    assert len(guard.attempts) == 2
    assert socket.create_connection.__name__ == "create_connection"  # restored


def test_check_models_reports_bundled_repo_models(tmp_path: Path, capsys) -> None:
    models = PROJECT_ROOT / "models"
    needed = [models / "faster-whisper-base.en" / "model.bin", models / "openwakeword" / "melspectrogram.onnx",
              models / "silero_vad" / "silero_vad_v6.onnx"]
    if not all(p.is_file() for p in needed):
        pytest.skip("run scripts\\fetch_models.py to populate models\\")
    import faster_whisper.vad as fw_vad

    original = fw_vad.get_assets_path
    paths = AppPaths(app_dir=PROJECT_ROOT, resource_dir=PROJECT_ROOT, data_dir=tmp_path, logs_dir=tmp_path / "logs",
                     models_dir=models, default_config_path=PROJECT_ROOT / "config.yaml")
    try:
        rc = run_model_check(JarviceConfig(), paths)
    finally:
        fw_vad.get_assets_path = original
        fw_vad.get_vad_model.cache_clear()
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "local_files_only=True" in out and "[check] network attempts: 0" in out and "RESULT: OK" in out


# --- reset: pre-delete step may already remove a target ---------------------------------------


def test_reset_treats_already_removed_target_as_deleted(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    for name in ("ducking_state.json", "music.db"):
        (data / name).write_text("{}", encoding="utf-8")
    p = AppPaths(app_dir=tmp_path, resource_dir=tmp_path, data_dir=data, logs_dir=data / "logs",
                 models_dir=tmp_path / "models", default_config_path=tmp_path / "config.yaml")
    out: list[str] = []
    rc = run_reset_user_data(p, input_fn=lambda _q: "YES", print_fn=out.append,
                             before_delete=lambda pp: (pp.data_dir / "ducking_state.json").unlink())
    assert rc == 0, out
    assert not (data / "music.db").exists()
    assert not any("Could not delete" in m for m in out)
