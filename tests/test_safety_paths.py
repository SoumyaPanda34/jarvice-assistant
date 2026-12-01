"""Security, tool-whitelist, hotkey parsing, and C:\\Users\\user! path-safety tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from jarvice.audio.wakeword import parse_hotkey
from jarvice.brain.registry import ToolPermissionError, ToolRegistry
from jarvice.tools.basics import register_basic_tools


def test_unregistered_shell_tool_is_blocked_and_logged(tmp_path: Path) -> None:
    """Verify arbitrary/non-whitelisted tools cannot be invoked and are logged."""
    logs_dir = tmp_path / "boss!" / "logs"
    registry = ToolRegistry(logs_dir=logs_dir)
    register_basic_tools(registry, screenshots_dir=tmp_path / "boss!" / "shots")

    with pytest.raises(ToolPermissionError):
        registry.execute("run_shell", {"cmd": "whoami"})

    log_file = logs_dir / "actions.log"
    assert log_file.exists()
    assert "blocked:run_shell" in log_file.read_text(encoding="utf-8")


def test_unexpected_tool_argument_rejected(tmp_path: Path) -> None:
    """Verify unexpected or wrong-typed arguments fail validation before execution."""
    registry = ToolRegistry(logs_dir=tmp_path / "logs")
    register_basic_tools(registry)

    with pytest.raises(ValueError):
        registry.validate_args("get_time", {"shell": "calc.exe"})

    with pytest.raises(ValueError):
        registry.validate_args("web_search", {"query": 12345})


def test_parse_hotkey_ctrl_alt_j() -> None:
    mods, vk = parse_hotkey("ctrl+alt+j")
    assert (mods & 0x0002) != 0  # MOD_CONTROL
    assert (mods & 0x0001) != 0  # MOD_ALT
    assert vk == ord("J")
