"""Phase 3 tests through run_voice_session with real IntentRouter & ToolRegistry."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from jarvice.audio.capture import CaptureResult
from jarvice.audio.stt import STTResult
from jarvice.audio.tts import TTSResult
from jarvice.brain.context import ConversationContext
from jarvice.brain.intents import IntentRouter
from jarvice.brain.registry import ToolRegistry
from jarvice.brain.session import run_voice_session
from jarvice.config import AppsConfig, PowerConfig
from jarvice.tools.apps import AppEntry, AppManager, launch_via_user_shell, register_app_tools
from jarvice.tools.basics import register_basic_tools
from jarvice.tools.power import PowerManager, register_power_tools


def _cap() -> CaptureResult:
    return CaptureResult(
        audio=np.zeros(1600, dtype=np.float32),
        sample_rate=16000,
        duration_s=0.1,
        peak_rms=0.05,
        vad_stopped_at=10.0,
        last_speech_at=9.2,
    )


def _tts_res() -> TTSResult:
    return TTSResult(backend="pyttsx3", synth_s=0.05, playback_started_at=10.2, total_s=0.2)


def _build_phase3_env(
    tmp_path: Path,
    dry_run: bool = True,
    apps_seed: list[AppEntry] | None = None,
):
    data_dir = tmp_path / "boss!" / "data"
    logs_dir = tmp_path / "boss!" / "logs"
    launched: list[AppEntry] = []
    closed_pids: list[set[int]] = []
    power_cmds: list[list[str]] = []

    app_manager = AppManager(
        data_dir=data_dir,
        logs_dir=logs_dir,
        apps_cfg=AppsConfig(),
        launch_fn=launched.append,
        close_windows_fn=lambda pids: closed_pids.append(set(pids)) or len(pids),
    )
    app_manager.set_apps(
        apps_seed
        or [
            AppEntry(name="Spotify", kind="uwp", target="SpotifyAB.SpotifyMusic_zpdnekdrzrea0!Spotify", exe_hint="spotify"),
            AppEntry(name="WhatsApp", kind="uwp", target="5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App", exe_hint="whatsapp"),
            AppEntry(name="Google Chrome", kind="lnk", target=r"C:\ProgramData\...\Google Chrome.lnk", exe_hint="chrome"),
            AppEntry(name="Microsoft Edge", kind="lnk", target=r"C:\ProgramData\...\Microsoft Edge.lnk", exe_hint="msedge"),
            AppEntry(name="Microsoft Teams", kind="uwp", target="MSTeams_8wekyb3d8bbwe!MSTeams", exe_hint="ms-teams"),
            AppEntry(name="Notepad", kind="uwp", target="Microsoft.WindowsNotepad_8wekyb3d8bbwe!App", exe_hint="notepad"),
        ]
    )
    power_manager = PowerManager(
        cfg=PowerConfig(dry_run=dry_run, confirm_timeout_s=10.0),
        run_cmd_fn=lambda cmd, **_kw: power_cmds.append(list(cmd)),
        lock_fn=lambda: power_cmds.append(["LOCK"]),
        sleep_fn=lambda *args: power_cmds.append(["SLEEP"]),
    )

    registry = ToolRegistry(logs_dir=logs_dir)
    register_basic_tools(registry)
    register_app_tools(registry, app_manager)
    register_power_tools(registry, power_manager)
    router = IntentRouter(registry=registry, context=ConversationContext(), user_title="boss!")
    return router, app_manager, power_manager, launched, closed_pids, power_cmds


def _run_session(router: IntentRouter, inputs: list[str | None]) -> list[str]:
    captures = iter([None if x is None else _cap() for x in inputs])
    texts = iter([x for x in inputs if x is not None])
    spoken: list[str] = []

    run_voice_session(
        router=router,
        listen_fn=lambda _t, **_kw: next(captures),
        transcribe_fn=lambda _c: STTResult(text=next(texts), language="en", elapsed_s=0.1, audio_duration_s=0.1),
        speak_fn=lambda r: spoken.append(r) or _tts_res(),
        sleep_fn=lambda _d: None,
        status_fn=lambda _s: None,
    )
    return spoken


def test_open_spotify_via_session_uses_user_shell(tmp_path: Path) -> None:
    router, _, _, launched, _, _ = _build_phase3_env(tmp_path)
    spoken = _run_session(router, ["open Spotify", None])

    assert spoken == ["Opening Spotify, boss!"]
    assert len(launched) == 1
    assert launched[0].name == "Spotify"

    # Verify real launch_via_user_shell launches via explorer.exe (non-admin shell) without shell=True
    with patch("jarvice.tools.apps.subprocess.Popen") as mock_popen:
        launch_via_user_shell(launched[0])
        mock_popen.assert_called_once_with(
            ["explorer.exe", r"shell:AppsFolder\SpotifyAB.SpotifyMusic_zpdnekdrzrea0!Spotify"],
            shell=False,
        )
        lnk_entry = AppEntry(name="Notepad++", kind="lnk", target=r"C:\Users\user!\Desktop\Notepad++.lnk")
        launch_via_user_shell(lnk_entry)
        assert mock_popen.call_args_list[1].args[0] == ["explorer.exe", r"C:\Users\user!\Desktop\Notepad++.lnk"]
        assert mock_popen.call_args_list[1].kwargs["shell"] is False


def test_close_spotify_graceful_and_force_close_and_protected_processes(tmp_path: Path) -> None:
    router, app_manager, _, _, closed_pids, _ = _build_phase3_env(tmp_path)

    fake_proc = MagicMock()
    fake_proc.pid = 42424
    fake_proc.info = {"pid": 42424, "name": "Spotify.exe"}

    # 1. Normal "close Spotify" -> graceful WM_CLOSE first, never kill()
    with (
        patch("jarvice.tools.apps.psutil.process_iter", return_value=[fake_proc]),
        patch("jarvice.tools.apps.psutil.wait_procs", return_value=([fake_proc], [])),
    ):
        spoken = _run_session(router, ["close Spotify", None])

    assert spoken == ["Closed Spotify, boss!"]
    assert closed_pids == [{42424}]
    assert not fake_proc.kill.called

    # 2. If app stays open (e.g. unsaved prompt), report honestly without force killing
    router.context.reset_conversation()
    with (
        patch("jarvice.tools.apps.psutil.process_iter", return_value=[fake_proc]),
        patch("jarvice.tools.apps.psutil.wait_procs", return_value=([], [fake_proc])),
    ):
        spoken_hang = _run_session(router, ["close Spotify", None])
    assert "prompting you to save" in spoken_hang[0]
    assert not fake_proc.kill.called

    # 3. Explicit "force close Spotify" asks confirmation; only "yes" kills
    router.context.reset_conversation()
    with (
        patch("jarvice.tools.apps.psutil.process_iter", return_value=[fake_proc]),
        patch("jarvice.tools.apps.psutil.wait_procs", return_value=([fake_proc], [])),
    ):
        spoken_force = _run_session(router, ["force close Spotify", "yes", None])
    assert "Force close Spotify, boss?" in spoken_force[0]
    assert spoken_force[1] == "Force closed Spotify."
    assert fake_proc.kill.called

    # 4. Protected processes can NEVER be closed
    for protected in ("explorer", "winlogon", "csrss", "msmpeng", "python"):
        router.context.reset_conversation()
        res = router.handle(f"force close {protected}")
        assert not res.success
        assert "protected system process" in res.reply
        assert app_manager.apps


def test_real_windows_app_index_finds_spotify_and_whatsapp(tmp_path: Path) -> None:
    """Verify real Windows Start Menu + Get-StartApps indexing under a path with '!'."""
    data_dir = tmp_path / "boss!" / "data"
    logs_dir = tmp_path / "boss!" / "logs"
    mgr = AppManager(data_dir=data_dir, logs_dir=logs_dir)
    entries = mgr.refresh_index()
    assert len(entries) > 10
    assert (data_dir / "app_index.json").exists()
    names = {e.name.lower() for e in entries}
    assert "spotify" in names
    assert "whatsapp" in names


def test_ambiguous_app_disambiguation_memory_and_forget(tmp_path: Path) -> None:
    router, app_manager, _, launched, _, _ = _build_phase3_env(tmp_path)

    # First 3 ambiguous picks -> asks "Which one, boss?", records to data/app_choices.json
    for _ in range(3):
        router.context.reset_conversation()
        spoken = _run_session(router, ["open microsoft", "Microsoft Edge", None])
        assert "Which one, boss?" in spoken[0]
        assert spoken[1] == "Opening Microsoft Edge."

    choices = json.loads(app_manager.choices_path.read_text(encoding="utf-8"))
    assert choices["microsoft"]["Microsoft Edge"] == 3

    # 4th time (>=3 picks with >=80%) -> opens Microsoft Edge directly without asking!
    router.context.reset_conversation()
    spoken_direct = _run_session(router, ["open microsoft", None])
    assert spoken_direct == ["Opening Microsoft Edge, boss!"]
    assert launched[-1].name == "Microsoft Edge"

    # Forget app choices -> clears memory and asks again on next ambiguous open
    router.context.reset_conversation()
    spoken_forget = _run_session(router, ["forget my app choices", "open microsoft", "Microsoft Teams", None])
    assert spoken_forget[0] == "App choice memory cleared, boss!"
    assert "Which one?" in spoken_forget[1]
    assert spoken_forget[2] == "Opening Microsoft Teams."


def test_open_any_app_asks_which_app_and_unknown_app_logs_unmatched(tmp_path: Path) -> None:
    router, app_manager, _, launched, _, _ = _build_phase3_env(tmp_path)

    # Vague "open any app" asks "Which app, boss?"
    spoken = _run_session(router, ["open any app", "Spotify", None])
    assert spoken == ["Which app, boss?", "Opening Spotify."]
    assert launched[-1].name == "Spotify"

    # Unknown app says "I couldn't find an app called ..." and writes logs\unmatched.log
    router.context.reset_conversation()
    spoken_unk = _run_session(router, ["open QuantumToaster99", None])
    assert spoken_unk == ["I couldn't find an app called QuantumToaster99, boss!"]
    unmatched_text = (app_manager.logs_dir / "unmatched.log").read_text(encoding="utf-8")
    assert "open_app:QuantumToaster99" in unmatched_text


def test_shutdown_confirmation_flows_and_strict_matching(tmp_path: Path) -> None:
    # 1. "shut down" -> "no" -> cancels
    router1, _, _, _, _, cmds1 = _build_phase3_env(tmp_path / "r1", dry_run=True)
    spoken_no = _run_session(router1, ["shut down", "no"])
    assert spoken_no == ["Shut down the laptop, boss? Say yes to confirm", "Cancelled."]
    assert cmds1 == []

    # 2. "shut down" -> silence -> cancels
    router2, _, _, _, _, cmds2 = _build_phase3_env(tmp_path / "r2", dry_run=True)
    spoken_silence = _run_session(router2, ["shut down", None])
    assert spoken_silence == ["Shut down the laptop, boss? Say yes to confirm", "Cancelled."]
    assert cmds2 == []

    # 3. "shut down" -> "yes" in dry_run -> speaks Dry run and does nothing
    router3, _, _, _, _, cmds3 = _build_phase3_env(tmp_path / "r3", dry_run=True)
    spoken_dry = _run_session(router3, ["shut down", "yes", None])
    assert spoken_dry == [
        "Shut down the laptop, boss? Say yes to confirm",
        "Dry run: I would shut down the laptop.",
    ]
    assert cmds3 == []

    # 4. Misheard confirmation ("yeah sure", "no") cancels immediately
    router4, _, _, _, _, cmds4 = _build_phase3_env(tmp_path / "r4", dry_run=False)
    spoken_misheard = _run_session(router4, ["shut down", "yeah sure"])
    assert spoken_misheard == ["Shut down the laptop, boss? Say yes to confirm", "Cancelled."]
    assert cmds4 == []

    router4.context.reset_conversation()
    spoken_restart_no = _run_session(router4, ["restart", "no"])
    assert spoken_restart_no == ["Restart the laptop, boss? Say yes to confirm", "Cancelled."]
    assert cmds4 == []

    # 5. Strict matching only: fuzzy/slurred "shat down" must NOT trigger shutdown
    router4.context.reset_conversation()
    match_bad = router4.match("shat down")
    assert match_bad.intent != "power_action"

    # 6. Explicit "yes" when dry_run=False executes shutdown command
    router4.context.reset_conversation()
    spoken_live = _run_session(router4, ["shut down", "yes", None])
    assert spoken_live == [
        "Shut down the laptop, boss? Say yes to confirm",
        "Shutting down the laptop now.",
    ]
    assert cmds4 == [["shutdown", "/s", "/t", "5"]]
