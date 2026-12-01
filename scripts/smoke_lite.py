"""Smoke tests against the REAL built dist\\Jarvice\\Jarvice.exe (Jarvice Lite packaging spike).

  1. --show-data-dir      frozen mode, <app_dir>\\user_data when writable, frozen build stamp, exit 0
  2. --text               neutral defaults ("boss", not "boss!"), time + alarms, Phase 4a: safe chain
                          ("what time is it and what are my alarms" -> one reply, "boss" once), safety wall
                          ("turn on dark mode and put the laptop to sleep" -> refused, nothing runs, theme unchanged),
                          non-split ("what are my alarms and reminders"), clean exit, no leftover powershell.exe
  3. read-only app_dir    write-denied copy (junctions to _internal/models) -> %LOCALAPPDATA%\\Jarvice, no crash
  4. --check-models       bundled base.en (local_files_only) + 3 wake ONNX + silero_vad, zero network attempts,
                          REAL forward passes: openwakeword predict (sklearn shim), Silero VAD, whisper transcribe (CPU)
  5. --reset-user-data    "no" cancels, "YES" wipes only user files; config.yaml + models untouched
  6. --setup wizard       scripted wizard in a temp --data-dir saves only the chosen values; cancel saves nothing
  7. distribution         README_LITE.txt, portable ZIP and SHA256SUMS.txt match the folder, no personal files
  8. --overlay-demo       real top-level JarviceOverlay window appears, closes cleanly (rc=0), and --text has none
  9. JarviceTray.exe      --background --tray-demo: no console, console.log written, JarviceTray window for that PID
                          during the demo and gone after exit (rc=0)
 10. --autostart status   prints the status, exit 0; READ-ONLY (the HKCU Run value is compared before/after)

Usage: python scripts\\smoke_lite.py   (needs psutil; .venv-lite has it)
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from datetime import datetime
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "dist" / "Jarvice"
EXE = APP / "Jarvice.exe"
TRAY_EXE = APP / "JarviceTray.exe"
RESULTS: list[tuple[str, bool, str]] = []


def run(args: list[str], *, exe: Path = EXE, stdin: str | None = None, timeout: int = 240) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(
        [str(exe), *args], input=stdin, capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=timeout, cwd=str(exe.parent), env=env,
    )


def record(name: str, ok: bool, detail: str) -> None:
    RESULTS.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def no_crash(out: str) -> bool:
    return not re.search(r"Traceback \(most recent call last\)|ModuleNotFoundError|ImportError|DLL load failed", out)


def _helper_powershells(since: float) -> list[int]:
    found = []
    for p in psutil.process_iter(["pid", "name", "cmdline", "create_time"]):
        try:
            if (p.info["name"] or "").lower() == "powershell.exe" and p.info["create_time"] >= since - 1:
                cl = " ".join(p.info["cmdline"] or [])
                if cl.rstrip().endswith("-Command -"):
                    found.append(p.info["pid"])
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return found


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------


def test1_show_data_dir() -> None:
    preexisting = (APP / "user_data").exists()
    res = run(["--show-data-dir"])
    out = res.stdout + res.stderr
    exe_mtime = datetime.fromtimestamp(EXE.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    checks = {
        "exit 0": res.returncode == 0,
        "frozen": "mode:        frozen" in out,
        "portable data_dir": f"data_dir:    {APP / 'user_data'}  (portable: app folder is writable)" in out,
        "logs under data_dir": f"logs_dir:    {APP / 'user_data' / 'logs'}" in out,
        "config next to exe": f"config:      {APP / 'config.yaml'}" in out,
        "frozen stamp": f"build:       v0.1.0 | exe_mtime={exe_mtime}" in out,
        "no src scan": "src_mtime" not in out and "git=" not in out,
        "no crash": no_crash(out),
    }
    ud = APP / "user_data"
    if ud.exists() and not preexisting and not any(ud.iterdir()):
        ud.rmdir()  # empty folder created by the write test; never ship it
    bad = [k for k, v in checks.items() if not v]
    record("1 --show-data-dir", not bad, "ok" if not bad else f"failed: {bad}\n{out}")


def _theme_values() -> tuple:
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize") as k:
            return tuple(winreg.QueryValueEx(k, n)[0] for n in ("AppsUseLightTheme", "SystemUsesLightTheme"))
    except OSError:
        return ("?", "?")


def _turns(out: str) -> list[tuple[str, str]]:
    """(reply, following TTS status line) pairs from --text output."""
    pairs: list[tuple[str, str]] = []
    for ln in out.splitlines():
        if "Jarvice> " in ln:
            pairs.append((ln.split("Jarvice> ", 1)[1].strip(), ""))
        elif ln.strip().startswith("[TTS=") and pairs and not pairs[-1][1]:
            pairs[-1] = (pairs[-1][0], ln.strip())
    return pairs


TEXT_SCRIPT = [
    "what time is it and what are my alarms",          # Phase 4a: safe read-only chain (first reply -> "boss" once)
    "what time is it",
    "what are my alarms",
    "turn on dark mode and put the laptop to sleep",   # Phase 4a: destructive safety wall (nothing may run)
    "what are my alarms and reminders",                # Phase 4a: natural "and" -> must stay unsplit
    "quit",
]


def test2_text_mode(tmp: Path) -> None:
    data = tmp / "t2_data"
    start = time.time()
    theme_before = _theme_values()
    res = run(["--data-dir", str(data), "--text", "--offline-tts"], stdin="\n".join(TEXT_SCRIPT) + "\n")
    theme_after = _theme_values()
    out = res.stdout + res.stderr
    turns = _turns(out)
    replies = [r for r, _ in turns]
    by_reply = {r: t for r, t in turns}
    leftovers: list[int] = []
    deadline = time.time() + 10
    while time.time() < deadline:
        leftovers = [pid for pid in _helper_powershells(start) if psutil.pid_exists(pid)]
        if not leftovers:
            break
        time.sleep(0.5)
    actions_log = data / "logs" / "actions.log"
    alog = actions_log.read_text(encoding="utf-8", errors="replace") if actions_log.is_file() else ""
    chain_reply = next((r for r in replies if r.startswith("It's ") and "and you have no active alarms" in r), "")
    wall_reply = next((r for r in replies if r.startswith("For safety")), "")
    unsplit_reply = replies[4] if len(replies) == 6 else ""  # reply to "what are my alarms and reminders"
    checks = {
        "exit 0": res.returncode == 0,
        "6 replies": len(turns) == 6,
        "time answered": any(r.startswith("It's ") and "alarm" not in r for r in replies),
        "neutral title 'boss'": any(", boss" in r for r in replies) and not any("boss!" in r for r in replies),
        "alarms answered": any("alarm" in r.lower() for r in replies),
        "chain: one combined reply": bool(chain_reply) and "chain=2 ran=2 ok" in by_reply.get(chain_reply, ""),
        "chain: 'boss' once": chain_reply.count("boss") == 1,
        "wall: refused": wall_reply == "For safety, please ask for sleep on its own, boss."
        and "chain=2 ran=0 refused:sleep" in by_reply.get(wall_reply, ""),
        "wall: nothing executed": "refused destructive=sleep" in alog and "tool:set_setting" not in alog
        and "tool:power_action" not in alog and theme_before == theme_after,
        "non-split: single command": bool(unsplit_reply) and "chain=" not in by_reply.get(unsplit_reply, "chain="),
        "clean quit": any("Standing by" in r for r in replies),
        "offline TTS (pyttsx3/comtypes)": "TTS=pyttsx3" in out,
        "frozen stamp": "exe_mtime=" in out,
        "no setup wizard in --text": "=== Jarvice setup ===" not in out and not (data / "user_config.yaml").exists(),
        "no leftover powershell.exe": not leftovers,
        "no crash": no_crash(out),
    }
    bad = [k for k, v in checks.items() if not v]
    record("2 --text + Phase 4a chains", not bad,
           ("replies=" + " | ".join(replies) + f" | theme unchanged={theme_before == theme_after}") if not bad
           else f"failed: {bad}\n{out}")


def _junction(link: Path, target: Path) -> None:
    subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)


def test3_read_only_app_dir(tmp: Path) -> None:
    ro = tmp / "ro_app"
    ro.mkdir()
    shutil.copy2(EXE, ro / "Jarvice.exe")
    shutil.copy2(APP / "config.yaml", ro / "config.yaml")
    _junction(ro / "_internal", APP / "_internal")
    _junction(ro / "models", APP / "models")
    user = os.environ.get("USERNAME", "")
    denied = False
    try:
        subprocess.run(["icacls", str(ro), "/deny", f"{user}:(W)"], check=True, capture_output=True)
        denied = True
        probe_ok = True
        try:
            (ro / "probe.tmp").write_text("x")
            probe_ok = False  # write unexpectedly allowed
            (ro / "probe.tmp").unlink()
        except OSError:
            pass
        res = run(["--show-data-dir"], exe=ro / "Jarvice.exe")
        out = res.stdout + res.stderr
        m = re.search(r"data_dir:\s+(.+?)\s+\((.+)\)", out)
        data_dir = Path(m.group(1)) if m else None
        res2 = run(["--data-dir", str(tmp / "t3_data"), "--check-models"], exe=ro / "Jarvice.exe")
        out2 = res2.stdout + res2.stderr
        checks = {
            "write really denied": probe_ok,
            "exit 0": res.returncode == 0,
            "falls back to %LOCALAPPDATA%\\Jarvice": data_dir is not None and data_dir.name == "Jarvice"
            and data_dir.parent.name.lower() == "local" and "read-only" in (m.group(2) if m else ""),
            "no user_data created in app dir": not (ro / "user_data").exists(),
            "read-only app still loads models": res2.returncode == 0 and "RESULT: OK" in out2,
            "no crash": no_crash(out) and no_crash(out2),
        }
        bad = [k for k, v in checks.items() if not v]
        record("3 read-only app_dir", not bad, f"data_dir={data_dir}" if not bad else f"failed: {bad}\n{out}\n{out2}")
    finally:
        if denied:
            subprocess.run(["icacls", str(ro), "/remove:d", user], capture_output=True)
        for j in ("_internal", "models"):
            try:
                os.rmdir(ro / j)  # removes the junction only, never its target
            except OSError:
                pass
        shutil.rmtree(ro, ignore_errors=True)


def test4_offline_models(tmp: Path) -> None:
    res = run(["--data-dir", str(tmp / "t4_data"), "--check-models"])
    out = res.stdout + res.stderr
    models = APP / "models"
    checks = {
        "exit 0 + RESULT OK": res.returncode == 0 and "[check] RESULT: OK" in out,
        "base.en bundled local_files_only": f"{models / 'faster-whisper-base.en'} local_files_only=True device=cpu fallback=False" in out,
        "silero bundled": f"silero_vad: {models / 'silero_vad' / 'silero_vad_v6.onnx'} (bundled)" in out,
        "wake model bundled": f"wake model: {models / 'openwakeword' / 'hey_jarvis_v0.1.onnx'} (bundled)" in out,
        "melspectrogram bundled": f"wake melspectrogram: {models / 'openwakeword' / 'melspectrogram.onnx'}" in out,
        "embedding bundled": f"wake embedding: {models / 'openwakeword' / 'embedding_model.onnx'}" in out,
        "zero network": "[check] network attempts: 0" in out,
        "nothing from site-packages": "site-packages" not in out.replace("[check] site-packages data reads: 0", ""),
        "sklearn shim active": "[check] scikit-learn/scipy: absent -> Lite shim active" in out,
        "infer openwakeword predict": "[check] infer openwakeword predict: PASS" in out and "embedding_updated=True" in out,
        "infer silero_vad": "[check] infer silero_vad forward: PASS" in out,
        "infer whisper cpu": "[check] infer whisper transcribe (cpu): PASS" in out and "duration=3.00s" in out,
        "no cudnn next to ctranslate2": "[check] cudnn64_9.dll next to ctranslate2: absent" in out,
        "onnx sessions from models": "[check] onnx sessions: 4 created, 4 from model dirs" in out,
        "zero site-packages data reads": "[check] site-packages data reads: 0" in out,
        "no crash": no_crash(out),
    }
    bad = [k for k, v in checks.items() if not v]
    timing = re.search(r"load\+vad=([\d.]+)s", out)
    infer = {}
    for k in ("openwakeword predict", "silero_vad forward", "whisper transcribe"):
        m = re.search(rf"infer {k}[^:]*: PASS .*?time=([\d.]+)s", out)
        infer[k] = m.group(1) if m else "?"
    probe = re.search(r"speech probe \(offline Windows voice, informational\): (.+)", out)
    detail = (f"load+vad={timing.group(1) if timing else '?'}s, infer wake={infer['openwakeword predict']}s "
              f"vad={infer['silero_vad forward']}s whisper={infer['whisper transcribe']}s, network=0, "
              f"probe: {probe.group(1) if probe else 'skipped'}")
    record("4 offline models + real inference", not bad, detail if not bad else f"failed: {bad}\n{out}")


def test5_reset(tmp: Path) -> None:
    data = tmp / "t5_data"
    (data / "logs").mkdir(parents=True)
    user_files = [data / n for n in ("spotify_token", "music.db", "app_index.json", "app_choices.json",
                                     "user_config.yaml", "reminders.db", "ducking_state.json")]
    for f in user_files:
        f.write_text("{}" if f.suffix == ".json" else "x", encoding="utf-8")
    (data / "wake_samples").mkdir()
    (data / "wake_samples" / "attempt_01.wav").write_bytes(b"RIFF")
    (data / "logs" / "jarvice.log").write_text("log", encoding="utf-8")
    keep = data / "my_notes.txt"
    keep.write_text("not Jarvice's", encoding="utf-8")
    targets = [*user_files, data / "wake_samples", data / "logs" / "jarvice.log"]
    cfg_hash, model_hash = _sha(APP / "config.yaml"), _sha(APP / "models" / "openwakeword" / "hey_jarvis_v0.1.onnx")

    res_no = run(["--data-dir", str(data), "--reset-user-data"], stdin="no\n")
    after_no = all(t.exists() for t in targets)
    res_yes = run(["--data-dir", str(data), "--reset-user-data"], stdin="YES\n")
    out = res_no.stdout + res_yes.stdout + res_no.stderr + res_yes.stderr
    checks = {
        "'no' cancels (exit 1)": res_no.returncode == 1 and "Cancelled" in res_no.stdout and after_no,
        "'YES' wipes user files (exit 0)": res_yes.returncode == 0 and not any(t.exists() for t in targets),
        "unrelated file kept": keep.exists(),
        "config.yaml intact": _sha(APP / "config.yaml") == cfg_hash,
        "models intact": _sha(APP / "models" / "openwakeword" / "hey_jarvis_v0.1.onnx") == model_hash
        and (APP / "models" / "faster-whisper-base.en" / "model.bin").is_file(),
        "no crash": no_crash(out),
    }
    bad = [k for k, v in checks.items() if not v]
    record("5 --reset-user-data", not bad, "ok" if not bad else f"failed: {bad}\n{out}")


def test6_setup_wizard(tmp: Path) -> None:
    import yaml

    data = tmp / "t6_data"
    cfg_hash = _sha(APP / "config.yaml")
    # title, mic number (default), keep mic, heard greeting, ack 2=chime, skip Spotify, save
    res = run(["--data-dir", str(data), "--setup", "--offline-tts"], stdin="Tester\n\n\n\n2\n\n\n")
    out = res.stdout + res.stderr
    ucfg = data / "user_config.yaml"
    saved = yaml.safe_load(ucfg.read_text(encoding="utf-8")) if ucfg.is_file() else None
    cancel_data = tmp / "t6_cancel"
    res_c = run(["--data-dir", str(cancel_data), "--setup", "--offline-tts"], stdin="Tester\n")  # then EOF
    out_c = res_c.stdout + res_c.stderr
    peak = re.search(r"Peak level: ([\d.]+)\s+\(status: (\w+)\)", out)
    checks = {
        "exit 0": res.returncode == 0,
        "all 5 steps shown": all(f"Step {i}/5" in out for i in range(1, 6)),
        "mic test ran": peak is not None,
        "greeting played": "(played with pyttsx3)" in out,
        "wake model ready": 'Wake word "Hey Jarvis": ready (bundled model)' in out,
        "saved only chosen values": saved == {"setup_completed": True, "assistant": {"user_title": "Tester"},
                                              "audio": {"input_device": None}, "wake_word": {"wake_ack": "chime"}},
        "config.yaml untouched": _sha(APP / "config.yaml") == cfg_hash,
        "cancel exit 1": res_c.returncode == 1 and "nothing was saved" in out_c,
        "cancel wrote nothing": not (cancel_data / "user_config.yaml").exists(),
        "no crash": no_crash(out) and no_crash(out_c),
    }
    bad = [k for k, v in checks.items() if not v]
    record("6 --setup wizard (scripted)", not bad,
           f"mic peak={peak.group(1)} ({peak.group(2)}), saved={saved}" if not bad else f"failed: {bad}\n{out}\n{out_c}")


def test7_distribution() -> None:
    zips = sorted(APP.parent.glob("Jarvice-Lite-v*-win64.zip"))
    sums = APP.parent / "SHA256SUMS.txt"
    checks: dict[str, bool] = {
        "README_LITE.txt next to exe": (APP / "README_LITE.txt").is_file(),
        "no installer marker in portable folder": not (APP / "jarvice_installed.marker").exists(),
        "zip present": len(zips) == 1,
        "SHA256SUMS.txt present": sums.is_file(),
    }
    detail = ""
    if len(zips) == 1 and sums.is_file():
        z = zips[0]
        checks["sha256 matches"] = f"{_sha(z)} *{z.name}" in sums.read_text(encoding="utf-8")
        with zipfile.ZipFile(z) as zf:
            names = zf.namelist()
        norm = {n.replace(os.sep, "/") for n in names}
        on_disk = {"Jarvice/" + p.relative_to(APP).as_posix() for p in APP.rglob("*")
                   if p.is_file() and p.relative_to(APP).parts[0] != "user_data"}
        checks["zip == folder"] = norm == on_disk
        checks["zip has exe/readme/models"] = {"Jarvice/Jarvice.exe", "Jarvice/JarviceTray.exe", "Jarvice/README_LITE.txt",
                                               "Jarvice/models/silero_vad/silero_vad_v6.onnx"} <= norm
        personal = {"user_config.yaml", "spotify_token", "music.db", "reminders.db", "learning.db", "jarvice_installed.marker"}
        checks["no personal files in zip"] = not any(
            n.lower().split("/")[-1] in personal or "/user_data/" in n.lower() for n in norm)
        detail = f"{z.name} {z.stat().st_size / (1024 * 1024):.1f} MB, {len(names)} files, sha256 ok"
    bad = [k for k, v in checks.items() if not v]
    record("7 distribution artifacts", not bad, detail if not bad else f"failed: {bad}")


def _overlay_window_for_pid(pid: int) -> int:
    """Return a JarviceOverlay window owned by `pid` (0 if none).

    Only windows of the process under test count: a Jarvice running normally from source shows its own idle pill,
    which must not make this check pass or fail.
    """
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    user32.FindWindowExW.restype = wintypes.HWND
    hwnd = None
    while True:
        hwnd = user32.FindWindowExW(None, hwnd, "JarviceOverlay", None)
        if not hwnd:
            return 0
        owner = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        if owner.value == pid:
            return int(hwnd)


def test8_overlay_demo(tmp: Path) -> None:
    d8 = tmp / "t8_overlay"
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"

    proc = subprocess.Popen(
        [str(EXE), "--overlay-demo", "4", "--data-dir", str(d8)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(EXE.parent),
        env=env,
    )
    saw_window = False
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        if _overlay_window_for_pid(proc.pid):
            saw_window = True
            break
        if proc.poll() is not None:
            break
        time.sleep(0.05)

    out, err = proc.communicate(timeout=30)
    out = out or ""
    err = err or ""

    window_gone = False
    gone_deadline = time.monotonic() + 2.0
    while time.monotonic() < gone_deadline:
        if not _overlay_window_for_pid(proc.pid):
            window_gone = True
            break
        time.sleep(0.05)

    # Confirm --text never creates an overlay window
    d8_text = tmp / "t8_text"
    text_proc = subprocess.Popen(
        [str(EXE), "--text", "--offline-tts", "--data-dir", str(d8_text)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(EXE.parent),
        env=env,
    )
    text_saw_window = False
    t_deadline = time.monotonic() + 2.5
    while time.monotonic() < t_deadline:
        if _overlay_window_for_pid(text_proc.pid):
            text_saw_window = True
            break
        if text_proc.poll() is not None:
            break
        time.sleep(0.05)
    t_out, t_err = text_proc.communicate(input="exit\n", timeout=30)

    checks = {
        "rc==0": proc.returncode == 0,
        "no crash": no_crash(out + "\n" + err),
        "window appeared": saw_window,
        "window closed": window_gone,
        "no overlay in --text": not text_saw_window,
        "--text rc==0": text_proc.returncode == 0 and no_crash((t_out or "") + "\n" + (t_err or "")),
    }
    bad = [k for k, v in checks.items() if not v]
    detail = "JarviceOverlay window created, exited cleanly, none in --text"
    if bad:
        detail = f"failed: {bad} | out={out.strip()[-180:]!r}"
    record("8 overlay demo", not bad, detail)


def _tray_window_for_pid(pid: int) -> int:
    """Return a JarviceTray window owned by `pid` or its children (0 if none); JarviceTray.exe is a launcher stub,
    so the window belongs to its child Jarvice.exe. A normally running Jarvice never counts."""
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32")
    user32.FindWindowExW.argtypes = [wintypes.HWND, wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR]
    user32.FindWindowExW.restype = wintypes.HWND
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    pids = {pid}
    try:
        pids |= {c.pid for c in psutil.Process(pid).children(recursive=True)}
    except psutil.Error:
        pass
    hwnd = None
    while True:
        hwnd = user32.FindWindowExW(None, hwnd, "JarviceTray", None)
        if not hwnd:
            return 0
        owner = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        if owner.value in pids:
            return int(hwnd)


def test9_tray_demo(tmp: Path) -> None:
    d9 = tmp / "t9_tray"
    if not TRAY_EXE.is_file():
        record("9 tray demo", False, f"{TRAY_EXE.name} missing")
        return
    proc = subprocess.Popen(
        [str(TRAY_EXE), "--background", "--tray-demo", "3", "--data-dir", str(d9)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=str(APP),
    )
    saw_window = False
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        if _tray_window_for_pid(proc.pid):
            saw_window = True
            break
        if proc.poll() is not None:
            break
        time.sleep(0.05)
    rc = proc.wait(timeout=60)
    from ctypes import wintypes

    u32 = ctypes.WinDLL("user32")
    u32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
    u32.FindWindowW.restype = wintypes.HWND
    # The demo window is titled with this data dir's instance key; it must be gone once the launcher returned.
    import hashlib, getpass  # noqa: E401
    key = hashlib.sha1(f"{getpass.getuser().lower()}|{str(d9.resolve()).lower()}".encode("utf-8", "replace")).hexdigest()[:16]
    gone = not u32.FindWindowW("JarviceTray", f"JarviceTray_{key}")
    log = d9 / "logs" / "console.log"
    text = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
    checks = {
        "rc==0": rc == 0,
        "console.log written": bool(text),
        "no console window": "console_window=0" in text,
        "tray window appeared": saw_window,
        "tray window gone": gone,
        "all states cycled": "states=idle,listening,thinking,speaking,paused,game,error,idle" in text,
        "no crash": no_crash(text),
    }
    bad = [k for k, v in checks.items() if not v]
    detail = "JarviceTray.exe: no console, console.log written, tray window shown then removed"
    record("9 tray demo", not bad, detail if not bad else f"failed: {bad} | log={text.strip()[-200:]!r}")


def _run_value() -> str | None:
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Run") as key:
            return str(winreg.QueryValueEx(key, "Jarvice")[0])
    except OSError:
        return None


def test10_autostart_status(tmp: Path) -> None:
    before = _run_value()
    res = run(["--autostart", "status", "--data-dir", str(tmp / "t10")], timeout=120)
    after = _run_value()
    out = (res.stdout or "") + "\n" + (res.stderr or "")
    checks = {
        "rc==0": res.returncode == 0,
        "status printed": "Start with Windows:" in out,
        "expected command names JarviceTray.exe": "JarviceTray.exe\" --background" in out,
        "registry unchanged": before == after,
        "no crash": no_crash(out),
    }
    bad = [k for k, v in checks.items() if not v]
    first = out.strip().splitlines()[0] if out.strip() else ""
    record("10 autostart status", not bad, f"read-only: {first}" if not bad else f"failed: {bad} | out={out.strip()[-200:]!r}")


def main() -> int:
    if not EXE.is_file():
        print(f"{EXE} not found - run scripts\\build_lite.py first")
        return 1
    tmp = Path(tempfile.mkdtemp(prefix="jarvice_lite_smoke_"))
    try:
        for fn in (test1_show_data_dir, lambda: test2_text_mode(tmp), lambda: test3_read_only_app_dir(tmp),
                   lambda: test4_offline_models(tmp), lambda: test5_reset(tmp), lambda: test6_setup_wizard(tmp),
                   test7_distribution, lambda: test8_overlay_demo(tmp), lambda: test9_tray_demo(tmp),
                   lambda: test10_autostart_status(tmp)):
            try:
                fn()
            except Exception as exc:  # a crashing check is a failed check, keep going
                record(getattr(fn, "__name__", "test"), False, f"{type(exc).__name__}: {exc}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    passed = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"\nLite smoke: {passed}/{len(RESULTS)} passed")
    return 0 if passed == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
