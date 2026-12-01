# Jarvice

**An offline-first voice assistant for Windows 10/11.** Say "Hey Jarvis" (or press `Ctrl+Alt+J`) and talk to your PC:
open apps, play music, set reminders, change system settings and ask quick questions. Speech recognition and the
wake word run locally on the CPU, and no audio leaves the machine.

日本語の説明は [README.ja.md](README.ja.md) をご覧ください。

> Portfolio project, shared for evaluation. See [LICENSE](LICENSE) (all rights reserved).

---

## Highlights

| Area | What it does |
|---|---|
| **Wake word & hotkey** | "Hey Jarvis" via openWakeWord (ONNX) with automatic gain control and a verification pass; a global `Ctrl+Alt+J` hotkey always works as a fallback. |
| **Local speech-to-text** | faster-whisper `base.en` on the CPU (int8), Silero VAD endpointing, and an optional GPU second pass (`large-v3-turbo`) for song titles. |
| **Natural voice** | edge-tts neural voice (`en-GB-SoniaNeural`) with streaming playback, a phrase cache, and an automatic offline fallback to the Windows voice (pyttsx3). |
| **Intent router** | Deterministic, whitelisted tools with strict argument validation and an audit log. Supports multi-turn follow-ups ("which one?"), command chaining ("what time is it and what are my alarms") and fuzzy/phonetic matching for noisy transcripts. |
| **Optional LLM fallback** | Unmatched phrases can go to Google Gemini or a local Ollama model. A safety wall prevents the LLM from triggering destructive actions (power, closing apps, installs); those always need a direct voice command plus a spoken "yes". |
| **Tools** | Apps (Start-menu index, open/close with protected processes), power (dry-run by default), volume/brightness/Wi-Fi/Bluetooth/theme, reminders/alarms/timers, music (Spotify desktop/Web API with PKCE, YouTube fallback), winget installs, web search, weather, screenshots. |
| **Personal learning** | Remembers facts you tell it (secrets refused), runs your own voice routines ("when I say study mode, ...", safety-checked), learns from corrections ("no, I said Arijit"), and offers habit-based nudges or shortcuts. Never acts on its own; all data stays local in SQLite. |
| **Desktop UI** | A floating "island" overlay (Win32 layered window, vsync-paced 60 fps) that morphs from a pill to a listening dome to a reply card. |
| **Everyday app** | System tray icon, no console window, start with Windows (per-user registry), single instance, and **game mode**: it releases the microphone and unloads models while a fullscreen game runs. |
| **Packaging** | "Lite" PyInstaller build (~250 MB ZIP, CPU-only, models bundled), an Inno Setup per-user installer, a first-run setup wizard, and a 10-step smoke test against the real EXE. |

## Architecture

```
jarvice/
  audio/     capture.py (mic + VAD) · wakeword.py (openWakeWord + AGC + hotkey) · stt.py (faster-whisper)
             tts.py (edge-tts / pyttsx3, cache, degrade policy) · ducking.py (lowers music while listening)
  brain/     intents.py (router + safety rules) · chaining.py · context.py (multi-turn state) · learning.py (personal learning)
             registry.py (tool whitelist + audit) · session.py (conversation loop) · llm.py (Gemini / Ollama)
  tools/     apps · power · media (Spotify/YouTube ranking) · settings · reminders · installer · basics
  ui/        overlay.py (pure-ctypes Win32 layered window, liquid-glass rendering with PIL/numpy)
  system/    tray.py · gamemode.py · autostart.py · single_instance.py · background.py · runtime.py
  main.py    CLI entry point and voice loop · onboarding.py (setup wizard) · paths.py (portable/installed data)
packaging/   PyInstaller spec, tray launcher stub, Inno Setup script, end-user README
scripts/     build_lite.py (build + privacy scan + ZIP/SHA256) · smoke_lite.py · fetch_models.py · benchmarks
tests/       540 pytest tests (fakes only: no real network, registry, microphone or system settings changes)
```

Design principles:
- **Safety first.** Every action is a registered tool with validated arguments. Destructive actions need explicit
  confirmation, and power actions default to dry-run.
- **Offline by default.** The internet is used only for the online voice, web lookups you ask for, music, and the
  optional LLM.
- **No new dependencies for UI.** The tray, overlay and window handling are written directly against Win32 via
  `ctypes`.
- **Personal data stays out of the code.** Settings live in a per-user `user_config.yaml` outside the repository.

## Running from source

Requirements: Windows 10/11 (64-bit), **Python 3.12**, a microphone.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe scripts\fetch_models.py      # downloads base.en + wake word models (~150 MB)
.\.venv\Scripts\python.exe -m jarvice                   # first start opens a short setup wizard
```

Useful modes:

```powershell
.\.venv\Scripts\python.exe -m jarvice --text            # type instead of speaking
.\.venv\Scripts\python.exe -m jarvice --check-models    # offline self-test of all models
.\.venv\Scripts\python.exe -m jarvice --overlay-demo    # preview the floating overlay
.\.venv\Scripts\pythonw.exe JarviceTray.pyw             # tray mode, no console window
.\.venv\Scripts\python.exe -m pytest -q                 # run the test suite
```

Example commands: "what time is it", "open notepad", "play Believer", "set a timer for 5 minutes",
"turn the volume down a bit", "turn on dark mode", "what's the battery", "pause listening",
"remember that my sister's birthday is 12 March", "when I say study mode, turn on dark mode and open notepad".

## Building the Lite distribution

```powershell
py -3.12 -m venv .venv-lite
.\.venv-lite\Scripts\python.exe -m pip install -r requirements-build.txt
.\.venv-lite\Scripts\python.exe scripts\build_lite.py --smoke
```

This produces `dist\Jarvice\` (`Jarvice.exe` console + `JarviceTray.exe`), a portable ZIP with `SHA256SUMS.txt`,
and, if Inno Setup 6 is installed, an installer.

## Tech stack

Python 3.12 · faster-whisper / CTranslate2 · openWakeWord · Silero VAD · ONNX Runtime · edge-tts · pyttsx3 ·
sounddevice · rapidfuzz · APScheduler · spotipy · Pillow · numpy · psutil · PyInstaller · Inno Setup · pytest

## License

Copyright © 2026 Soumyadeep Panda. All rights reserved. The source is public for viewing and evaluation only; see
[LICENSE](LICENSE).
