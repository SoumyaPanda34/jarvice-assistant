"""First-run setup wizard (plain console, stdlib + already-bundled sounddevice/numpy only).

Runs automatically on interactive voice startup when <data_dir>\\user_config.yaml does not exist yet,
or on demand with --setup. Steps: title, microphone check, speaker/TTS check, wake ack style, optional
Spotify Client ID. Only the chosen values (plus setup_completed: true) are written to user_config.yaml;
config.yaml is never modified. Ctrl+C / end of input cancels without writing anything.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml

from jarvice.config import JarviceConfig, read_yaml_mapping
from jarvice.config_migration import USER_CONFIG_HEADER, _atomic_write
from jarvice.paths import AppPaths

SETUP_FLAG_KEY = "setup_completed"
MIC_TEST_SECONDS = 3.0
MIC_SAMPLE_RATE = 16000
MIC_SILENT_PEAK = 0.01
MIC_CLIP_PEAK = 0.95
MAX_TITLE_LEN = 32
WAKE_ACK_CHOICES: tuple[tuple[str, str], ...] = (
    ("speech", "a short spoken reply such as \"Yeah?\" or \"Go ahead.\""),
    ("chime", "a quick two-tone chime (fastest, no voice)"),
)
SPOTIFY_CLIENT_ID_RE = re.compile(r"^[0-9a-fA-F]{32}$")
SPOTIFY_ORDER_WITH_API: list[str] = ["spotify_api", "spotify_uri", "youtube"]

# CLI modes that must never open the wizard automatically (they are one-shot / non-voice commands).
NO_AUTO_SETUP_FLAGS: tuple[str, ...] = (
    "setup",
    "no_setup",
    "text",
    "check_models",
    "llm_status",
    "show_data_dir",
    "reset_user_data",
    "migrate_config",
    "list_devices",
    "tts_test",
    "wake_test",
    "spotify_login",
    "spotify_status",
    "spotify_test",
    "spotify_debug",
)


class SetupCancelled(Exception):
    """Raised when the user presses Ctrl+C or input ends; nothing is written."""


# --------------------------------------------------------------------------- first-run detection


def needs_first_run_setup(paths: AppPaths) -> bool:
    """First run == no user_config.yaml in the data folder yet (an existing file is never re-prompted)."""
    return not paths.user_config_path.exists()


def _flag_set(args: argparse.Namespace, name: str) -> bool:
    value = getattr(args, name, None)
    return value not in (None, False)


def should_run_first_time_setup(
    args: argparse.Namespace,
    paths: AppPaths,
    *,
    interactive: bool | None = None,
) -> bool:
    """True only for an interactive voice startup with no user_config.yaml and no opt-out flag."""
    if any(_flag_set(args, name) for name in NO_AUTO_SETUP_FLAGS):
        return False
    if not needs_first_run_setup(paths):
        return False
    if interactive is None:
        try:
            interactive = bool(sys.stdin and sys.stdin.isatty())
        except (AttributeError, ValueError, OSError):
            interactive = False
    return bool(interactive)


# --------------------------------------------------------------------------- microphone helpers


@dataclass(slots=True)
class MicLevel:
    peak: float
    rms: float
    status: str  # "silent" | "ok" | "clipping"
    message: str


def analyze_mic_level(samples: np.ndarray | None) -> MicLevel:
    """Classify a test recording by its peak level (silent < 0.01, clipping > 0.95)."""
    if samples is None:
        return MicLevel(0.0, 0.0, "silent", "No audio was captured. Check that the microphone is plugged in and allowed.")
    data = np.asarray(samples, dtype=np.float32).reshape(-1)
    if data.size == 0:
        return MicLevel(0.0, 0.0, "silent", "No audio was captured. Check that the microphone is plugged in and allowed.")
    data = np.nan_to_num(data)
    peak = float(np.max(np.abs(data)))
    rms = float(np.sqrt(np.mean(np.square(data))))
    if peak < MIC_SILENT_PEAK:
        return MicLevel(
            peak, rms, "silent",
            "WARNING: the microphone looks silent or muted. Check the mute switch, Windows Settings > "
            "Privacy & security > Microphone, and that the right input device is selected.",
        )
    if peak > MIC_CLIP_PEAK:
        return MicLevel(
            peak, rms, "clipping",
            "WARNING: the microphone is clipping (too loud). Lower the input level in Windows Settings > "
            "System > Sound > Input > Volume (about 60-80%), then retry.",
        )
    return MicLevel(peak, rms, "ok", "Microphone level looks good.")


@dataclass(slots=True)
class InputDevice:
    index: int | None  # None == system default
    name: str
    config_value: int | str | None  # what goes into audio.input_device


def list_input_devices(sd_module: Any = None) -> list[InputDevice]:
    """System default first, then the input devices of the default host API (no duplicate MME/WASAPI rows)."""
    sd = sd_module
    if sd is None:
        import sounddevice as sd  # bundled already; imported lazily so tests can inject a fake
    try:
        devices = list(sd.query_devices())
        hostapis = list(sd.query_hostapis())
    except Exception:
        return []
    default_in = None
    try:
        default_in = int(sd.default.device[0])
    except Exception:
        default_in = None
    if default_in is None or not (0 <= default_in < len(devices)):
        default_in = next((i for i, d in enumerate(devices) if d.get("max_input_channels", 0) > 0), None)
    if default_in is None:
        return []
    default_api = devices[default_in].get("hostapi", 0)
    api_name = hostapis[default_api]["name"] if 0 <= default_api < len(hostapis) else ""
    out = [InputDevice(index=None, name=f"System default ({devices[default_in]['name']})", config_value=None)]
    seen: set[str] = set()
    for idx, dev in enumerate(devices):
        if dev.get("max_input_channels", 0) <= 0 or dev.get("hostapi", 0) != default_api:
            continue
        name = str(dev["name"]).strip()
        if not name or name.lower() in seen or "primary sound capture" in name.lower() or "sound mapper" in name.lower():
            continue
        seen.add(name.lower())
        label = f"{name}, {api_name}" if api_name else name
        value: int | str = label
        try:  # a name-based value survives reboots / USB re-plugs; fall back to the index if ambiguous
            if int(sd.query_devices(label, "input")["index"]) != idx:
                value = idx
        except Exception:
            value = idx
        out.append(InputDevice(index=idx, name=name, config_value=value))
    return out


def record_mic_test(device: int | str | None, seconds: float = MIC_TEST_SECONDS, sample_rate: int = MIC_SAMPLE_RATE) -> np.ndarray:
    """Record a short mono test clip (float32) from the given input device."""
    import sounddevice as sd

    frames = int(seconds * sample_rate)
    try:
        rec = sd.rec(frames, samplerate=sample_rate, channels=1, dtype="float32", device=device, blocking=True)
    except Exception:
        info = sd.query_devices(device, "input")
        rate = int(info.get("default_samplerate") or 44100)
        rec = sd.rec(int(seconds * rate), samplerate=rate, channels=1, dtype="float32", device=device, blocking=True)
    return np.asarray(rec, dtype=np.float32).reshape(-1)


# --------------------------------------------------------------------------- choices + saving


@dataclass(slots=True)
class SetupChoices:
    user_title: str = "boss"
    input_device: int | str | None = None
    input_device_label: str = "System default"
    wake_ack: str = "speech"
    spotify_client_id: str | None = None
    notes: list[str] = field(default_factory=list)

    def to_user_config(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            SETUP_FLAG_KEY: True,
            "assistant": {"user_title": self.user_title},
            "audio": {"input_device": self.input_device},
            "wake_word": {"wake_ack": self.wake_ack},
        }
        if self.spotify_client_id:
            data["music_spotify_client_id"] = self.spotify_client_id
            data["music_provider_order"] = list(SPOTIFY_ORDER_WITH_API)
        return data


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def save_user_setup(user_config_path: Path, choices: SetupChoices) -> dict[str, Any]:
    """Merge the chosen values into user_config.yaml (other existing keys are kept) and write it atomically."""
    existing = read_yaml_mapping(user_config_path, label="user config") if user_config_path.exists() else {}
    chosen = choices.to_user_config()
    merged = _merge(existing, chosen)
    # Keep setup_completed at the top for readability.
    ordered = {SETUP_FLAG_KEY: True, **{k: v for k, v in merged.items() if k != SETUP_FLAG_KEY}}
    text = USER_CONFIG_HEADER + yaml.safe_dump(ordered, sort_keys=False, allow_unicode=True)
    _atomic_write(user_config_path, text)
    return ordered


def clean_title(raw: str, default: str) -> str | None:
    """Return a usable title, the default for blank input, or None when invalid."""
    text = " ".join((raw or "").split())
    if not text:
        return default
    if len(text) > MAX_TITLE_LEN or any(ch in text for ch in "{}\\\"") or not any(ch.isalnum() for ch in text):
        return None
    return text


# --------------------------------------------------------------------------- wizard


SpeakFn = Callable[[str, bool], str]  # (text, force_offline) -> backend name
WakeStatusFn = Callable[[], tuple[bool, str]]


class SetupWizard:
    """Interactive console wizard. All I/O and hardware access is injectable for tests."""

    def __init__(
        self,
        cfg: JarviceConfig,
        paths: AppPaths,
        *,
        input_fn: Callable[[str], str] | None = None,
        print_fn: Callable[[str], None] = print,
        devices_fn: Callable[[], list[InputDevice]] | None = None,
        record_fn: Callable[[int | str | None, float, int], np.ndarray] | None = None,
        speak_fn: SpeakFn | None = None,
        wake_status_fn: WakeStatusFn | None = None,
        force_offline_tts: bool = False,
    ) -> None:
        self.cfg = cfg
        self.paths = paths
        self._input_fn = input_fn
        self.print = print_fn
        self.devices_fn = devices_fn or list_input_devices
        self.record_fn = record_fn or record_mic_test
        self.speak_fn = speak_fn
        self.wake_status_fn = wake_status_fn
        self.force_offline_tts = force_offline_tts
        self.choices = SetupChoices()

    # -- input helpers --------------------------------------------------------------------------
    def ask(self, prompt: str) -> str:
        try:
            answer = (self._input_fn or input)(prompt)
        except (EOFError, KeyboardInterrupt) as exc:
            raise SetupCancelled() from exc
        return (answer or "").strip()

    def _heading(self, step: int, title: str) -> None:
        self.print("")
        self.print(f"--- Step {step}/5: {title} ---")

    # -- steps ----------------------------------------------------------------------------------
    def step_title(self) -> None:
        self._heading(1, "What should Jarvice call you?")
        current = (self.cfg.assistant.user_title or "boss").strip() or "boss"
        for _ in range(3):
            raw = self.ask(f"Your title (for example boss, sir, or your name) [Enter = {current}]: ")
            title = clean_title(raw, current)
            if title is not None:
                self.choices.user_title = title
                self.print(f"OK, Jarvice will call you \"{title}\".")
                return
            self.print(f"Please use up to {MAX_TITLE_LEN} letters/numbers (no braces, quotes or backslashes).")
        self.choices.user_title = current
        self.print(f"Keeping \"{current}\".")

    def _current_device_index(self, devices: list[InputDevice]) -> int:
        current = self.cfg.audio.input_device
        for i, dev in enumerate(devices):
            if current is not None and (dev.config_value == current or dev.index == current or dev.name == current):
                return i
        return 0

    def step_microphone(self) -> None:
        self._heading(2, "Microphone check")
        devices = self.devices_fn()
        if not devices:
            self.print("No microphone was found. Plug one in later; Jarvice will use the Windows default input.")
            self.print("You can still use the Ctrl+Alt+J hotkey and re-run setup with: Jarvice.exe --setup")
            self.choices.input_device, self.choices.input_device_label = None, "System default"
            self.ask("Press Enter to continue: ")
            return
        self.print("Input devices:")
        for i, dev in enumerate(devices):
            self.print(f"  [{i}] {dev.name}")
        selected = self._current_device_index(devices)
        answer = self.ask(f"Pick a microphone number [Enter = {selected}]: ")
        selected = self._parse_device(answer, devices, selected)
        while True:
            dev = devices[selected]
            self.print(f"Testing \"{dev.name}\" for {MIC_TEST_SECONDS:.0f} seconds - say \"Hey Jarvis, what time is it?\" now...")
            samples: np.ndarray | None
            try:
                samples = self.record_fn(dev.config_value, MIC_TEST_SECONDS, MIC_SAMPLE_RATE)
            except KeyboardInterrupt as exc:
                raise SetupCancelled() from exc
            except Exception as exc:
                self.print(f"Could not record from this microphone ({type(exc).__name__}: {exc}).")
                samples = None
            level = analyze_mic_level(samples)
            self.print(f"Peak level: {level.peak:.3f}  (status: {level.status})")
            self.print(level.message)
            answer = self.ask("Enter = use this microphone, r = test again, or type another number: ")
            if not answer:
                break
            if answer.lower() in {"r", "retry"}:
                continue
            selected = self._parse_device(answer, devices, selected)
        self.choices.input_device = devices[selected].config_value
        self.choices.input_device_label = devices[selected].name
        if level.status != "ok":
            self.choices.notes.append(f"Microphone test status was '{level.status}'; re-run --setup after fixing it.")

    def _parse_device(self, answer: str, devices: list[InputDevice], fallback: int) -> int:
        if answer.isdigit() and 0 <= int(answer) < len(devices):
            return int(answer)
        if answer:
            self.print(f"\"{answer}\" is not in the list; keeping [{fallback}].")
        return fallback

    def _speak(self, text: str, force_offline: bool) -> None:
        if self.speak_fn is None:
            self.print("(no audio output available in this mode)")
            return
        try:
            backend = self.speak_fn(text, force_offline)
            self.print(f"(played with {backend})")
        except KeyboardInterrupt as exc:
            raise SetupCancelled() from exc
        except Exception as exc:
            self.print(f"Could not play audio ({type(exc).__name__}: {exc}).")

    def step_speakers(self) -> None:
        self._heading(3, "Speaker check")
        title = self.choices.user_title.rstrip("!.?, ") or "boss"
        greeting = f"Hello {title}. Jarvice is ready."
        self.print(f"Playing a test greeting: \"{greeting}\"")
        self._speak(greeting, self.force_offline_tts)
        for _ in range(3):
            answer = self.ask("Did you hear it? [Enter/y = yes, n = no, r = replay with the offline voice]: ").lower()
            if answer in {"", "y", "yes"}:
                return
            if answer in {"r", "replay"}:
                self._speak(greeting, True)
                continue
            if answer in {"n", "no"}:
                break
        self.print("Check that your speakers/headphones are on, not muted, and selected as the Windows default output")
        self.print("(Settings > System > Sound > Output). Jarvice uses the offline Windows voice automatically when offline.")
        self.choices.notes.append("Speaker test not confirmed.")

    def step_wake(self) -> None:
        self._heading(4, "Wake word and acknowledgement")
        ok, detail = (self.wake_status_fn() if self.wake_status_fn else (False, "wake model status unknown"))
        if ok:
            self.print(f"Wake word \"Hey Jarvis\": ready ({detail}).")
        else:
            self.print(f"Wake word \"Hey Jarvis\": not available yet ({detail}).")
        self.print(f"Hotkey {self.cfg.wake_word.hotkey.replace('+', ' + ').title()} always works as a backup.")
        self.print("When you wake Jarvice, it can answer with:")
        current = self.cfg.wake_word.wake_ack if self.cfg.wake_word.wake_ack in {c for c, _ in WAKE_ACK_CHOICES} else "speech"
        default_num = 1 + [c for c, _ in WAKE_ACK_CHOICES].index(current)
        for i, (name, desc) in enumerate(WAKE_ACK_CHOICES, start=1):
            self.print(f"  {i}) {name}: {desc}")
        for _ in range(3):
            answer = self.ask(f"Choose 1 or 2 [Enter = {default_num} {current}]: ").lower()
            if not answer:
                self.choices.wake_ack = current
                return
            names = [c for c, _ in WAKE_ACK_CHOICES]
            if answer.isdigit() and 1 <= int(answer) <= len(names):
                self.choices.wake_ack = names[int(answer) - 1]
                return
            if answer in names:
                self.choices.wake_ack = answer
                return
            self.print("Please type 1 or 2.")
        self.choices.wake_ack = current

    def step_music(self) -> None:
        self._heading(5, "Music (optional)")
        self.print("Music works out of the box: Jarvice opens songs in the Spotify app or on YouTube. No keys needed.")
        self.print("Optional: paste your own Spotify Client ID (developer.spotify.com > Dashboard > your app)")
        self.print("to let Jarvice pick exact tracks with the Spotify API. Press Enter to skip.")
        for _ in range(3):
            answer = self.ask("Spotify Client ID [Enter = skip]: ")
            if not answer:
                self.choices.spotify_client_id = None
                self.print("Skipped. Music will use the Spotify app and YouTube.")
                return
            if SPOTIFY_CLIENT_ID_RE.match(answer):
                self.choices.spotify_client_id = answer.lower()
                self.print("Saved. After setup, run  Jarvice.exe --spotify-login  once to connect your account.")
                return
            self.print("That doesn't look like a Client ID (32 letters/digits). Try again or press Enter to skip.")
        self.choices.spotify_client_id = None
        self.print("Skipped.")

    def summary_lines(self) -> list[str]:
        c = self.choices
        return [
            f"  title:        {c.user_title}",
            f"  microphone:   {c.input_device_label}",
            f"  wake ack:     {c.wake_ack}",
            f"  Spotify API:  {'client id saved' if c.spotify_client_id else 'not used (Spotify app + YouTube)'}",
        ]

    def run(self) -> SetupChoices:
        self.print("")
        self.print("=== Jarvice setup ===")
        self.print("A few quick questions. Press Ctrl+C at any time to quit without saving.")
        try:
            self.step_title()
            self.step_microphone()
            self.step_speakers()
            self.step_wake()
            self.step_music()
            self.print("")
            self.print("Summary:")
            for line in self.summary_lines():
                self.print(line)
            answer = self.ask("Press Enter to save, or type 'cancel' to quit without saving: ").lower()
            if answer in {"cancel", "c", "n", "no", "quit", "q"}:
                raise SetupCancelled()
        except KeyboardInterrupt as exc:
            raise SetupCancelled() from exc
        return self.choices


def default_wake_status(cfg: JarviceConfig, paths: AppPaths) -> WakeStatusFn:
    def _status() -> tuple[bool, str]:
        from jarvice.models import find_wake_model_files

        files = find_wake_model_files(cfg.wake_word.model, paths.model_search_dirs())
        if files is None:
            return False, "it downloads on the first online start; until then use the hotkey"
        return True, "bundled model" if files.source == "bundled" else f"{files.source} model"

    return _status


def run_setup_wizard(
    cfg: JarviceConfig,
    paths: AppPaths,
    *,
    speak_fn: SpeakFn | None = None,
    force_offline_tts: bool = False,
    print_fn: Callable[[str], None] = print,
    **wizard_kwargs: Any,
) -> int:
    """Run the wizard and save. Returns 0 when saved, 1 when cancelled or the file could not be written."""
    autostart_fn = wizard_kwargs.pop("autostart_fn", None)
    wizard = SetupWizard(
        cfg,
        paths,
        print_fn=print_fn,
        speak_fn=speak_fn,
        wake_status_fn=wizard_kwargs.pop("wake_status_fn", None) or default_wake_status(cfg, paths),
        force_offline_tts=force_offline_tts,
        **wizard_kwargs,
    )
    try:
        choices = wizard.run()
    except SetupCancelled:
        print_fn("")
        print_fn("Setup cancelled; nothing was saved. Run Jarvice again (or Jarvice.exe --setup) to finish it.")
        return 1
    try:
        save_user_setup(paths.user_config_path, choices)
    except OSError as exc:
        print_fn(f"Could not save settings to {paths.user_config_path} ({type(exc).__name__}: {exc}).")
        return 1
    print_fn("")
    print_fn(f"Settings saved to {paths.user_config_path}")
    for note in choices.notes:
        print_fn(f"Note: {note}")
    ask_autostart(wizard_kwargs.get("input_fn") or input, print_fn, autostart_fn)
    print_fn("Say \"Hey Jarvis\" or press Ctrl+Alt+J to talk. Re-run this setup any time with: Jarvice.exe --setup")
    return 0


def ask_autostart(
    input_fn: Callable[[str], str],
    print_fn: Callable[[str], None] = print,
    autostart_fn: Callable[[], object] | None = None,
) -> bool:
    """Optional last step (default No). Only an explicit "y"/"yes" writes the HKCU Run value; EOF/Ctrl+C = No."""
    try:
        answer = (input_fn("Start Jarvice automatically when you sign in? [y/N] ") or "").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    if answer not in {"y", "yes"}:
        return False
    try:
        if autostart_fn is not None:
            autostart_fn()
        else:
            from jarvice.system.autostart import Autostart  # noqa: PLC0415

            Autostart().enable()
    except OSError as exc:
        print_fn(f"Could not turn on Start with Windows ({type(exc).__name__}). Use the tray menu later.")
        return False
    print_fn("Start with Windows: on (turn it off any time from the tray menu).")
    return True
