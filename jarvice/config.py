"""Configuration loading and path management for Jarvice."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from jarvice.paths import SOURCE_ROOT, AppPaths, get_active_paths

# Backward-compatible alias for the source checkout root. Runtime code must use jarvice.paths
# (AppPaths: app_dir / data_dir / logs_dir / models_dir) instead of this constant.
PROJECT_ROOT = SOURCE_ROOT


@dataclass(slots=True)
class AssistantConfig:
    name: str = "Jarvice"
    user_title: str = "boss!"


@dataclass(slots=True)
class WakeWordConfig:
    model: str = "hey_jarvis"
    threshold: float = 0.15
    single_frame_threshold: float = 0.35
    consecutive_frames: int = 2
    frame_window: int = 3
    auto_gain: bool = True
    gain_mode: str = "peak"
    wake_target_peak: float = 0.45
    wake_peak_ceiling: float = 0.90
    wake_peak_window_frames: int = 10
    wake_min_gain: float = 1.0
    max_gain: float = 6.0
    target_rms: float = 0.08
    cooldown_s: float = 1.5
    hotkey: str = "ctrl+alt+j"
    wake_ack: str = "speech"  # "speech" | "chime" | "chime+speech" (alias "both") | "none"
    wake_ack_phrases: list[str] = field(
        default_factory=lambda: [
            "Uh-huh?",
            "Yeah?",
            "What's up?",
            "I'm here.",
            "Yes, {title}?",
            "Go ahead.",
        ]
    )
    wake_verify: bool = True
    wake_verify_bypass_threshold: float = 0.50
    wake_verify_window_s: float = 1.5
    custom_verifier_enabled: bool = False
    custom_verifier_path: str = "data/wake_verifier.pkl"
    custom_verifier_threshold: float = 0.10


@dataclass(slots=True)
class AudioConfig:
    sample_rate: int = 16000
    channels: int = 1
    input_device: int | str | None = None
    output_device: int | str | None = None
    vad_rms_threshold: float = 0.015
    vad_noise_multiplier: float = 2.5
    # 0.80s avoids cutting off mid-sentence pauses (+0.25s over 0.55s) for commands/window;
    # pending slot/confirmation answers stay snappy at 0.55s.
    silence_duration_s: float = 0.80
    followup_silence_duration_s: float = 0.55
    pre_roll_s: float = 0.25
    min_speech_s: float = 0.25
    max_record_s: float = 15.0
    first_command_timeout_s: float = 7.0
    followup_listen_timeout_s: float = 10.0
    post_tts_delay_s: float = 0.30
    conversation_window_enabled: bool = True
    conversation_max_turns: int = 10
    window_max_reasks: int = 2
    duck_music_while_listening: bool = True
    duck_music_level: float = 0.20
    idle_after_playback: bool = True  # end the follow-up window once a song actually starts playing


@dataclass(slots=True)
class STTConfig:
    model: str = "base.en"
    device: str = "cpu"
    compute_type: str = "int8"
    language: str | None = "en"
    beam_size: int = 1
    vad_filter: bool = True
    unload_when_idle_minutes: float = 0.0
    initial_prompt: str = (
        "Voice commands for Jarvice: open, close, web search, search the web, "
        "weather, battery, screenshot, shut down, restart, Spotify, WhatsApp, Jarvice."
    )
    hotwords: str = (
        "open, close, web search, search the web, weather, battery, "
        "screenshot, shut down, restart, Spotify, WhatsApp, Jarvice"
    )


@dataclass(slots=True)
class SongSTTConfig:
    enabled: bool = True
    model: str = "large-v3-turbo"
    device: str = "cuda"
    compute_type: str = "int8_float16"
    idle_unload_s: float = 600.0
    preload_at_startup: bool = True
    timeout_s: float = 3.0
    language: str = "en"
    beam_size: int = 1
    vad_filter: bool = True
    condition_on_previous_text: bool = False
    initial_prompt: str = ""
    hotwords: str = ""


DEFAULT_TTS_VOICE = "en-GB-SoniaNeural"  # edge-tts English (UK) female neural voice; offline fallback = Windows SAPI via pyttsx3


@dataclass(slots=True)
class TTSConfig:
    voice: str = DEFAULT_TTS_VOICE
    rate: str = "+5%"
    pitch: str = "+0Hz"
    volume: str = "+0%"
    metallic_reverb: bool = True
    reverb_mix: float = 0.22
    sample_rate: int = 24000
    offline_fallback: bool = True
    pyttsx3_rate: int = 185
    connect_timeout_s: float = 3.0
    retry_timeout_s: float = 3.5


DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"  # fast single round trip, verified live; gemini-2.5-flash(-lite) 404, gemini-3.8-flash timed out/503 (2026-11-28)


@dataclass(slots=True)
class LLMConfig:
    provider: str = "auto"
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:3b"
    gemini_model: str = DEFAULT_GEMINI_MODEL
    timeout_s: float = 6.0
    max_answer_chars: int = 300
    gemini_api_key: str = ""  # user_config.yaml only; never ship in config.yaml or test fixtures


@dataclass(slots=True)
class HibernateConfig:
    enabled: bool = True
    auto_fullscreen: bool = True
    hotkey_in_game: bool = True
    poll_interval_s: float = 2.0
    games: list[str] = field(default_factory=list)


@dataclass(slots=True)
class LearningConfig:
    enabled: bool = True
    facts: bool = True
    routines: bool = True
    corrections: bool = True
    habits: bool = True
    share_facts_with_llm: bool = False  # only with explicit opt-in: facts are added to the Gemini/Ollama prompt
    stt_hints: bool = False  # opt-in: corrected words are added to Whisper hotwords
    habit_min_days: int = 3
    shortcut_min_uses: int = 5


@dataclass(slots=True)
class TrayConfig:
    enabled: bool = True
    show_balloon_on_start: bool = False


@dataclass(slots=True)
class OverlayConfig:
    enabled: bool = True
    idle_visible: bool = True
    position: str = "top-center"
    opacity: float = 0.92
    fps: int = 60
    hide_in_fullscreen: bool = True
    show_text: bool = True
    refraction: bool = True
    idle_dot: bool = True
    idle_dot_breathe: bool = False


@dataclass(slots=True)
class PowerConfig:
    dry_run: bool = True
    confirm_timeout_s: float = 10.0


@dataclass(slots=True)
class AppsConfig:
    protected_processes: list[str] = field(
        default_factory=lambda: [
            "explorer.exe",
            "winlogon.exe",
            "csrss.exe",
            "lsass.exe",
            "services.exe",
            "smss.exe",
            "wininit.exe",
            "dwm.exe",
            "msmpeng.exe",
            "nissrv.exe",
            "securityhealthservice.exe",
            "python.exe",
            "pythonw.exe",
            "jarvice.exe",
            "jarvicetray.exe",
        ]
    )


@dataclass(slots=True)
class MusicConfig:
    provider_order: list[str] = field(default_factory=lambda: ["spotify_api", "spotify_uri", "youtube"])
    spotify_client_id: str = ""
    redirect_uri: str = "http://127.0.0.1:8888/callback"
    device_wait_s: float = 10.0
    min_title_score: float = 70.0
    artist_tie_threshold: float = 10.0
    play_before_speak: bool = True
    wait_ack: bool = True
    aliases: dict[str, str] = field(default_factory=dict)
    artist_aliases: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class JarviceConfig:
    project_root: Path = PROJECT_ROOT
    logs_dir: Path = PROJECT_ROOT / "logs"
    data_dir: Path = PROJECT_ROOT / "data"
    assets_dir: Path = PROJECT_ROOT / "assets"
    models_dir: Path = PROJECT_ROOT / "models"
    user_config_path: Path | None = None
    screenshot_dir: Path | None = None
    assistant: AssistantConfig = field(default_factory=AssistantConfig)
    wake_word: WakeWordConfig = field(default_factory=WakeWordConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    stt: STTConfig = field(default_factory=STTConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    overlay: OverlayConfig = field(default_factory=OverlayConfig)
    hibernate: HibernateConfig = field(default_factory=HibernateConfig)
    tray: TrayConfig = field(default_factory=TrayConfig)
    learning: LearningConfig = field(default_factory=LearningConfig)
    power: PowerConfig = field(default_factory=PowerConfig)
    apps: AppsConfig = field(default_factory=AppsConfig)
    music: MusicConfig = field(default_factory=MusicConfig)
    song_stt: SongSTTConfig = field(default_factory=SongSTTConfig)


def _merge_dataclass(instance: Any, overrides: dict[str, Any] | None) -> Any:
    """Update dataclass fields in place from a YAML dictionary if keys exist."""
    if not overrides:
        return instance
    for key, value in overrides.items():
        if hasattr(instance, key):
            setattr(instance, key, value)
    return instance


def enrich_stt_with_music_keywords(cfg: JarviceConfig) -> None:
    """Append music playback keywords and alias target titles into STT & song-STT prompt/hotwords."""
    extras: list[str] = ["play", "pause", "resume", "next song", "previous song"]
    for val in cfg.music.aliases.values():
        clean = val.strip()
        if clean:
            extras.append(clean)
    for val in cfg.music.artist_aliases.values():
        clean = val.strip()
        if clean:
            extras.append(clean)

    seen_lower: set[str] = set()
    unique_extras: list[str] = []
    for item in extras:
        low = item.lower()
        if low not in seen_lower:
            seen_lower.add(low)
            unique_extras.append(item)

    prompt_low = cfg.stt.initial_prompt.lower()
    missing_prompt = [x for x in unique_extras if x.lower() not in prompt_low]
    if missing_prompt:
        base = cfg.stt.initial_prompt.rstrip(" .")
        cfg.stt.initial_prompt = f"{base}, {', '.join(missing_prompt)}." if base else ", ".join(missing_prompt)

    hw_low = cfg.stt.hotwords.lower()
    missing_hw = [x for x in unique_extras if x.lower() not in hw_low]
    if missing_hw:
        base_hw = cfg.stt.hotwords.rstrip(" ,")
        cfg.stt.hotwords = f"{base_hw}, {', '.join(missing_hw)}" if base_hw else ", ".join(missing_hw)

    if not cfg.song_stt.initial_prompt:
        cfg.song_stt.initial_prompt = f"Songs and artists: {', '.join(unique_extras)}."
    if not cfg.song_stt.hotwords:
        cfg.song_stt.hotwords = ", ".join(unique_extras)


def deep_merge(base: dict[str, Any] | None, override: dict[str, Any] | None) -> dict[str, Any]:
    """Return base deep-merged with override (nested dicts merge; other values are replaced)."""
    merged: dict[str, Any] = dict(base or {})
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def read_yaml_mapping(path: Path, *, label: str = "config") -> dict[str, Any]:
    """Read a YAML mapping, returning {} when missing/empty/invalid (never raises on bad user files)."""
    try:
        if not path.exists():
            return {}
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        print(f"[config] Ignoring unreadable {label} {path}: {type(exc).__name__}: {exc}")
        return {}
    if not isinstance(raw, dict):
        print(f"[config] Ignoring {label} {path}: top level must be a mapping.")
        return {}
    return raw


def _apply_raw_config(cfg: JarviceConfig, raw: dict[str, Any]) -> None:
    """Apply a merged YAML mapping onto the dataclass config (same keys/semantics as before Phase 4.5)."""
    _merge_dataclass(cfg.assistant, raw.get("assistant"))
    _merge_dataclass(cfg.wake_word, raw.get("wake_word"))
    wake_section = raw.get("wake_word") if isinstance(raw.get("wake_word"), dict) else {}
    for mode_val in (wake_section.get("wake_ack_mode"), raw.get("wake_ack_mode")):
        if isinstance(mode_val, str) and mode_val.strip():
            cfg.wake_word.wake_ack = mode_val.strip()
    if "wake_ack_phrases" in raw:
        cfg.wake_word.wake_ack_phrases = raw["wake_ack_phrases"]
    phrases = cfg.wake_word.wake_ack_phrases
    if isinstance(phrases, str):
        phrases = [phrases]
    clean_phrases = [str(p).strip() for p in phrases or [] if isinstance(p, str) and str(p).strip()] if isinstance(phrases, list) else []
    cfg.wake_word.wake_ack_phrases = clean_phrases or list(WakeWordConfig().wake_ack_phrases)
    if isinstance(raw.get("wake_verify"), bool):
        cfg.wake_word.wake_verify = raw["wake_verify"]
    if isinstance(raw.get("wake_verify_bypass_threshold"), (int, float)):
        cfg.wake_word.wake_verify_bypass_threshold = float(raw["wake_verify_bypass_threshold"])
    if isinstance(raw.get("wake_min_gain"), (int, float)):
        cfg.wake_word.wake_min_gain = float(raw["wake_min_gain"])
    if isinstance(raw.get("custom_verifier_enabled"), bool):
        cfg.wake_word.custom_verifier_enabled = raw["custom_verifier_enabled"]
    if isinstance(raw.get("custom_verifier_path"), str):
        cfg.wake_word.custom_verifier_path = raw["custom_verifier_path"].strip()
    _merge_dataclass(cfg.audio, raw.get("audio"))
    if isinstance(raw.get("duck_music_while_listening"), bool):
        cfg.audio.duck_music_while_listening = raw["duck_music_while_listening"]
    _merge_dataclass(cfg.stt, raw.get("stt"))
    if isinstance(raw.get("stt_unload_when_idle_minutes"), (int, float)):
        cfg.stt.unload_when_idle_minutes = float(raw["stt_unload_when_idle_minutes"])
    _merge_dataclass(cfg.song_stt, raw.get("song_stt"))
    if isinstance(raw.get("song_stt_enabled"), bool):
        cfg.song_stt.enabled = raw["song_stt_enabled"]
    if isinstance(raw.get("song_stt_model"), str):
        cfg.song_stt.model = raw["song_stt_model"].strip()
    if isinstance(raw.get("song_stt_device"), str):
        cfg.song_stt.device = raw["song_stt_device"].strip()
    if isinstance(raw.get("song_stt_compute_type"), str):
        cfg.song_stt.compute_type = raw["song_stt_compute_type"].strip()
    if isinstance(raw.get("song_stt_idle_unload_s"), (int, float)):
        cfg.song_stt.idle_unload_s = float(raw["song_stt_idle_unload_s"])
    if isinstance(raw.get("song_stt_preload_at_startup"), bool):
        cfg.song_stt.preload_at_startup = raw["song_stt_preload_at_startup"]
    if isinstance(raw.get("song_stt_timeout_s"), (int, float)):
        cfg.song_stt.timeout_s = float(raw["song_stt_timeout_s"])
    _merge_dataclass(cfg.tts, raw.get("tts"))
    _merge_dataclass(cfg.llm, raw.get("llm"))
    if cfg.llm.gemini_api_key is None:
        cfg.llm.gemini_api_key = ""
    else:
        cfg.llm.gemini_api_key = str(cfg.llm.gemini_api_key).strip()
    cfg.llm.timeout_s = float(cfg.llm.timeout_s or 6.0)
    cfg.llm.max_answer_chars = int(cfg.llm.max_answer_chars or 300)
    _merge_dataclass(cfg.overlay, raw.get("overlay"))
    cfg.overlay.enabled = bool(cfg.overlay.enabled)
    cfg.overlay.idle_visible = bool(cfg.overlay.idle_visible)
    pos = str(cfg.overlay.position or "top-center").strip().lower()
    cfg.overlay.position = pos if pos in {"top-center"} else "top-center"
    cfg.overlay.opacity = max(0.05, min(1.0, float(cfg.overlay.opacity)))
    cfg.overlay.fps = max(1, min(120, int(cfg.overlay.fps or 60)))
    cfg.overlay.hide_in_fullscreen = bool(cfg.overlay.hide_in_fullscreen)
    cfg.overlay.show_text = bool(cfg.overlay.show_text)
    cfg.overlay.refraction = bool(cfg.overlay.refraction)
    cfg.overlay.idle_dot = bool(cfg.overlay.idle_dot)
    cfg.overlay.idle_dot_breathe = bool(cfg.overlay.idle_dot_breathe)
    _merge_dataclass(cfg.hibernate, raw.get("hibernate"))
    cfg.hibernate.enabled = bool(cfg.hibernate.enabled)
    cfg.hibernate.auto_fullscreen = bool(cfg.hibernate.auto_fullscreen)
    cfg.hibernate.hotkey_in_game = bool(cfg.hibernate.hotkey_in_game)
    cfg.hibernate.poll_interval_s = max(0.5, min(30.0, float(cfg.hibernate.poll_interval_s or 2.0)))
    cfg.hibernate.games = [str(g).strip().lower() for g in (cfg.hibernate.games or []) if str(g).strip()]
    _merge_dataclass(cfg.tray, raw.get("tray"))
    _merge_dataclass(cfg.learning, raw.get("learning"))
    for _k in ("enabled", "facts", "routines", "corrections", "habits", "share_facts_with_llm", "stt_hints"):
        setattr(cfg.learning, _k, bool(getattr(cfg.learning, _k)))
    cfg.learning.habit_min_days = max(2, int(cfg.learning.habit_min_days or 3))
    cfg.learning.shortcut_min_uses = max(3, int(cfg.learning.shortcut_min_uses or 5))
    cfg.tray.enabled = bool(cfg.tray.enabled)
    cfg.tray.show_balloon_on_start = bool(cfg.tray.show_balloon_on_start)
    _merge_dataclass(cfg.power, raw.get("power"))
    _merge_dataclass(cfg.apps, raw.get("apps"))
    _merge_dataclass(cfg.music, raw.get("music"))
    cfg.music.wait_ack = bool(cfg.music.wait_ack)
    if isinstance(raw.get("music_wait_ack"), bool):
        cfg.music.wait_ack = raw["music_wait_ack"]
    if isinstance(raw.get("music_provider_order"), list):
        cfg.music.provider_order = [str(p) for p in raw["music_provider_order"]]
    if isinstance(raw.get("music_spotify_client_id"), str):
        cfg.music.spotify_client_id = raw["music_spotify_client_id"].strip()
    if isinstance(raw.get("music_redirect_uri"), str):
        cfg.music.redirect_uri = raw["music_redirect_uri"]
    if isinstance(raw.get("music_device_wait_s"), (int, float)):
        cfg.music.device_wait_s = float(raw["music_device_wait_s"])
    if isinstance(raw.get("music_min_title_score"), (int, float)):
        cfg.music.min_title_score = float(raw["music_min_title_score"])
    if isinstance(raw.get("music_artist_tie_threshold"), (int, float)):
        cfg.music.artist_tie_threshold = float(raw["music_artist_tie_threshold"])
    if isinstance(raw.get("music_play_before_speak"), bool):
        cfg.music.play_before_speak = raw["music_play_before_speak"]
    if isinstance(raw.get("music_aliases"), dict):
        cfg.music.aliases = {str(k).lower(): str(v) for k, v in raw["music_aliases"].items()}
    if isinstance(raw.get("artist_aliases"), dict):
        cfg.music.artist_aliases = {
            str(k).strip().lower(): str(v).strip()
            for k, v in raw["artist_aliases"].items()
            if str(k).strip() and str(v).strip()
        }
    raw_ss_dir = raw.get("screenshot_dir")
    if isinstance(raw_ss_dir, str) and raw_ss_dir.strip():
        cfg.screenshot_dir = Path(raw_ss_dir.strip()).expanduser()


def resolve_custom_verifier_path(raw_path: str, data_dir: Path) -> str:
    """Make a relative custom_verifier_path absolute under data_dir ('data/x.pkl' -> <data_dir>/x.pkl)."""
    clean = (raw_path or "").strip()
    if not clean:
        return clean
    p = Path(clean).expanduser()
    if p.is_absolute():
        return str(p)
    parts = p.parts
    if parts and parts[0].lower() == "data":
        p = Path(*parts[1:]) if len(parts) > 1 else Path()
    return str(data_dir / p)


def load_config(
    config_path: Path | str | None = None,
    *,
    paths: AppPaths | None = None,
    use_user_config: bool = True,
) -> JarviceConfig:
    """Load shippable defaults (config.yaml) deep-merged with <data_dir>/user_config.yaml.

    Directory creation is best-effort: a read-only app folder never crashes startup.
    """
    p = paths or get_active_paths()
    cfg = JarviceConfig()
    cfg.project_root = p.app_dir
    cfg.data_dir = p.data_dir
    cfg.logs_dir = p.logs_dir
    cfg.models_dir = p.models_dir
    cfg.assets_dir = p.resource_dir / "assets"

    target = Path(config_path) if config_path is not None else p.default_config_path
    raw = read_yaml_mapping(target, label="config")
    if use_user_config:
        user_path = p.user_config_path
        user_raw = read_yaml_mapping(user_path, label="user config")
        if user_raw:
            raw = deep_merge(raw, user_raw)
            cfg.user_config_path = user_path
    if raw:
        _apply_raw_config(cfg, raw)

    cfg.wake_word.custom_verifier_path = resolve_custom_verifier_path(
        cfg.wake_word.custom_verifier_path, cfg.data_dir
    )
    enrich_stt_with_music_keywords(cfg)
    for d in (cfg.logs_dir, cfg.data_dir):
        try:
            d.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
    return cfg
