"""Entry point and Phase 2 wake-word / hotkey / spoken wake ack / conversation loop."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import sounddevice as sd

from jarvice import __version__

from jarvice.audio.capture import CaptureResult, MicRecorder
from jarvice.audio.ducking import MediaDucker
from jarvice.audio.stt import STTResult, SongSTT, WhisperSTT
from jarvice.audio.tts import TTSEngine, TTSResult
from jarvice.net import default_network
from jarvice.audio.wakeword import WakeListener, WakeWordDetector, play_wake_chime, run_wake_test_session
from jarvice.audio.chime import play_siri_chime
from jarvice.brain.context import (
    ConversationContext,
    WAKE_ACK_POOL,
    get_all_prewarm_phrases,
    get_level_prewarm_phrases,
    render_wake_ack_phrases,
    title_word,
)
from jarvice.brain.intents import IntentRouter
from jarvice.brain.llm import LLMBrain, format_llm_status, inspect_llm_status
from jarvice.brain.registry import ToolRegistry
from jarvice.brain.session import SessionOutcome, run_voice_session
from jarvice.config import JarviceConfig, load_config
from jarvice.config_migration import migrate_personal_config
from jarvice.logger import log_action, set_logs_dir, setup_logging
from jarvice.onboarding import needs_first_run_setup, run_setup_wizard, should_run_first_time_setup
from jarvice.models import (
    WhisperModelResolver,
    install_silero_vad_path,
    load_wake_detector,
    resolve_wake_model,
)
from jarvice.paths import (
    AppPaths,
    ensure_runtime_dirs,
    get_active_paths,
    is_frozen,
    resolve_paths,
    set_active_paths,
    writable_models_dir,
)
from jarvice.reset_data import run_reset_user_data
from jarvice.tools.apps import AppManager, register_app_tools
from jarvice.tools.basics import register_basic_tools
from jarvice.tools.installer import InstallerManager, register_installer_tools
from jarvice.tools.media import MediaManager, register_media_tools
from jarvice.tools.power import PowerManager, register_power_tools
from jarvice.tools.reminders import ReminderManager, register_reminder_tools
from jarvice.tools.settings import SettingsManager, register_settings_tools
from jarvice.ui.overlay import NullOverlay, OverlayController, OverlayProtocol
from jarvice.system.runtime import ListeningControl, hotkey_label, register_listening_tools


@dataclass(slots=True)
class VoiceLoopCallbacks:
    """Bound callbacks used by run_voice_session and exercised directly in tests."""

    listen: Callable[..., CaptureResult | None]
    transcribe: Callable[[CaptureResult], STTResult]
    speak: Callable[[str], TTSResult]
    on_turn: Callable[[str, str, CaptureResult, TTSResult, STTResult | str], None]


def get_build_stamp(
    project_root: Path,
    *,
    frozen: bool | None = None,
    executable: str | Path | None = None,
) -> str:
    """Return a startup build stamp.

    Source runs: latest .py mtime under jarvice/ plus optional git short hash.
    Frozen runs: version + the executable's mtime (no .py scanning, no git subprocess).
    """
    if is_frozen() if frozen is None else frozen:
        exe = Path(executable or sys.executable)
        try:
            exe_mtime = datetime.fromtimestamp(exe.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        except OSError:
            exe_mtime = "unknown"
        return f"v{__version__} | exe_mtime={exe_mtime}"

    src_dir = project_root / "jarvice"
    py_files = list(src_dir.rglob("*.py")) if src_dir.exists() else []
    latest_mtime = max((p.stat().st_mtime for p in py_files), default=time.time())
    mtime_str = datetime.fromtimestamp(latest_mtime).strftime("%Y-%m-%d %H:%M:%S")

    git_part = ""
    if (project_root / ".git").exists():
        try:
            res = subprocess.run(
                ["git", "-C", str(project_root), "rev-parse", "--short", "HEAD"],
                capture_output=True,
                text=True,
                timeout=2.0,
            )
            if res.returncode == 0 and res.stdout.strip():
                git_part = f" | git={res.stdout.strip()}"
        except Exception:
            pass

    return f"v{__version__} | src_mtime={mtime_str}{git_part}"


def build_router(
    cfg: JarviceConfig,
    app_manager: AppManager | None = None,
    power_manager: PowerManager | None = None,
    media_manager: MediaManager | None = None,
    settings_manager: SettingsManager | None = None,
    reminder_manager: ReminderManager | None = None,
    installer_manager: InstallerManager | None = None,
    llm_brain: LLMBrain | None = None,
) -> tuple[ToolRegistry, ConversationContext, IntentRouter]:
    """Assemble the whitelisted tool registry, conversation context, and intent router."""
    registry = ToolRegistry(logs_dir=cfg.logs_dir)
    register_basic_tools(registry, screenshots_dir=cfg.screenshot_dir)
    apps = app_manager or AppManager(data_dir=cfg.data_dir, logs_dir=cfg.logs_dir, apps_cfg=cfg.apps)
    power = power_manager or PowerManager(cfg=cfg.power)
    media = media_manager or MediaManager(data_dir=cfg.data_dir, app_manager=apps, music_cfg=cfg.music)
    settings = settings_manager or SettingsManager()
    reminders = reminder_manager or ReminderManager(
        data_dir=cfg.data_dir,
        output_device=cfg.audio.output_device,
    )
    installer = installer_manager or InstallerManager()
    register_app_tools(registry, apps)
    register_power_tools(registry, power)
    register_media_tools(registry, media)
    register_settings_tools(registry, settings)
    register_reminder_tools(registry, reminders)
    register_installer_tools(registry, installer)
    register_listening_tools(registry, ListeningControl(hotkey_label=hotkey_label(cfg.wake_word.hotkey)))
    context = ConversationContext()
    brain = llm_brain if llm_brain is not None else LLMBrain(cfg.llm, logs_dir=cfg.logs_dir)
    router = IntentRouter(
        registry=registry,
        context=context,
        user_title=cfg.assistant.user_title,
        llm_brain=brain,
    )
    try:
        from jarvice.brain.learning import build_learning_manager  # noqa: PLC0415

        router.learning = build_learning_manager(cfg, cfg.data_dir)
    except Exception as exc:  # learning must never stop Jarvice from starting
        print(f"[learning] disabled: {type(exc).__name__}: {exc}")
        router.learning = None
    if router.learning is not None and cfg.learning.share_facts_with_llm and brain is not None:
        brain.memory_context_fn = router.learning.facts_context
    return registry, context, router


def _bound_manager(router: IntentRouter, tool_name: str):
    spec = router.registry._tools.get(tool_name) if hasattr(router.registry, "_tools") else None
    return getattr(getattr(spec, "handler", None), "__self__", None)


def consume_turn_os_ms(router: IntentRouter) -> float:
    """OS/backend time of the settings call made during this turn (0.0 if none); resets it for the next turn."""
    settings_mgr = _bound_manager(router, "set_setting")
    if settings_mgr is None:
        return 0.0
    consume = getattr(settings_mgr, "consume_backend_ms", None)
    if callable(consume):
        return float(consume())
    timing = getattr(settings_mgr, "last_timing", {}) or {}
    try:
        settings_mgr.last_timing = {}
    except Exception:
        pass
    return float(timing.get("backend_s", 0.0) or 0.0) * 1000.0


def build_voice_callbacks(
    cfg: JarviceConfig,
    recorder: MicRecorder,
    stt: WhisperSTT,
    tts: TTSEngine,
    router: IntentRouter,
    force_offline: bool = False,
    no_wake: bool = False,
    ducker: MediaDucker | None = None,
    listening_event: threading.Event | None = None,
    overlay: OverlayProtocol | None = None,
) -> VoiceLoopCallbacks:
    """Create the live turn callbacks without mutating slotted CaptureResult instances."""
    active_overlay: OverlayProtocol = overlay if overlay is not None else NullOverlay()

    def _listen(timeout_s: float, silence_duration_s: float | None = None) -> CaptureResult | None:
        effective_timeout = None if (no_wake and not router.context.has_active_pending()) else timeout_s
        on_speech = ducker.duck if (ducker is not None and cfg.audio.duck_music_while_listening) else None
        if listening_event is not None:
            listening_event.set()
        active_overlay.set_state("listening")
        try:
            return recorder.record_utterance(
                timeout_s=effective_timeout,
                silence_duration_s=silence_duration_s,
                on_speech_start=on_speech,
                on_level=active_overlay.push_level,
            )
        finally:
            if listening_event is not None:
                listening_event.clear()

    def _transcribe(capture: CaptureResult) -> STTResult:
        active_overlay.set_state("thinking")
        consume_turn_os_ms(router)  # new turn: drop any OS timing left from an earlier settings call
        stt_res = stt.transcribe(capture.audio, capture.sample_rate)
        if stt_res.text:
            print(f"You> {stt_res.text}  [stt={stt_res.elapsed_s:.2f}s]")
        else:
            print("(No intelligible speech detected.)")
        return stt_res

    def _speak(reply: str) -> TTSResult:
        print(f"{cfg.assistant.name}> {reply}")
        active_overlay.show_reply(reply)
        active_overlay.set_state("speaking")
        return tts.speak(
            reply,
            force_offline=force_offline,
            on_amplitude=active_overlay.push_level,
        )

    def _on_turn(
        user_text: str,
        reply: str,
        capture: CaptureResult,
        tts_res: TTSResult,
        stt_res: STTResult | str,
    ) -> None:
        stt_elapsed = stt_res.elapsed_s if isinstance(stt_res, STTResult) else 0.0
        from_vad = tts_res.playback_started_at - capture.vad_stopped_at
        from_last_speech = tts_res.playback_started_at - capture.last_speech_at
        r_timing = getattr(router, "last_timing", {}) or {}
        router_ms = float(r_timing.get("match_s", 0.0)) * 1000.0
        tool_ms = float(r_timing.get("tool_s", 0.0)) * 1000.0
        backend_ms = consume_turn_os_ms(router)
        chain = getattr(router, "last_chain", None) or {}
        chain_str = (
            f" | chain={chain.get('steps')} steps ran={chain.get('executed')} {chain.get('status')} ms={chain.get('step_ms')}"
            if chain else ""
        )
        llm_info = getattr(router, "last_llm", None) or {}
        llm_str = (
            f" | llm={llm_info.get('provider')} {int(round(float(llm_info.get('ms', 0.0))))}ms {llm_info.get('type')}"
            if llm_info else ""
        )
        print(
            f"  [backend={tts_res.backend} | stt={stt_elapsed:.2f}s | router={router_ms:.1f}ms | "
            f"tool={tool_ms:.1f}ms(os={backend_ms:.1f}ms) | tts_synth={tts_res.synth_s:.2f}s | "
            f"tts={tts_res.total_s:.2f}s | vad_stop->reply={from_vad:.2f}s | speech_end->reply={from_last_speech:.2f}s{chain_str}{llm_str}]"
        )
        log_action(
            "voice_turn",
            f"text='{user_text}' reply='{reply}' stt={stt_elapsed:.2f}s tool_ms={tool_ms:.1f} tts_synth={tts_res.synth_s:.2f}s "
            f"vad_to_reply={from_vad:.2f}s{chain_str}{llm_str}",
            logs_dir=cfg.logs_dir,
        )

    return VoiceLoopCallbacks(
        listen=_listen,
        transcribe=_transcribe,
        speak=_speak,
        on_turn=_on_turn,
    )


def perform_wake_ack(
    cfg: JarviceConfig,
    wake_listener: WakeListener,
    tts: TTSEngine,
    router: IntentRouter,
    force_offline: bool = False,
    chime_fn: Callable[..., None] = play_siri_chime,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> str | None:
    """Play the configured wake ack ('speech', 'chime', 'chime+speech'/'both', or 'none') while wake is paused."""
    mode = normalize_wake_ack_mode(cfg.wake_word.wake_ack)

    wake_listener.pause()
    if mode == "none":
        return None

    if mode in {"chime", "both"}:
        chime_fn(output_device=cfg.audio.output_device)
        if mode == "chime":
            sleep_fn(0.12)
            return None
        sleep_fn(0.05)

    ack_phrase = router.context.picker.pick("wake_ack", wake_ack_phrases(cfg))
    # Option B: Ack phrases that use the title ("Yes, boss?") count as the single boss address;
    # other acks ("Yeah?", "Go ahead.", etc.) leave addressed_boss=False for the first answer.
    if re.search(rf"\b{re.escape(title_word(cfg.assistant.user_title).lower())}\b", ack_phrase.lower()):
        router.context.addressed_boss = True

    print(f"{cfg.assistant.name}> {ack_phrase}")
    tts.speak(ack_phrase, force_offline=force_offline)
    sleep_fn(cfg.audio.post_tts_delay_s)
    return ack_phrase


def normalize_wake_ack_mode(raw: str | None) -> str:
    """Map config values to 'speech' | 'chime' | 'both' | 'none' (unknown -> 'speech')."""
    mode = (raw or "speech").strip().lower().replace(" ", "")
    if mode in {"both", "chime+speech", "speech+chime", "chime_speech", "chime-and-speech"}:
        return "both"
    return mode if mode in {"speech", "chime", "none"} else "speech"


def wake_ack_phrases(cfg: JarviceConfig) -> list[str]:
    """Configured wake ack phrases with {title} filled in (defaults if the list is empty/invalid)."""
    return render_wake_ack_phrases(cfg.wake_word.wake_ack_phrases, cfg.assistant.user_title)


def prewarm_wake_acks(cfg: JarviceConfig, tts: TTSEngine, wait_timeout_s: float = 4.0) -> None:
    """Cache the configured (title-filled) wake acks in TTS; chime-only/none modes need no speech."""
    if normalize_wake_ack_mode(cfg.wake_word.wake_ack) in {"speech", "both"}:
        tts.prewarm_phrases(wake_ack_phrases(cfg), wait_timeout_s=wait_timeout_s)


def build_song_stt(
    cfg: JarviceConfig,
    router: IntentRouter,
    model_resolver: Callable[[str], tuple[str, dict]] | None = None,
) -> SongSTT:
    """Create the dedicated GPU second-pass SongSTT tied to MusicStore hints & guardrails."""
    play_spec = router.registry._tools.get("play_music") if hasattr(router.registry, "_tools") else None
    media_mgr = getattr(getattr(play_spec, "handler", None), "__self__", None)
    store = getattr(media_mgr, "store", None)

    def _prompt_provider() -> tuple[str, str]:
        words: list[str] = ["play", "pause", "resume", "next song"]
        seen: set[str] = {w.lower() for w in words}

        def _add(item: str) -> None:
            c = item.strip()
            if c and c.lower() not in seen:
                seen.add(c.lower())
                words.append(c)

        for v in cfg.music.aliases.values():
            _add(str(v))
        for v in cfg.music.artist_aliases.values():
            _add(str(v))
        if store is not None:
            try:
                with store._connect() as conn:
                    rows = conn.execute(
                        """
                        SELECT title, artist FROM library_tracks
                        ORDER BY
                            (INSTR(COALESCE(source_flags, ''), 'top') > 0) DESC,
                            (INSTR(COALESCE(source_flags, ''), 'recent') > 0) DESC,
                            (INSTR(COALESCE(source_flags, ''), 'liked') > 0) DESC,
                            popularity DESC
                        LIMIT 25
                        """
                    ).fetchall()
                for t, a in rows:
                    _add(str(t))
                    if a:
                        _add(str(a).split(",")[0])
            except Exception:
                pass
        hw = ", ".join(words[:30])
        return (f"Songs and artists: {hw}.", hw)

    known_artists_fn = store.get_known_artist_names if store is not None else None
    known_titles_fn = store.get_known_title_norms if store is not None else None
    return SongSTT(
        cfg.song_stt,
        prompt_provider=_prompt_provider,
        known_artists_provider=known_artists_fn,
        known_titles_provider=known_titles_fn,
        model_resolver=model_resolver,
    )


def prepare_wake_detector(
    cfg: JarviceConfig,
    detector: WakeWordDetector,
    paths: AppPaths,
    *,
    online_fn: Callable[[], bool],
    print_fn: Callable[[str], None] = print,
) -> tuple[bool, str]:
    """Resolve (bundled -> package -> download) and load the wake model. Returns (ok, spoken reason)."""
    resolution = resolve_wake_model(
        cfg.wake_word.model,
        paths.model_search_dirs(),
        lambda: writable_models_dir(paths),
        online_fn=online_fn,
        print_fn=print_fn,
    )
    if resolution.files is None:
        return False, resolution.message
    try:
        load_wake_detector(detector, resolution.files)
    except Exception as exc:
        log_action("wake_model_load", f"error={type(exc).__name__}: {exc}", success=False, logs_dir=cfg.logs_dir)
        return False, "The wake word model failed to load"
    if resolution.files.source != "package":
        print_fn(f"[wake] model: {resolution.files.model_path} ({resolution.files.source})")
    return True, ""


def _restore_ducked_music_before_reset(paths: AppPaths) -> None:
    """If a crashed session left Spotify ducked, restore its volume before ducking_state.json is deleted."""
    state = paths.data_dir / "ducking_state.json"
    if not state.exists():
        return
    try:
        if MediaDucker(enabled=True, state_path=state, register_atexit=False).recover_stale_state():
            print("Restored music volume left lowered by an interrupted session.")
    except Exception as exc:
        print(f"Could not restore ducked music volume ({type(exc).__name__}); raise Spotify's volume manually if needed.")


class _NetworkGuard:
    """Block and count outgoing socket connections (used by --check-models to prove offline loading)."""

    def __init__(self) -> None:
        self.attempts: list[str] = []
        self._saved: list[tuple[object, str, object]] = []

    def __enter__(self) -> "_NetworkGuard":
        import socket

        guard = self

        def _blocked(name: str):
            def _fn(*args, **_kwargs):
                guard.attempts.append(f"{name}{args[1:2] if name != 'create_connection' else args[:1]}")
                raise OSError("network blocked by --check-models")
            return _fn

        for owner, attr in ((socket.socket, "connect"), (socket.socket, "connect_ex"), (socket, "create_connection")):
            self._saved.append((owner, attr, getattr(owner, attr)))
            setattr(owner, attr, _blocked(attr))
        return self

    def __exit__(self, *_exc: object) -> None:
        for owner, attr, original in reversed(self._saved):
            setattr(owner, attr, original)


def run_model_check(
    cfg: JarviceConfig,
    paths: AppPaths,
    print_fn: Callable[[str], None] = print,
    *,
    speech_probe: bool = True,
) -> int:
    """Offline model self-test (network blocked): load base.en (local_files_only), Silero VAD and the
    3 wake ONNX files from the model folders, then run a real forward pass through each on synthetic
    16 kHz audio (openwakeword predict, Silero VAD, faster-whisper transcribe on CPU)."""
    import os as _os

    import numpy as np

    from jarvice import inference_check as ic
    from jarvice.models import find_wake_model_files

    _os.environ.setdefault("HF_HUB_OFFLINE", "1")
    search = paths.model_search_dirs()
    ok = True
    print_fn(f"[check] build: {get_build_stamp(paths.app_dir)}")
    print_fn(f"[check] model search dirs: {', '.join(str(d) for d in search)}")
    audio = ic.synthetic_speechlike_audio()
    print_fn(f"[check] synthetic audio: {audio.size} samples @16 kHz ({audio.size / 16000:.1f}s, peak {float(np.abs(audio).max()):.2f})")
    stt: WhisperSTT | None = None
    det: WakeWordDetector | None = None
    with _NetworkGuard() as guard, ic.OnnxSessionRecorder() as sessions, ic.SitePackagesDataAudit() as audit:
        vad_file = install_silero_vad_path(search, print_fn=print_fn)
        bundled_vad = vad_file is not None and any(d in vad_file.parents for d in search)
        print_fn(f"[check] silero_vad: {vad_file} ({'bundled' if bundled_vad else 'NOT bundled'})")
        ok &= bundled_vad

        resolver = WhisperModelResolver(search, print_fn=lambda _m: None)
        source, extra = resolver(cfg.stt.model)
        stt = WhisperSTT(cfg.stt, model_resolver=resolver)
        try:
            t0 = time.perf_counter()
            stt.load()
            text = stt.transcribe(np.zeros(16000, dtype=np.float32), 16000).text  # vad_filter -> loads Silero
            print_fn(
                f"[check] whisper {cfg.stt.model}: {source} local_files_only={bool(extra.get('local_files_only'))} "
                f"device={stt.active_device} fallback={stt.fallback_used} load+vad={time.perf_counter() - t0:.2f}s "
                f"silence_text={text!r}"
            )
            ok &= bool(extra.get("local_files_only")) and not stt.fallback_used and text == ""
        except Exception as exc:
            print_fn(f"[check] whisper FAILED: {type(exc).__name__}: {exc}")
            ok = False
            stt = None

        files = find_wake_model_files(cfg.wake_word.model, search, package_dir=None)
        if files is None:
            print_fn("[check] wake model: NOT FOUND in model search dirs")
            ok = False
        else:
            try:
                det = WakeWordDetector(cfg.wake_word)
                load_wake_detector(det, files)
                score = det.predict_frame(np.zeros(1280, dtype=np.int16))
                print_fn(f"[check] wake model: {files.model_path} ({files.source}) key={det._model_key} silence_score={score:.3f}")
                print_fn(f"[check] wake melspectrogram: {files.melspec_path}")
                print_fn(f"[check] wake embedding: {files.embedding_path}")
            except Exception as exc:
                print_fn(f"[check] wake model FAILED: {type(exc).__name__}: {exc}")
                ok = False
                det = None

        # --- real forward passes on synthetic audio --------------------------------------------
        verifier_mod = sys.modules.get("openwakeword.custom_verifier_model")
        shim = verifier_mod is not None and getattr(verifier_mod, "__file__", None) is None
        print_fn(f"[check] scikit-learn/scipy: {'absent -> Lite shim active' if shim else 'installed (shim not used)'}")
        for label, runner in (
            ("openwakeword predict", (lambda: ic.wake_forward_pass(det, audio)) if det is not None else None),
            ("silero_vad forward", lambda: ic.vad_forward_pass(audio)),
            (
                f"whisper transcribe ({stt.active_device if stt else '?'})",
                (lambda: ic.whisper_forward_pass(stt._model, audio, cfg.stt.language)) if stt is not None else None,
            ),
        ):
            if runner is None:
                print_fn(f"[check] infer {label}: SKIPPED (model not loaded) -> FAIL")
                ok = False
                continue
            try:
                res = runner()
                print_fn(f"[check] infer {label}: {'PASS' if res.ok else 'FAIL'} {res.detail}")
                ok &= res.ok
            except Exception as exc:
                print_fn(f"[check] infer {label}: FAIL {type(exc).__name__}: {exc}")
                ok = False
        print_fn(f"[check] cudnn64_9.dll next to ctranslate2: {ic.cudnn_next_to_ctranslate2()}")

        if speech_probe and det is not None and stt is not None:
            try:
                print_fn(f"[check] speech probe (offline Windows voice, informational): {ic.sapi_speech_probe(cfg.tts, det, stt._model)}")
            except Exception as exc:
                print_fn(f"[check] speech probe skipped: {type(exc).__name__}: {exc}")

    roots = [Path(d).resolve() for d in search]
    outside = [p for p in sessions.paths if not any(r in Path(p).resolve().parents for r in roots)]
    print_fn(f"[check] onnx sessions: {len(sessions.paths)} created, {len(sessions.paths) - len(outside)} from model dirs"
             + (f"; OUTSIDE: {outside}" if outside else ""))
    ok &= bool(sessions.paths) and not outside
    data_opens = audit.data_opens
    print_fn(f"[check] site-packages data reads: {len(data_opens)}" + (f" {data_opens[:3]}" if data_opens else ""))
    ok &= not data_opens
    print_fn(f"[check] network attempts: {len(guard.attempts)}" + (f" {guard.attempts[:3]}" if guard.attempts else ""))
    ok &= not guard.attempts
    print_fn(f"[check] RESULT: {'OK' if ok else 'FAILED'}")
    return 0 if ok else 1


def _wizard_speak_fn(tts: TTSEngine) -> Callable[[str, bool], str]:
    """Adapter so the setup wizard can play its test greeting (edge-tts, or pyttsx3 when offline)."""

    def _speak(text: str, force_offline: bool) -> str:
        return tts.speak(text, force_offline=force_offline).backend

    return _speak


def _online_now() -> bool:
    """Quick 2-host TCP probe used before attempting a model download."""
    try:
        return bool(default_network.probe_network_online())
    except Exception:
        return False


def run_wake_turn(
    cfg: JarviceConfig,
    wake_listener: WakeListener,
    tts: TTSEngine,
    router: IntentRouter,
    callbacks: VoiceLoopCallbacks,
    force_offline: bool = False,
    no_wake: bool = False,
    chime_fn: Callable[..., None] = play_siri_chime,
    sleep_fn: Callable[[float], None] = time.sleep,
    song_stt: SongSTT | None = None,
    ducker: MediaDucker | None = None,
    overlay: OverlayProtocol | None = None,
) -> SessionOutcome:
    """Execute wake ack (with wake detector paused) -> voice session -> 1.5s wake cooldown."""
    active_overlay: OverlayProtocol = overlay if overlay is not None else NullOverlay()
    if hasattr(tts, "set_turn_active"):
        tts.set_turn_active(True)
    router.context.reset_conversation()
    active_overlay.set_state("listening")
    try:
        if not no_wake:
            if ducker is not None and cfg.audio.duck_music_while_listening:
                ducker.duck()
            perform_wake_ack(
                cfg=cfg,
                wake_listener=wake_listener,
                tts=tts,
                router=router,
                force_offline=force_offline,
                chime_fn=chime_fn,
                sleep_fn=sleep_fn,
            )
            print(f"[Listening... {int(cfg.audio.first_command_timeout_s)}s]")

        on_turn_done = ducker.restore if (ducker is not None and cfg.audio.duck_music_while_listening) else None
        outcome = run_voice_session(
            router=router,
            listen_fn=callbacks.listen,
            transcribe_fn=callbacks.transcribe,
            speak_fn=callbacks.speak,
            sleep_fn=sleep_fn,
            first_command_timeout_s=cfg.audio.first_command_timeout_s,
            followup_timeout_s=cfg.audio.followup_listen_timeout_s,
            post_tts_delay_s=cfg.audio.post_tts_delay_s,
            command_silence_duration_s=cfg.audio.silence_duration_s,
            pending_silence_duration_s=cfg.audio.followup_silence_duration_s,
            conversation_window_enabled=cfg.audio.conversation_window_enabled,
            conversation_max_turns=cfg.audio.conversation_max_turns,
            window_max_reasks=cfg.audio.window_max_reasks,
            speak_on_first_timeout=not no_wake,
            status_fn=print,
            on_turn_fn=callbacks.on_turn,
            song_stt=song_stt,
            on_turn_end=on_turn_done,
            idle_after_playback=cfg.audio.idle_after_playback,
        )
        return outcome
    finally:
        active_overlay.set_state("idle")
        if hasattr(tts, "set_turn_active"):
            tts.set_turn_active(False)
        if ducker is not None:
            ducker.restore()
        router.context.reset_conversation()
        if not no_wake:
            sleep_fn(cfg.audio.post_tts_delay_s)
            wake_listener.resume(cooldown_s=cfg.wake_word.cooldown_s)


def _print_devices() -> None:
    """List input and output audio devices detected by sounddevice."""
    devices = sd.query_devices()
    print("Audio Devices:")
    for idx, dev in enumerate(devices):
        in_ch = dev["max_input_channels"]
        out_ch = dev["max_output_channels"]
        kind = []
        if in_ch > 0:
            kind.append(f"IN:{in_ch}")
        if out_ch > 0:
            kind.append(f"OUT:{out_ch}")
        print(f"  [{idx}] {dev['name']} ({', '.join(kind)})")


def run_text_loop(cfg: JarviceConfig, tts: TTSEngine, router: IntentRouter, force_offline: bool) -> int:
    """Run an interactive text-input loop through the full IntentRouter + TTS pipeline."""
    reminder_mgr = _bound_manager(router, "set_alarm")
    installer_mgr = _bound_manager(router, "install_app")
    settings_mgr = _bound_manager(router, "set_setting")
    if settings_mgr is not None and hasattr(settings_mgr, "prewarm_async"):
        settings_mgr.prewarm_async()
    tts_lock = threading.Lock()

    def _bg_say(msg: str) -> None:
        with tts_lock:
            print(f"{cfg.assistant.name}> {msg}")
            tts.speak(msg, force_offline=force_offline)

    if reminder_mgr is not None:
        reminder_mgr.set_speak_callback(_bg_say)
        reminder_mgr.start()
    if installer_mgr is not None:
        installer_mgr.set_complete_callback(_bg_say)

    print(f"{cfg.assistant.name} text mode ready [{get_build_stamp(cfg.project_root)}]. Type 'quit' to exit.")
    tts.speak(f"{cfg.assistant.name} text mode ready, {cfg.assistant.user_title}", force_offline=force_offline)
    if reminder_mgr is not None:
        missed = reminder_mgr.consume_missed_announcement()
        if missed:
            _bg_say(missed)

    try:
        while True:
            try:
                prompt = "Answer> " if router.context.has_active_pending() else "You> "
                text = input(prompt).strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not text:
                continue

            result = router.handle(text, allow_llm=True)
            with tts_lock:
                print(f"{cfg.assistant.name}> {result.reply}")
                res = tts.speak(result.reply, force_offline=force_offline)
            chain = getattr(router, "last_chain", None)
            chain_str = f" chain={chain.get('steps')} ran={chain.get('executed')} {chain.get('status')}" if chain else ""
            llm_info = getattr(router, "last_llm", None) or {}
            llm_str = (
                f" | llm={llm_info.get('provider')} {int(round(float(llm_info.get('ms', 0.0))))}ms {llm_info.get('type')}"
                if llm_info else ""
            )
            print(f"  [TTS={res.backend} synth={res.synth_s:.2f}s total={res.total_s:.2f}s{chain_str}{llm_str}]")
            if result.should_exit:
                break
            if result.end_conversation:
                router.context.reset_conversation()
                print("[Conversation ended; next input starts a fresh conversation.]")
    finally:
        if reminder_mgr is not None:
            reminder_mgr.stop()
    return 0


def run_voice_loop(
    cfg: JarviceConfig,
    tts: TTSEngine,
    router: IntentRouter,
    force_offline: bool,
    no_wake: bool = False,
    wake_debug: bool = False,
    no_overlay: bool = False,
    overlay_factory: Callable[..., OverlayProtocol] = OverlayController,
    *,
    tray_enabled: bool = False,
    game_mode: bool = False,
    instance_key: str = "",
    fatal_fn: Callable[[str], object] | None = None,
) -> int:
    """Run the Phase 2 wake-word + hotkey + spoken ack + Siri-style conversation loop.

    Phase 7: optional tray icon (``tray_enabled``) and game-mode poller (``game_mode``); both feed commands into a
    thread-safe queue that this loop applies between turns.
    """
    print(f"{cfg.assistant.name} starting [{get_build_stamp(cfg.project_root)}]")
    paths = get_active_paths()
    model_resolver = WhisperModelResolver(paths.model_search_dirs())
    print(f"Loading faster-whisper model ({cfg.stt.model}, {cfg.stt.compute_type}, {cfg.stt.device})...")
    t_load = time.perf_counter()
    stt = WhisperSTT(cfg.stt, model_resolver=model_resolver)
    stt.load()
    fb_note = f" [fallback: {stt.fallback_reason}]" if stt.fallback_used else ""
    print(
        f"Whisper ready in {time.perf_counter() - t_load:.2f}s "
        f"(model={stt.active_model}, device={stt.active_device}, compute_type={stt.active_compute_type}, "
        f"vad_filter={cfg.stt.vad_filter}){fb_note}."
    )

    song_stt = build_song_stt(cfg, router, model_resolver=model_resolver if cfg.song_stt.enabled else None)
    song_stt.preload_async(
        on_ready=lambda st: print(
            f"[song stt: {st} ({cfg.song_stt.model}, {cfg.song_stt.device}, {cfg.song_stt.compute_type})]"
        )
    )
    print(
        f"[song stt: {song_stt.state_label()} "
        f"({cfg.song_stt.model}, {cfg.song_stt.device}, {cfg.song_stt.compute_type}, "
        f"idle_unload={int(cfg.song_stt.idle_unload_s)}s)]"
    )

    recorder = MicRecorder(cfg.audio)
    if not recorder.list_input_devices():
        print("No microphone input device detected. Use --text to test without a mic.")
        if fatal_fn is not None:
            fatal_fn("No microphone found. Connect a microphone and start Jarvice again.")
        return 1

    wake_listener = WakeListener(
        cfg.wake_word,
        cfg.audio,
        stt=stt,
        song_stt=song_stt,
        logs_dir=cfg.logs_dir,
    )
    ducker = MediaDucker(
        enabled=cfg.audio.duck_music_while_listening,
        duck_level=cfg.audio.duck_music_level,
        state_path=cfg.data_dir / "ducking_state.json",
    )
    if ducker.recover_stale_state():
        print("[ducker: restored music volume from previous interrupted session]")
    ducker.install_signal_handlers()

    reminder_mgr = _bound_manager(router, "set_alarm")
    installer_mgr = _bound_manager(router, "install_app")
    settings_mgr = _bound_manager(router, "set_setting")
    if settings_mgr is not None and hasattr(settings_mgr, "prewarm_async"):
        settings_mgr.prewarm_async()
    tts_lock = threading.Lock()

    def _bg_announce(msg: str) -> None:
        with tts_lock:
            was_paused = wake_listener.is_paused
            if not was_paused:
                wake_listener.pause()
            try:
                print(f"{cfg.assistant.name}> {msg}")
                tts.speak(msg, force_offline=force_offline)
            finally:
                if not was_paused:
                    time.sleep(0.25)
                    wake_listener.resume(cooldown_s=0.6)

    if reminder_mgr is not None:
        reminder_mgr.set_speak_callback(_bg_announce)
        reminder_mgr.start()
    if installer_mgr is not None:
        installer_mgr.set_complete_callback(_bg_announce)
    wake_word_ok = True
    startup_notices: list[str] = []
    if not no_wake:
        print(f"Loading wake word '{cfg.wake_word.model}' ('Hey Jarvis') & hotkey '{cfg.wake_word.hotkey}'...")
        wake_word_ok, wake_reason = prepare_wake_detector(
            cfg,
            wake_listener.detector,
            paths,
            online_fn=(lambda: False) if force_offline else _online_now,
        )
        hk_ok = wake_listener.start_hotkey()
        print(
            f"Hotkey '{cfg.wake_word.hotkey}': "
            + ("active." if hk_ok else "unavailable (another app may have claimed it).")
        )
        if not wake_word_ok:
            print(f"[wake] {wake_reason}. Continuing with the hotkey only ({cfg.wake_word.hotkey}).")
            startup_notices.append(f"{wake_reason}. Press the hotkey to wake me.")
        if not hk_ok:
            print(
                f"[hotkey] RegisterHotKey failed for '{cfg.wake_word.hotkey}' (another app may own it); "
                + ("continuing with the wake word only." if wake_word_ok else "the wake word is unavailable too.")
            )
            startup_notices.append("The wake hotkey is taken by another app; say Hey Jarvis to wake me.")
        if not wake_word_ok and not hk_ok:
            print("[wake] Neither the wake word nor the hotkey is available; listening continuously (like --no-wake).")
            startup_notices = [f"{wake_reason}, and the hotkey is taken, so I'll listen continuously."]
            no_wake = True

    listening_event = threading.Event()
    if not force_offline:
        default_network.probe_startup()
    brain = getattr(router, "llm_brain", None)
    if brain is not None and hasattr(brain, "warmup_async"):
        brain.warmup_async()
    if not force_offline and not default_network.is_currently_offline():
        print("Prewarming wake acknowledgements and quick replies in TTS cache...")
        prewarm_wake_acks(cfg, tts)
        startup_phrases = list(dict.fromkeys([*get_all_prewarm_phrases(), "One moment."]))
        startup_prewarm = tts.prewarm_phrases(
            startup_phrases,
            is_busy_fn=lambda: listening_event.is_set() or tts.is_speaking() or tts.is_turn_active(),
        )
        tts.prewarm_level_replies_async(
            after_thread=startup_prewarm,
            is_busy_fn=lambda: listening_event.is_set() or tts.is_speaking() or tts.is_turn_active(),
        )

    media_mgr = _bound_manager(router, "play_music")
    if media_mgr is not None and hasattr(media_mgr, "set_wait_ack_fn"):
        def _async_wait_ack() -> None:
            if hasattr(tts, "speak_wait_ack"):
                threading.Thread(
                    target=tts.speak_wait_ack,
                    args=("One moment.",),
                    kwargs={"force_offline": force_offline},
                    name="JarviceWaitAck",
                    daemon=True,
                ).start()
        media_mgr.set_wait_ack_fn(_async_wait_ack)

    overlay = create_overlay(cfg, no_overlay=no_overlay, overlay_factory=overlay_factory)
    overlay.start()

    callbacks = build_voice_callbacks(
        cfg=cfg,
        recorder=recorder,
        stt=stt,
        tts=tts,
        router=router,
        force_offline=force_offline,
        no_wake=no_wake,
        ducker=ducker,
        listening_event=listening_event,
        overlay=overlay,
    )

    greeting = f"{cfg.assistant.name} online and ready, {cfg.assistant.user_title}"
    print(f"{cfg.assistant.name}> {greeting}")
    overlay.show_reply(greeting)
    overlay.set_state("speaking")
    tts.speak(greeting, force_offline=force_offline, on_amplitude=overlay.push_level)
    for notice in startup_notices:
        print(f"{cfg.assistant.name}> {notice}")
        overlay.show_reply(notice)
        overlay.set_state("speaking")
        tts.speak(notice, force_offline=force_offline, on_amplitude=overlay.push_level)
    overlay.set_state("idle")
    time.sleep(cfg.audio.post_tts_delay_s)

    if reminder_mgr is not None:
        missed = reminder_mgr.consume_missed_announcement()
        if missed:
            _bg_announce(missed)

    control: ListeningControl = _bound_manager(router, "pause_listening") or ListeningControl(
        hotkey_label=hotkey_label(cfg.wake_word.hotkey)
    )
    paused_reasons: set[str] = set()
    pause_state = {"applied": False, "game_exe": "", "overlay_on": True}
    tray = None
    monitor = None

    def _tray_state_name() -> str:
        if "game" in paused_reasons:
            return "game"
        if paused_reasons:
            return "paused"
        return "idle"

    def _autostart_flags() -> tuple[bool, bool]:
        try:
            from jarvice.system.autostart import Autostart  # noqa: PLC0415

            st = Autostart().status()
            return st.enabled, st.stale
        except Exception:
            return False, False

    def _refresh_tray(state: str | None = None) -> None:
        if tray is None:
            return
        tray.update(
            state=state or _tray_state_name(),
            game_exe=pause_state["game_exe"],
            game_auto=bool(cfg.hibernate.enabled),
            overlay_on=bool(pause_state["overlay_on"]),
            user_paused="user" in paused_reasons,
        )

    def _apply_pause(want: bool, *, force: bool = False) -> None:
        """Pause = wake word off (mic released: the wait runs hotkey-only), Whisper/song STT unloaded, overlay hidden."""
        if want and (force or not pause_state["applied"]):
            wake_listener.pause()
            stt.on_hibernate_change(True)
            song_stt.unload()
            overlay.set_suspended(True)
        elif not want and pause_state["applied"]:
            stt.on_hibernate_change(False)
            wake_listener.resume(cooldown_s=0.3)
            overlay.set_suspended(not pause_state["overlay_on"])
        pause_state["applied"] = want
        control.user_paused = "user" in paused_reasons
        control.game_active = "game" in paused_reasons

    def _handle_commands() -> bool:
        """Apply queued tray/game/voice commands. Returns True when a tray click asked to wake."""
        wake = False
        for cmd, payload in control.drain():
            if cmd == "quit":
                control.quit_requested.set()
            elif cmd == "pause":
                if "user" not in paused_reasons:
                    print("[listening] paused by user (hotkey still works)")
                    log_action("listening_pause", "source=user", logs_dir=cfg.logs_dir)
                paused_reasons.add("user")
            elif cmd == "resume":
                if "user" in paused_reasons:
                    print("[listening] resumed")
                    log_action("listening_resume", "source=user", logs_dir=cfg.logs_dir)
                paused_reasons.discard("user")
            elif cmd == "game_enter":
                if cfg.hibernate.enabled:
                    pause_state["game_exe"] = str(payload.get("exe", ""))
                    paused_reasons.add("game")
                    print(f"gamemode | enter exe={pause_state['game_exe']}")
                    log_action("gamemode_enter", f"exe={pause_state['game_exe']}", logs_dir=cfg.logs_dir)
            elif cmd == "game_exit":
                if "game" in paused_reasons:
                    print(f"gamemode | exit after {float(payload.get('duration_s', 0.0)):.0f}s")
                    log_action("gamemode_exit", f"after={float(payload.get('duration_s', 0.0)):.0f}s", logs_dir=cfg.logs_dir)
                paused_reasons.discard("game")
                pause_state["game_exe"] = ""
            elif cmd == "toggle_game_auto":
                cfg.hibernate.enabled = not cfg.hibernate.enabled
                print(f"[gamemode] auto {'on' if cfg.hibernate.enabled else 'off'}")
                if not cfg.hibernate.enabled:
                    paused_reasons.discard("game")
                    pause_state["game_exe"] = ""
            elif cmd == "toggle_overlay":
                pause_state["overlay_on"] = not pause_state["overlay_on"]
                if not pause_state["applied"]:
                    overlay.set_suspended(not pause_state["overlay_on"])
            elif cmd == "wake":
                wake = True
        _apply_pause(bool(paused_reasons))
        _refresh_tray()
        return wake

    def _on_tray_command(cmd: str) -> None:
        """Runs on the tray thread: file/registry/subprocess actions here, everything voice-related queued."""
        from jarvice.system import tray as tray_mod  # noqa: PLC0415

        if cmd == tray_mod.CMD_OPEN_SETTINGS:
            target = paths.user_config_path
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("# Jarvice personal settings (overrides config.yaml)\n", encoding="utf-8")
            subprocess.Popen(["notepad.exe", str(target)], shell=False)
        elif cmd == tray_mod.CMD_OPEN_LOGS:
            subprocess.Popen(["explorer.exe", str(cfg.logs_dir)], shell=False)
        elif cmd == tray_mod.CMD_RUN_SETUP:
            from jarvice.system.background import run_setup_in_new_console  # noqa: PLC0415

            run_setup_in_new_console(wait=False)
        elif cmd in (tray_mod.CMD_TOGGLE_AUTOSTART, tray_mod.CMD_FIX_AUTOSTART):
            from jarvice.system.autostart import Autostart  # noqa: PLC0415

            auto = Autostart()
            cur = auto.status()
            st = auto.disable() if (cmd == tray_mod.CMD_TOGGLE_AUTOSTART and cur.enabled and not cur.stale) else auto.enable()
            print(f"[autostart] {st.describe()}")
            if tray is not None:
                tray.update(autostart=st.enabled, autostart_stale=st.stale)
        elif cmd == tray_mod.CMD_QUIT:
            control.submit("quit")
            if control.turn_active:
                def _force_quit() -> None:
                    if control.loop_done.wait(10.0):
                        return
                    print("[quit] the current turn did not finish in 10s; exiting now.")
                    try:
                        ducker.restore()
                    except Exception:
                        pass
                    if tray is not None:
                        tray.stop(timeout_s=1.0)
                    import os  # noqa: PLC0415

                    os._exit(0)

                threading.Thread(target=_force_quit, name="jarvice-quit-watchdog", daemon=True).start()
        else:
            control.submit(cmd)

    if tray_enabled:
        from jarvice.system.single_instance import tray_window_title  # noqa: PLC0415
        from jarvice.system.tray import TrayIcon, TrayState  # noqa: PLC0415

        auto_on, auto_stale = _autostart_flags()
        tray = TrayIcon(
            _on_tray_command,
            window_title=tray_window_title(instance_key) if instance_key else "JarviceTray",
            initial=TrayState(
                state="idle",
                hotkey=control.hotkey_label,
                game_auto=bool(cfg.hibernate.enabled),
                autostart=auto_on,
                autostart_stale=auto_stale,
            ),
        )
        if tray.start():
            print("[tray] icon active (right-click for the menu)")
            if cfg.tray.show_balloon_on_start:
                tray.show_balloon("Jarvice", f'Jarvice is running. Say "Hey Jarvis" or press {control.hotkey_label}.')
        else:
            print(f"[tray] unavailable: {tray.start_error or 'unknown error'}")
            tray = None

    if game_mode and not no_wake:
        from jarvice.system.gamemode import GameModeDetector, GameModeMonitor  # noqa: PLC0415

        detector = GameModeDetector(
            cfg.hibernate.games,
            enabled_fn=lambda: bool(cfg.hibernate.enabled),
            auto_fullscreen=bool(cfg.hibernate.auto_fullscreen),
            turn_active_fn=lambda: control.turn_active,
        )
        monitor = GameModeMonitor(
            detector,
            lambda evt: control.submit(f"game_{evt.kind}", exe=evt.exe, duration_s=evt.duration_s),
            poll_interval_s=cfg.hibernate.poll_interval_s,
        )
        monitor.start()

    learning = getattr(router, "learning", None)
    if learning is not None:
        if cfg.learning.stt_hints:
            base_hotwords = cfg.stt.hotwords or ""

            def _apply_stt_hints(words: list[str]) -> None:
                extra = ", ".join(w for w in words if w.lower() not in base_hotwords.lower())
                cfg.stt.hotwords = f"{base_hotwords}, {extra}".strip(", ") if extra else base_hotwords

            learning.on_corrections_changed = _apply_stt_hints
            _apply_stt_hints(learning.hint_words())
        if tray is not None:
            learning.notify_fn = lambda text: tray.show_balloon("Jarvice suggestion", text)
        learning.start_nudges(
            _bg_announce,
            can_speak_fn=lambda: not pause_state["applied"] and not control.turn_active,
        )

    idle_line_shown = False
    try:
        while not control.quit_requested.is_set():
            tray_wake = _handle_commands()
            if control.quit_requested.is_set():
                break
            stt.maybe_unload_if_idle()
            if song_stt.maybe_unload_if_idle():
                print("[song stt: unloaded after idle timeout]")

            if no_wake and pause_state["applied"] and not tray_wake:
                control.new_wait_event().wait()
                continue

            if not no_wake and tray_wake:
                print("[Woken via tray]")
            elif not no_wake:
                if not idle_line_shown:
                    win_len = max(
                        int(cfg.wake_word.consecutive_frames),
                        int(getattr(cfg.wake_word, "frame_window", 3) or 3),
                    )
                    mode = f", paused: {', '.join(sorted(paused_reasons))}" if paused_reasons else ""
                    print(
                        f"[Idle] Say 'Hey Jarvis' or press {cfg.wake_word.hotkey} "
                        f"(ack={cfg.wake_word.wake_ack}, thresh={cfg.wake_word.threshold:.2f}/"
                        f"{cfg.wake_word.single_frame_threshold:.2f}, "
                        f"rule={cfg.wake_word.consecutive_frames}_of_{win_len}, "
                        f"gain={getattr(cfg.wake_word, 'gain_mode', 'peak')}@{getattr(cfg.wake_word, 'wake_target_peak', 0.45):.2f}, "
                        f"verify={'on' if cfg.wake_word.wake_verify else 'off'}, "
                        f"duck={'on' if cfg.audio.duck_music_while_listening else 'off'}, "
                        f"song_stt={song_stt.state_label()}{mode})..."
                    )
                    idle_line_shown = True
                stop_ev = control.new_wait_event()
                wake_event = wake_listener.wait_for_wake(
                    stop_event=stop_ev,
                    debug=wake_debug,
                    enable_mic=wake_word_ok and not pause_state["applied"],
                )
                if wake_event is None:
                    if control.quit_requested.is_set():
                        break
                    if not stop_ev.is_set():
                        break  # listener ended on its own (legacy behaviour)
                    idle_line_shown = False
                    continue
                idle_line_shown = False
                if wake_event.source == "hotkey" and reminder_mgr is not None and reminder_mgr.is_ringing():
                    stop_res = reminder_mgr.stop_ringing()
                    _bg_announce(stop_res.reply)
                    continue
                if "game" in paused_reasons and not cfg.hibernate.hotkey_in_game:
                    print("[gamemode] hotkey ignored (hibernate.hotkey_in_game: false)")
                    continue
                print(f"[Woken via {wake_event.source}]")
            idle_line_shown = False

            if song_stt.maybe_unload_if_idle():
                print("[song stt: unloaded after idle timeout]")

            was_paused = pause_state["applied"]
            if was_paused:
                overlay.set_suspended(not pause_state["overlay_on"])
            control.turn_active = True
            _refresh_tray("listening")
            try:
                outcome = run_wake_turn(
                    cfg=cfg,
                    wake_listener=wake_listener,
                    tts=tts,
                    router=router,
                    callbacks=callbacks,
                    force_offline=force_offline,
                    no_wake=no_wake,
                    song_stt=song_stt,
                    ducker=ducker,
                    overlay=overlay,
                )
            finally:
                control.turn_active = False
            if was_paused:
                # run_wake_turn resumed the wake listener; return to the paused/game state (models unload again).
                _apply_pause(True, force=True)
            _refresh_tray()
            if outcome.should_exit:
                break
    except KeyboardInterrupt:
        print("\nStopped by keyboard interrupt.")
    finally:
        if monitor is not None:
            monitor.stop()
        overlay.stop(timeout_s=1.0)
        ducker.restore()
        if reminder_mgr is not None:
            reminder_mgr.stop()
        wake_listener.stop()
        song_stt.unload()
        if learning is not None:
            learning.stop()
        if tray is not None:
            tray.stop()
        control.loop_done.set()

    return 0


def create_overlay(
    cfg: JarviceConfig,
    *,
    no_overlay: bool = False,
    overlay_factory: Callable[..., OverlayProtocol] = OverlayController,
) -> OverlayProtocol:
    """Create the floating overlay controller for voice mode, or NullOverlay when disabled."""
    if no_overlay or not cfg.overlay.enabled:
        return NullOverlay()
    try:
        return overlay_factory(cfg.overlay)
    except Exception as exc:
        print(f"[overlay] disabled: {type(exc).__name__}: {exc}")
        return NullOverlay()


def run_overlay_demo(
    cfg: JarviceConfig,
    seconds: float = 8.0,
    *,
    overlay_factory: Callable[..., OverlayProtocol] = OverlayController,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> int:
    """Preview the floating overlay states (idle -> listening -> thinking -> speaking -> idle) and exit."""
    import math
    from dataclasses import replace

    total_s = max(0.5, float(seconds))
    demo_cfg = replace(cfg.overlay, enabled=True, idle_visible=True)
    try:
        overlay = overlay_factory(demo_cfg)
    except Exception as exc:
        print(f"[overlay] disabled: {type(exc).__name__}: {exc}")
        return 0

    overlay.start()
    print(f"[overlay] demo running for {total_s:.1f}s (idle -> listening -> thinking -> speaking -> idle)...")
    try:
        idle_start_s = max(0.15, total_s * 0.12)
        listen_s = max(0.35, total_s * 0.32)
        think_s = max(0.25, total_s * 0.22)
        speak_s = max(0.45, total_s * 0.26)
        idle_end_s = max(0.10, total_s - (idle_start_s + listen_s + think_s + speak_s))

        overlay.set_state("idle")
        sleep_fn(idle_start_s)

        overlay.set_state("listening")
        import numpy as np

        rng = np.random.default_rng(1)
        step_s = 0.03
        steps = max(1, int(listen_s / step_s))
        t_blk = np.arange(steps, dtype=np.float64) * step_s
        env = np.clip(np.sin(t_blk * 2.0 * math.pi * 3.2), 0.0, None) ** 0.6
        raw = np.clip(env * (0.55 + 0.45 * rng.random(steps)) + 0.03 * rng.random(steps), 0.0, 1.0)
        for level in raw:
            overlay.push_level(float(level))
            sleep_fn(listen_s / steps)

        overlay.push_level(0.0)
        overlay.set_state("thinking")
        sleep_fn(think_s)

        overlay.show_reply("All systems online and running smoothly.")
        overlay.set_state("speaking")
        speak_steps = max(1, int(speak_s / step_s))
        for i in range(speak_steps):
            amp = 0.22 + 0.65 * abs(math.sin(i * 0.45))
            overlay.push_level(amp)
            sleep_fn(speak_s / speak_steps)

        overlay.push_level(0.0)
        overlay.set_state("idle")
        sleep_fn(idle_end_s)
    finally:
        overlay.stop(timeout_s=1.0)
    print("[overlay] demo finished.")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Jarvice."""
    parser = argparse.ArgumentParser(description="Jarvice Voice Assistant (Phase 2)")
    parser.add_argument("--config", type=Path, default=None, help="Path to config.yaml")
    parser.add_argument("--list-devices", action="store_true", help="List audio devices and exit")
    parser.add_argument("--tts-test", type=str, default=None, help="Speak a single phrase and exit")
    parser.add_argument("--text", action="store_true", help="Run text-input loop through IntentRouter + TTS")
    parser.add_argument(
        "--no-wake",
        action="store_true",
        help="Skip wake-word wait and listen continuously via VAD",
    )
    parser.add_argument(
        "--wake-debug",
        action="store_true",
        help="Print live wake-word scores and mic RMS every 0.5 seconds while idle",
    )
    parser.add_argument(
        "--wake-test",
        action="store_true",
        help="Run 10-attempt wake diagnostic + 60s background false-trigger test",
    )
    parser.add_argument(
        "--offline-tts",
        action="store_true",
        help="Force offline pyttsx3 fallback instead of edge-tts",
    )
    parser.add_argument(
        "--spotify-login",
        action="store_true",
        help="Authenticate with Spotify via PKCE OAuth (no client secret) and cache token",
    )
    parser.add_argument(
        "--spotify-status",
        action="store_true",
        help="Check SPOTIFY_CLIENT_ID, token validity, account plan, and Spotify devices",
    )
    parser.add_argument(
        "--spotify-test",
        type=str,
        default=None,
        metavar="SONG",
        help="Search Spotify with user token, print top 3 matches, and play #1 on desktop device",
    )
    parser.add_argument(
        "--spotify-debug",
        type=str,
        default=None,
        metavar="PHRASE",
        help="Print candidate scores, boosts, penalties, library hits, and pick without playing",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Folder for personal data (tokens, databases, user_config.yaml, samples, logs)",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="Folder holding bundled models (default <app folder>\\models)",
    )
    parser.add_argument(
        "--check-models",
        action="store_true",
        help="Load the bundled Whisper, Silero VAD and wake models offline (network blocked) and report their paths",
    )
    parser.add_argument(
        "--llm-status",
        action="store_true",
        help="Print resolved LLM provider, Gemini key state (masked), Ollama reachability, and online state",
    )
    parser.add_argument(
        "--show-data-dir",
        action="store_true",
        help="Print the resolved app/data/logs/models folders and exit",
    )
    parser.add_argument(
        "--reset-user-data",
        action="store_true",
        help="Delete personal data under the data folder after typing YES (keeps models and config.yaml)",
    )
    parser.add_argument(
        "--migrate-config",
        action="store_true",
        help="Move personal values from config.yaml into <data folder>\\user_config.yaml (idempotent)",
    )
    parser.add_argument(
        "--setup",
        action="store_true",
        help="Run the setup wizard (title, microphone, speakers, wake ack, optional Spotify) and exit",
    )
    parser.add_argument(
        "--no-setup",
        action="store_true",
        help="Never open the first-run setup wizard automatically for this start",
    )
    parser.add_argument(
        "--no-overlay",
        action="store_true",
        help="Disable the floating desktop overlay for this run",
    )
    parser.add_argument(
        "--overlay-demo",
        nargs="?",
        const=8.0,
        type=float,
        default=None,
        metavar="SECONDS",
        help="Preview the floating overlay state sequence for SECONDS (default 8) and exit",
    )
    parser.add_argument(
        "--background",
        action="store_true",
        help="Run without a console: output goes to <logs>\\console.log (JarviceTray.exe always uses this)",
    )
    parser.add_argument("--no-tray", action="store_true", help="Do not show the system tray icon for this run")
    parser.add_argument(
        "--tray-demo",
        nargs="?",
        const=3.0,
        type=float,
        default=None,
        metavar="SECONDS",
        help="Show the tray icon, cycle its state colours for SECONDS (default 3) and exit (no mic, no network)",
    )
    parser.add_argument(
        "--autostart",
        choices=["on", "off", "status"],
        default=None,
        help="Start with Windows: turn on/off (per-user HKCU Run value) or show the status, then exit",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    import os  # noqa: PLC0415

    # A windowed exe (JarviceTray.exe) has sys.stdout/sys.stderr = None: never let an early print/log crash.
    if sys.stdout is None or sys.stderr is None:
        null = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
        sys.stdout = sys.stdout or null
        sys.stderr = sys.stderr or null
    args = parse_args(argv)
    paths = resolve_paths(args.data_dir, args.models_dir)
    set_active_paths(paths)

    if args.autostart is not None:
        from jarvice.system.autostart import run_autostart_cli  # noqa: PLC0415

        return run_autostart_cli(args.autostart)

    if args.show_data_dir:
        print(paths.describe())
        print(f"build:       {get_build_stamp(paths.app_dir)}")
        return 0

    if args.reset_user_data:
        from jarvice.system.single_instance import instance_key, is_instance_running  # noqa: PLC0415

        if is_instance_running(instance_key(paths.data_dir)):
            print("Jarvice is running. Close Jarvice first (tray icon > Quit Jarvice), then run --reset-user-data again.")
            return 1
        # Runs before any log FileHandler or SQLite connection is opened (avoids WinError 32).
        return run_reset_user_data(paths, before_delete=_restore_ducked_music_before_reset)

    if args.migrate_config:
        if paths.frozen:
            print("--migrate-config only applies to a source checkout; frozen builds ship neutral defaults.")
            return 1
        try:
            ensure_runtime_dirs(paths)
            result = migrate_personal_config(args.config or paths.default_config_path, paths.user_config_path)
        except Exception as exc:
            print(f"Config migration failed without changes to config.yaml: {type(exc).__name__}: {exc}")
            return 1
        print(result.message)
        return 0

    paths, file_logging_ok, dirs_msg = ensure_runtime_dirs(paths)
    set_active_paths(paths)
    if dirs_msg:
        print(dirs_msg)
    set_logs_dir(paths.logs_dir, file_logging=file_logging_ok)
    notifier = None
    if args.background:
        from jarvice.system.background import FatalNotifier, console_window_handle, install_background_stdio  # noqa: PLC0415

        install_background_stdio(paths.logs_dir)
        notifier = FatalNotifier()
        print(f"[background] pid={os.getpid()} console_window={console_window_handle()} started={datetime.now():%Y-%m-%d %H:%M:%S}")
    cfg = load_config(args.config, paths=paths)
    setup_logging(cfg.logs_dir, file_logging=file_logging_ok)
    print(f"[data] data_dir={paths.data_dir} ({paths.data_dir_source})")
    if cfg.user_config_path is not None:
        print(f"[data] user settings: {cfg.user_config_path}")
    install_silero_vad_path(paths.model_search_dirs())

    if args.setup:
        setup_tts = TTSEngine(cfg.tts, output_device=cfg.audio.output_device)
        return run_setup_wizard(cfg, paths, speak_fn=_wizard_speak_fn(setup_tts), force_offline_tts=args.offline_tts)

    if args.list_devices:
        _print_devices()
        return 0

    if args.spotify_login:
        app_manager = AppManager(data_dir=cfg.data_dir, logs_dir=cfg.logs_dir, apps_cfg=cfg.apps)
        media_manager = MediaManager(data_dir=cfg.data_dir, app_manager=app_manager, music_cfg=cfg.music)
        ok, message = media_manager.spotify_login()
        print(message)
        return 0 if ok else 1

    if args.spotify_status:
        app_manager = AppManager(data_dir=cfg.data_dir, logs_dir=cfg.logs_dir, apps_cfg=cfg.apps)
        media_manager = MediaManager(data_dir=cfg.data_dir, app_manager=app_manager, music_cfg=cfg.music)
        ok, message = media_manager.spotify_status()
        print(message)
        return 0 if ok else 1

    if args.spotify_test is not None:
        app_manager = AppManager(data_dir=cfg.data_dir, logs_dir=cfg.logs_dir, apps_cfg=cfg.apps)
        media_manager = MediaManager(data_dir=cfg.data_dir, app_manager=app_manager, music_cfg=cfg.music)
        ok, message = media_manager.spotify_test(args.spotify_test)
        print(message)
        return 0 if ok else 1

    if args.spotify_debug is not None:
        app_manager = AppManager(data_dir=cfg.data_dir, logs_dir=cfg.logs_dir, apps_cfg=cfg.apps)
        media_manager = MediaManager(data_dir=cfg.data_dir, app_manager=app_manager, music_cfg=cfg.music)
        ok, message = media_manager.spotify_debug(args.spotify_debug)
        print(message)
        return 0 if ok else 1

    if args.check_models:
        return run_model_check(cfg, paths)

    if args.llm_status:
        print(format_llm_status(inspect_llm_status(cfg.llm)))
        return 0

    if args.wake_test:
        print(f"{cfg.assistant.name} wake test [{get_build_stamp(cfg.project_root)}]")
        detector = WakeWordDetector(cfg.wake_word)
        ok, reason = prepare_wake_detector(cfg, detector, paths, online_fn=_online_now)
        if not ok:
            print(f"[wake] {reason}; the wake test needs the wake word model.")
            return 1
        run_wake_test_session(
            wake_cfg=cfg.wake_word,
            audio_cfg=cfg.audio,
            samples_dir=cfg.data_dir / "wake_samples",
            logs_dir=cfg.logs_dir,
            detector=detector,
        )
        return 0

    if args.overlay_demo is not None:
        return run_overlay_demo(cfg, seconds=args.overlay_demo)

    if args.tray_demo is not None:
        from jarvice.system.single_instance import instance_key, tray_window_title  # noqa: PLC0415
        from jarvice.system.tray import run_tray_demo  # noqa: PLC0415

        res = run_tray_demo(args.tray_demo, tray_window_title(instance_key(paths.data_dir)))
        print(f"[tray-demo] started={res.started} states={','.join(res.states)} error={res.error or '-'}")
        return 0 if res.started else 1

    tts = TTSEngine(cfg.tts, output_device=cfg.audio.output_device)

    if args.tts_test:
        res = tts.speak(args.tts_test, force_offline=args.offline_tts)
        print(f"Spoke via {res.backend} (synth={res.synth_s:.2f}s, total={res.total_s:.2f}s)")
        return 0

    if args.text:
        return _run_app(args, paths, cfg, tts, notifier, instance=None)

    from jarvice.system.single_instance import SingleInstance, instance_key, signal_running_instance  # noqa: PLC0415

    key = instance_key(paths.data_dir)
    instance = SingleInstance(key)
    if not instance.acquire():
        signal_running_instance(key)
        print("Jarvice is already running (see the tray icon). Exiting.")
        return 0
    try:
        return _run_app(args, paths, cfg, tts, notifier, instance=key)
    except Exception as exc:
        if notifier is None:
            raise
        import traceback  # noqa: PLC0415

        traceback.print_exc()
        notifier(f"Jarvice stopped because of an error: {type(exc).__name__}: {exc}\n\nDetails: {paths.logs_dir}\\console.log")
        return 1
    finally:
        instance.release()


def _run_app(args: argparse.Namespace, paths, cfg: JarviceConfig, tts: TTSEngine, notifier, instance: str | None) -> int:
    """First-run setup + router + text or voice loop (the voice loop runs under the single-instance mutex)."""
    if args.background and not args.text and not args.no_setup and needs_first_run_setup(paths):
        # No console to type into: open the wizard in its own console window and wait (never block invisibly).
        from jarvice.system.background import run_setup_in_new_console  # noqa: PLC0415

        extra = ["--data-dir", str(paths.data_dir)] if args.data_dir is not None else []
        print("[setup] first run in background mode: opening the setup wizard in a console window...")
        run_setup_in_new_console(extra, wait=True)
        cfg = load_config(args.config, paths=paths)

    if should_run_first_time_setup(args, paths):
        rc = run_setup_wizard(cfg, paths, speak_fn=_wizard_speak_fn(tts), force_offline_tts=args.offline_tts)
        if rc != 0:
            return rc
        cfg = load_config(args.config, paths=paths)  # pick up the saved title / mic / wake ack
        print(f"[data] user settings: {cfg.user_config_path}")
    elif not args.text and not args.no_setup and needs_first_run_setup(paths):
        print("[setup] No user settings yet; using defaults. Run with --setup in a console to personalise Jarvice.")

    app_manager = AppManager(data_dir=cfg.data_dir, logs_dir=cfg.logs_dir, apps_cfg=cfg.apps)
    app_manager.refresh_index_async()
    power_manager = PowerManager(cfg=cfg.power)
    media_manager = MediaManager(data_dir=cfg.data_dir, app_manager=app_manager, music_cfg=cfg.music)
    _, _, router = build_router(
        cfg,
        app_manager=app_manager,
        power_manager=power_manager,
        media_manager=media_manager,
    )

    if args.text:
        return run_text_loop(cfg, tts, router, force_offline=args.offline_tts)

    return run_voice_loop(
        cfg,
        tts,
        router,
        force_offline=args.offline_tts,
        no_wake=args.no_wake,
        wake_debug=args.wake_debug,
        no_overlay=args.no_overlay,
        tray_enabled=bool(cfg.tray.enabled) and not args.no_tray and sys.platform == "win32",
        game_mode=sys.platform == "win32",
        instance_key=instance or "",
        fatal_fn=notifier,
    )


if __name__ == "__main__":
    sys.exit(main())
