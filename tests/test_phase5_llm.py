"""Phase 5 Stage A tests: safe fallback LLM brain (fakes only, zero network, zero real OS calls)."""

from __future__ import annotations

import json
import time
import urllib.error
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from jarvice.audio.capture import CaptureResult
from jarvice.audio.stt import STTResult
from jarvice.audio.tts import TTSResult
from jarvice.brain.llm import (
    CANONICAL_COMMAND_CATALOG,
    GeminiProvider,
    LLMBrain,
    OllamaProvider,
    build_system_prompt,
    clean_llm_reply_text,
    format_llm_status,
    inspect_llm_status,
    parse_llm_decision,
    resolve_provider,
)
from jarvice.brain.session import run_voice_session, should_allow_window_llm
from jarvice.config import JarviceConfig, LLMConfig, MusicConfig
from jarvice.main import build_router, main as main_cli
from jarvice.net import ConnectivityTracker
from jarvice.tools.apps import AppEntry, AppManager
from jarvice.tools.installer import InstallerManager
from jarvice.tools.media import MediaManager
from jarvice.tools.power import PowerManager
from jarvice.tools.reminders import ReminderManager
from jarvice.tools.settings import SettingsManager
from test_phase3b_media import FakeSpotifyClient
from test_phase4 import _FakeSettingsBackend

FAKE_SECRET_KEY = "AIzaTestFakeSecretKey987654321"
STARBOY = {
    "name": "Starboy",
    "id": "sb1",
    "uri": "spotify:track:sb1",
    "artists": [{"name": "The Weeknd"}],
    "popularity": 95,
}


def _env(tmp_path: Path, *, llm_brain: LLMBrain | None = None, user_title: str = "boss") -> dict[str, Any]:
    cfg = JarviceConfig(logs_dir=tmp_path / "logs", data_dir=tmp_path / "data")
    cfg.assistant.user_title = user_title
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    cfg.logs_dir.mkdir(parents=True, exist_ok=True)
    cfg.power.dry_run = False

    backend = _FakeSettingsBackend()
    reminders = ReminderManager(
        data_dir=cfg.data_dir,
        notify_fn=lambda *_: None,
        speak_fn=lambda *_: None,
        tone_fn=lambda: None,
        ring_max_s=1.0,
    )
    installs: list[str] = []
    installer = InstallerManager(
        search_fn=lambda q: (
            0,
            "Name             Id           Version Source\n"
            "---------------------------------------------\n"
            "VLC media player VideoLAN.VLC 3.0.24  winget\n",
            "",
        ),
        install_fn=lambda pid: installs.append(pid) or (0, "ok", ""),
        network=ConnectivityTracker(ttl_s=60.0, probe_fn=lambda: True),
        on_complete=lambda *_: None,
        async_install=False,
    )
    power_cmds: list[list[str]] = []
    sleeps: list[tuple] = []
    power = PowerManager(
        cfg=cfg.power,
        run_cmd_fn=lambda cmd, **_k: power_cmds.append(list(cmd)),
        lock_fn=lambda: power_cmds.append(["lock"]),
        sleep_fn=lambda *a: sleeps.append(a),
    )
    launched: list[str] = []
    closed_calls: list[tuple[str, bool]] = []
    apps = AppManager(
        data_dir=cfg.data_dir,
        logs_dir=cfg.logs_dir,
        apps_cfg=cfg.apps,
        launch_fn=lambda entry: launched.append(entry.name),
    )
    apps.set_apps([
        AppEntry(name="Notepad", kind="lnk", target="notepad.exe", exe_hint="notepad"),
        AppEntry(name="Google Chrome", kind="lnk", target="chrome.exe", exe_hint="chrome"),
    ])

    def _fake_close(name: str, force: bool = False):
        closed_calls.append((name, force))
        from jarvice.brain.registry import ToolResult
        return ToolResult(reply=f"Closed {name}.", success=True)

    apps.close_app = _fake_close  # type: ignore[method-assign]

    (cfg.data_dir / "spotify_token").write_text('{"access_token": "fake"}', encoding="utf-8")
    sp = FakeSpotifyClient(tracks=[STARBOY], tracks_by_query={})
    cfg.music = MusicConfig(provider_order=["spotify_api", "spotify_uri", "youtube"], device_wait_s=0.05)
    media = MediaManager(
        data_dir=cfg.data_dir,
        app_manager=apps,
        music_cfg=cfg.music,
        send_key_fn=lambda _vk: None,
        uri_launch_fn=lambda _u: None,
        browser_open_fn=lambda _u: True,
        spotify_client_factory=lambda **_k: sp,
        yt_search_fn=lambda q, n: [],
        is_spotify_running_fn=lambda: True,
        sleep_fn=lambda _s: None,
        env_getter=lambda k: "fake-client-id" if k == "SPOTIFY_CLIENT_ID" else None,
        diag_fn=lambda _l: None,
    )
    if llm_brain is None:
        llm_cfg = LLMConfig(provider="none")
        llm_brain = LLMBrain(llm_cfg, logs_dir=cfg.logs_dir)

    _, _, router = build_router(
        cfg,
        app_manager=apps,
        power_manager=power,
        media_manager=media,
        settings_manager=SettingsManager(backend=backend),
        reminder_manager=reminders,
        installer_manager=installer,
        llm_brain=llm_brain,
    )
    return {
        "cfg": cfg,
        "router": router,
        "backend": backend,
        "reminders": reminders,
        "installs": installs,
        "power_cmds": power_cmds,
        "sleeps": sleeps,
        "launched": launched,
        "closed_calls": closed_calls,
        "sp": sp,
    }


def _drive(env: dict[str, Any], transcripts: list[str | None]) -> list[str]:
    queue = list(transcripts)
    words = [t for t in transcripts if t is not None]
    spoken: list[str] = []

    def listen(_timeout_s: float, _silence: float | None = None):
        if not queue:
            return None
        nxt = queue.pop(0)
        if nxt is None:
            return None
        return CaptureResult(
            audio=np.ones(1600, dtype=np.float32) * 0.1,
            sample_rate=16000,
            duration_s=0.1,
            peak_rms=0.1,
            vad_stopped_at=1.0,
            last_speech_at=0.9,
        )

    def transcribe(_cap):
        return STTResult(text=words.pop(0) if words else "", language="en", elapsed_s=0.02, audio_duration_s=0.1)

    def speak(text: str) -> TTSResult:
        spoken.append(text)
        return TTSResult(backend="fake", synth_s=0.01, playback_started_at=1.0, total_s=0.02)

    run_voice_session(
        router=env["router"],
        listen_fn=listen,
        transcribe_fn=transcribe,
        speak_fn=speak,
        sleep_fn=lambda _s: None,
        post_tts_delay_s=0.0,
        conversation_window_enabled=True,
        conversation_max_turns=12,
        status_fn=lambda _m: None,
    )
    return spoken


class _SpyProvider:
    def __init__(self, payload: str | Exception | None, *, name: str = "gemini", model: str = "gemini-3.5-flash-lite"):
        self.name = name
        self.model = model
        self.payload = payload
        self.calls: list[tuple[str, list[dict[str, str]], float]] = []

    def is_available(self) -> bool:
        return True

    def complete(self, system: str, messages: list[dict[str, str]], timeout_s: float) -> str | None:
        self.calls.append((system, list(messages), timeout_s))
        if isinstance(self.payload, Exception):
            raise self.payload
        return self.payload


# --- 1. Provider resolution ---------------------------------------------------------------------


def test_provider_resolution_order_and_fallbacks(tmp_path: Path) -> None:
    def http_ollama_up(url: str, *, method: str = "GET", **_k):
        assert url.endswith("/api/tags") and method == "GET"
        return 200, {"models": [{"name": "qwen2.5:3b"}]}

    def http_ollama_missing_model(url: str, *, method: str = "GET", **_k):
        return 200, {"models": [{"name": "llama3.2:3b"}]}

    def http_ollama_down(url: str, *, method: str = "GET", **_k):
        raise TimeoutError("offline")

    # none -> always None
    assert resolve_provider(
        LLMConfig(provider="none"),
        http_fn=http_ollama_up,
        online_fn=lambda: True,
        env_fn=lambda k, d=None: FAKE_SECRET_KEY if k == "GEMINI_API_KEY" else d,
    ) is None

    # auto prefers Gemini over Ollama when both are available
    prov = resolve_provider(
        LLMConfig(provider="auto"),
        http_fn=http_ollama_up,
        online_fn=lambda: True,
        env_fn=lambda k, d=None: FAKE_SECRET_KEY if k == "GEMINI_API_KEY" else d,
    )
    assert isinstance(prov, GeminiProvider) and prov.name == "gemini"

    # auto falls back to Ollama when Gemini key missing or offline
    prov_ol = resolve_provider(
        LLMConfig(provider="auto"),
        http_fn=http_ollama_up,
        online_fn=lambda: False,
        env_fn=lambda _k, d=None: d,
    )
    assert isinstance(prov_ol, OllamaProvider) and prov_ol.name == "ollama"

    # offline Gemini falls back to Ollama even if key IS set
    prov_offline = resolve_provider(
        LLMConfig(provider="auto"),
        http_fn=http_ollama_up,
        online_fn=lambda: False,
        env_fn=lambda k, d=None: FAKE_SECRET_KEY if k == "GEMINI_API_KEY" else d,
    )
    assert isinstance(prov_offline, OllamaProvider)

    # offline + Ollama down -> None
    assert resolve_provider(
        LLMConfig(provider="auto"),
        http_fn=http_ollama_down,
        online_fn=lambda: False,
        env_fn=lambda k, d=None: FAKE_SECRET_KEY if k == "GEMINI_API_KEY" else d,
    ) is None

    # gemini mode: no key or offline -> None
    assert resolve_provider(LLMConfig(provider="gemini"), online_fn=lambda: True, env_fn=lambda _k, d=None: d) is None
    assert resolve_provider(
        LLMConfig(provider="gemini"),
        online_fn=lambda: False,
        env_fn=lambda k, d=None: FAKE_SECRET_KEY if k == "GEMINI_API_KEY" else d,
    ) is None

    # ollama mode: unreachable falls back in auto to Gemini, in ollama mode returns None
    assert resolve_provider(LLMConfig(provider="ollama"), http_fn=http_ollama_down) is None
    assert isinstance(
        resolve_provider(
            LLMConfig(provider="auto"),
            http_fn=http_ollama_down,
            online_fn=lambda: True,
            env_fn=lambda k, d=None: FAKE_SECRET_KEY if k == "GEMINI_API_KEY" else d,
        ),
        GeminiProvider,
    )

    # configured model missing from Ollama tags list -> unavailable
    assert resolve_provider(LLMConfig(provider="ollama", ollama_model="qwen2.5:3b"), http_fn=http_ollama_missing_model) is None


# --- 2. No provider preserves exact old behaviour & fast cached probe ---------------------------


def test_no_provider_matches_exact_legacy_unmatched_and_fast_cache(tmp_path: Path) -> None:
    calls: list[str] = []
    now = [100.0]

    def fail_ollama(url: str, **_k):
        calls.append(url)
        raise OSError("down")

    brain = LLMBrain(
        LLMConfig(provider="auto"),
        http_fn=fail_ollama,
        online_fn=lambda: True,
        env_fn=lambda _k, d=None: d,
        clock_fn=lambda: now[0],
        logs_dir=tmp_path / "logs",
    )
    env = _env(tmp_path, llm_brain=brain, user_title="boss!")
    r1 = env["router"].handle("blarg flarg quantum")
    assert r1.reply == "Sorry boss, say that again?"
    assert r1.is_unmatched is True and env["router"].last_llm is None
    assert len(calls) == 1

    t0 = time.perf_counter()
    r2 = env["router"].handle("another unknown phrase")
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert r2.reply == "Sorry, say that again?"
    assert len(calls) == 1  # cached probe, no second HTTP attempt
    assert dt_ms < 50.0
    assert "blarg flarg quantum" in (env["cfg"].logs_dir / "unmatched.log").read_text(encoding="utf-8")


# --- 3. Strict intents & never-call guards ------------------------------------------------------


def test_strict_intents_chains_play_and_pending_never_call_llm(tmp_path: Path) -> None:
    spy = _SpyProvider('{"type": "answer", "text": "Should not run."}')
    brain = LLMBrain(LLMConfig(provider="gemini"), provider=spy, logs_dir=tmp_path / "logs")
    env = _env(tmp_path, llm_brain=brain)
    router = env["router"]

    for phrase in (
        "what time is it",
        "turn on dark mode",
        "set brightness to 60 and volume to 40",
        "play Starboy",
        "thanks",
        "send an email to Alice",
        "blarg",  # < 2 words never calls LLM
    ):
        router.handle(phrase)
    assert spy.calls == []

    # Pending prompt active ("Which song?") -> free-form reply stays in _handle_pending
    res_q = router.handle("play")
    assert res_q.followup is not None and res_q.followup.kind == "awaiting_song"
    router.handle("Starboy")
    assert spy.calls == []


# --- 4. Answer / Clarify sanitization and title rule -------------------------------------------


def test_answer_cleaning_markdown_emoji_sentences_and_title_rule(tmp_path: Path) -> None:
    raw_json = json.dumps({
        "type": "answer",
        "text": "# **Paris** is the capital of `France` 😊 See https://example.com for details. "
                "It has many museums! This third sentence must be dropped. And a fourth too.",
    })
    spy = _SpyProvider(raw_json)
    brain = LLMBrain(LLMConfig(provider="gemini", max_answer_chars=120), provider=spy, logs_dir=tmp_path / "logs")
    env = _env(tmp_path, llm_brain=brain, user_title="boss!")
    router = env["router"]

    res1 = router.handle("what is the capital of France")
    assert res1.success is True and res1.is_unmatched is False
    assert "*" not in res1.reply and "#" not in res1.reply and "`" not in res1.reply
    assert "https://" not in res1.reply and "😊" not in res1.reply
    assert "third sentence" not in res1.reply
    assert len(res1.reply) <= 130  # cleaned <= 120 + ", boss!"
    assert res1.reply.endswith(", boss!")
    assert router.last_llm is not None and router.last_llm["type"] == "answer" and router.last_llm["accepted"] is True

    # Clarify attaches no pending state and follows second-turn boss rule (no second boss!)
    spy.payload = '{"type": "clarify", "text": "Did you want volume or brightness adjusted?"}'
    res2 = router.handle("make it better please")
    assert "Did you want volume or brightness adjusted?" in res2.reply
    assert "boss" not in res2.reply
    assert not router.context.has_active_pending()


# --- 5. Command acceptance + safety wall refusals -----------------------------------------------


def test_command_accepted_runs_through_real_router_and_fake_backend(tmp_path: Path) -> None:
    spy = _SpyProvider('{"type": "command", "command": "set brightness to 80"}')
    brain = LLMBrain(LLMConfig(provider="gemini"), provider=spy, logs_dir=tmp_path / "logs")
    env = _env(tmp_path, llm_brain=brain)
    env["backend"].brightness = 30

    res = env["router"].handle("it's too dark in here")
    assert env["backend"].brightness == 80
    assert "80 percent" in res.reply
    assert env["router"].last_llm == {
        "provider": "gemini",
        "model": "gemini-3.5-flash-lite",
        "ms": env["router"].last_llm["ms"],
        "type": "command",
        "accepted": True,
        "intent": "set_setting",
    }
    actions = (env["cfg"].logs_dir / "actions.log").read_text(encoding="utf-8")
    assert "llm |" in actions and "accepted=True" in actions and "intent=set_setting" in actions


@pytest.mark.parametrize("forbidden_cmd", [
    "shutdown",
    "restart",
    "sleep",
    "lock",
    "close chrome",
    "force close chrome",
    "install vlc",
    "turn off wifi",
    "turn off bluetooth",
    "turn on airplane mode",
    "turn on hotspot",
    "turn on battery saver",
    "cancel all alarms",
    "cancel my alarm",
    "forget my app choices",
    "forget my song memory",
    "stop the alarm",
    "snooze",
    "send a text to bob",
])
def test_command_refused_for_every_forbidden_class(tmp_path: Path, forbidden_cmd: str) -> None:
    spy = _SpyProvider(json.dumps({"type": "command", "command": forbidden_cmd}))
    brain = LLMBrain(LLMConfig(provider="gemini"), provider=spy, logs_dir=tmp_path / "logs")
    env = _env(tmp_path, llm_brain=brain)
    env["reminders"].set_alarm(when="7 AM")

    res = env["router"].handle("take care of that thing for me")
    assert "please say it directly:" in res.reply and forbidden_cmd in res.reply
    assert res.success is False
    assert env["power_cmds"] == []
    assert env["sleeps"] == []
    assert env["closed_calls"] == []
    assert env["installs"] == []
    assert env["backend"].wifi == "on" and env["backend"].bluetooth == "on"
    assert not env["router"].context.has_active_pending()
    assert env["router"].last_llm is not None and env["router"].last_llm["accepted"] is False


def test_command_chain_unknown_and_errors_fallback_without_execution(tmp_path: Path) -> None:
    spy = _SpyProvider('{"type": "command", "command": "turn on dark mode and set brightness to 60"}')
    brain = LLMBrain(LLMConfig(provider="gemini"), provider=spy, logs_dir=tmp_path / "logs")
    env = _env(tmp_path, llm_brain=brain)
    env["backend"].theme = "light"

    # Chain from LLM must not execute
    r_chain = env["router"].handle("make it cozy and dim")
    assert "say that again" in r_chain.reply.lower() and env["backend"].theme == "light"
    assert env["router"].last_llm["accepted"] is False

    # Unknown command from LLM must not execute
    spy.payload = '{"type": "command", "command": "defenestrate the toaster"}'
    r_unk = env["router"].handle("do that weird thing")
    assert "say that again" in r_unk.reply.lower()

    # Malformed JSON -> fallback
    spy.payload = "{not valid json"
    assert "say that again" in env["router"].handle("tell me something strange").reply.lower()

    # Timeout / exception -> fallback
    spy.payload = TimeoutError("timed out")
    assert "say that again" in env["router"].handle("tell me something else").reply.lower()


# --- 6. Session rules & window chatter guard ----------------------------------------------------


def test_session_window_chatter_vs_question_vs_first_turn(tmp_path: Path) -> None:
    assert should_allow_window_llm("yeah that was crazy") is False
    assert should_allow_window_llm("what is") is False  # < 3 words
    assert should_allow_window_llm("what is the capital of France") is True
    assert should_allow_window_llm("tell Jarvice a joke") is True

    spy = _SpyProvider('{"type": "answer", "text": "Paris is the capital of France."}')
    brain = LLMBrain(LLMConfig(provider="gemini"), provider=spy, logs_dir=tmp_path / "logs")
    env = _env(tmp_path, llm_brain=brain)

    spoken = _drive(env, [
        "random first turn phrase",       # turn 1 (first command) -> calls LLM
        "yeah that was crazy",             # turn 2 (window chatter) -> NO LLM call
        "what is the capital of France",   # turn 3 (window question >=3 words) -> calls LLM
        None,
    ])
    assert len(spy.calls) == 2
    assert "Sorry" in spoken[1]
    assert "Paris is the capital of France" in spoken[2]


# --- 7. Gemini request format, header-only key, history cap, errors & cooldown ------------------


def test_gemini_request_body_history_truncation_and_key_isolation(tmp_path: Path, capsys) -> None:
    seen_requests: list[dict[str, Any]] = []

    def fake_http(url: str, *, method: str = "POST", headers: dict[str, str], body: bytes | None, timeout_s: float):
        parsed = json.loads(body.decode("utf-8"))
        seen_requests.append({"url": url, "method": method, "headers": dict(headers), "body": parsed})
        return 200, {
            "candidates": [{
                "finishReason": "STOP",
                "content": {"parts": [{"text": '```json\n{"type": "answer", "text": "Eight ounces."}\n```'}]},
            }]
        }

    cfg = LLMConfig(provider="gemini", gemini_model="gemini-3.5-flash")
    brain = LLMBrain(
        cfg,
        http_fn=fake_http,
        online_fn=lambda: True,
        env_fn=lambda k, d=None: FAKE_SECRET_KEY if k == "GEMINI_API_KEY" else d,
        logs_dir=tmp_path / "logs",
    )
    history = [
        ("user", "u1 " + ("x" * 250)),
        ("assistant", "a1 " + ("y" * 250)),
        ("user", "u2"),
        ("assistant", "a2"),
        ("user", "u3"),
        ("assistant", "a3"),
    ]
    decision = brain.ask("how many ounces in a cup", history)
    assert decision is not None and decision.type == "answer" and decision.text == "Eight ounces."

    req = seen_requests[0]
    assert FAKE_SECRET_KEY not in req["url"]
    assert "?" not in req["url"]
    assert req["headers"].get("x-goog-api-key") == FAKE_SECRET_KEY
    assert "gemini-3.5-flash:generateContent" in req["url"]

    gen_cfg = req["body"]["generationConfig"]
    assert gen_cfg["responseMimeType"] == "application/json"
    assert gen_cfg["thinkingConfig"] == {"thinkingBudget": 0}
    assert gen_cfg["temperature"] == 0.2 and gen_cfg["maxOutputTokens"] == 200

    # Last 4 turns from history + current utterance = 5 messages; each prior <= 200 chars; roles user/model
    contents = req["body"]["contents"]
    assert len(contents) == 5
    assert [c["role"] for c in contents] == ["user", "model", "user", "model", "user"]
    assert contents[0]["parts"][0]["text"] == "u2"
    assert contents[-1]["parts"][0]["text"] == "how many ounces in a cup"
    # Verify 200-char cap when long turn falls within last 4
    seen_requests.clear()
    brain.ask("next question", [("user", "Z" * 300), ("assistant", "W" * 300)])
    assert len(seen_requests[0]["body"]["contents"][0]["parts"][0]["text"]) == 200
    assert len(seen_requests[0]["body"]["contents"][1]["parts"][0]["text"]) == 200

    # Prompt includes canonical catalog + brevity + clarify rules
    sys_text = req["body"]["systemInstruction"]["parts"][0]["text"]
    assert "answers: at most 2 short sentences, no markdown, no emojis, no lists" in sys_text
    assert "if unsure, return clarify" in sys_text
    for sample_cmd in CANONICAL_COMMAND_CATALOG[:5]:
        assert sample_cmd in sys_text

    # --llm-status & logs must never contain the key
    status_out = format_llm_status(
        inspect_llm_status(
            cfg,
            http_fn=lambda *_a, **_k: (503, b""),
            online_fn=lambda: True,
            env_fn=lambda k, d=None: FAKE_SECRET_KEY if k == "GEMINI_API_KEY" else d,
        )
    )
    assert "gemini_key=set" in status_out and FAKE_SECRET_KEY not in status_out
    assert FAKE_SECRET_KEY not in repr(brain.active_provider())
    assert capsys.readouterr().out == ""


def test_gemini_400_thinking_retry_and_429_5xx_403_blocked(tmp_path: Path) -> None:
    now = [1000.0]
    printed: list[str] = []
    calls: list[dict[str, Any]] = []
    mode = ["retry_400"]

    def fake_http(url: str, *, method: str = "POST", headers: dict[str, str], body: bytes | None, timeout_s: float):
        parsed = json.loads(body.decode("utf-8"))
        calls.append(parsed)
        if mode[0] == "retry_400":
            if "thinkingConfig" in parsed["generationConfig"]:
                return 400, {"error": {"message": "Unknown name thinkingConfig"}}
            return 200, {"candidates": [{"content": {"parts": [{"text": '{"type":"answer","text":"OK."}'}]}}]}
        if mode[0] == "429":
            return 429, {"error": {"message": "quota exceeded"}}
        if mode[0] == "503":
            return 503, b"service unavailable"
        if mode[0] == "403":
            return 403, {"error": {"message": "bad key"}}
        if mode[0] == "blocked":
            return 200, {"candidates": [{"finishReason": "SAFETY", "content": {"parts": [{"text": "{}"}]}}]}
        return 200, {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": '{"type":"answer","text":"Back."}'}]}}]}

    gem = GeminiProvider(
        model="gemini-3.5-flash",
        api_key=FAKE_SECRET_KEY,
        online_fn=lambda: True,
        http_fn=fake_http,
        clock_fn=lambda: now[0],
        logs_dir=tmp_path / "logs",
        print_fn=printed.append,
    )

    # 1. HTTP 400 rejecting thinkingConfig triggers 1 retry without it & remembers for session
    assert gem.complete("sys", [{"role": "user", "content": "hi"}], 5.0) == '{"type":"answer","text":"OK."}'
    assert len(calls) == 2 and "thinkingConfig" not in calls[1]["generationConfig"]
    mode[0] = "ok"
    assert gem.complete("sys", [{"role": "user", "content": "hi2"}], 5.0) == '{"type":"answer","text":"Back."}'
    assert len(calls) == 3 and "thinkingConfig" not in calls[2]["generationConfig"]

    # 2. Blocked safety candidate -> None
    mode[0] = "blocked"
    assert gem.complete("sys", [{"role": "user", "content": "x"}], 5.0) is None

    # 3. 429 -> None + 60s cooldown (0 HTTP calls during cooldown) + recovery at +60s
    calls.clear()
    mode[0] = "429"
    assert gem.complete("sys", [{"role": "user", "content": "q1"}], 5.0) is None
    assert len(calls) == 1
    now[0] += 30.0
    mode[0] = "ok"
    assert gem.complete("sys", [{"role": "user", "content": "q2"}], 5.0) is None
    assert len(calls) == 1  # no request sent while in cooldown
    now[0] += 31.0
    assert gem.complete("sys", [{"role": "user", "content": "q3"}], 5.0) == '{"type":"answer","text":"Back."}'
    assert len(calls) == 2

    # 4. 5xx -> None + 60s cooldown
    mode[0] = "503"
    assert gem.complete("sys", [{"role": "user", "content": "q4"}], 5.0) is None
    assert gem.is_in_cooldown() is True
    now[0] += 61.0
    assert gem.is_in_cooldown() is False

    # 5. 403 -> unavailable until restart, prints warning once without key
    calls.clear()
    mode[0] = "403"
    assert gem.complete("sys", [{"role": "user", "content": "q5"}], 5.0) is None
    assert gem.is_available() is False
    assert gem.complete("sys", [{"role": "user", "content": "q6"}], 5.0) is None
    assert len(calls) == 1
    assert len(printed) == 1 and "403" in printed[0] and FAKE_SECRET_KEY not in printed[0]
    actions_txt = (tmp_path / "logs" / "actions.log").read_text(encoding="utf-8")
    assert "gemini status=429 cooldown=60s" in actions_txt
    assert FAKE_SECRET_KEY not in actions_txt


def test_gemini_transport_error_never_leaks_headers_or_key(monkeypatch) -> None:
    def failing_urlopen(req, timeout=6.0):
        raise urllib.error.URLError(f"failed talking to {req.full_url}")

    monkeypatch.setattr("urllib.request.urlopen", failing_urlopen)
    gem = GeminiProvider(model="gemini-3.5-flash-lite", api_key=FAKE_SECRET_KEY, online_fn=lambda: True)
    assert gem.complete("sys", [{"role": "user", "content": "hello"}], 1.0) is None


# --- 8. Ollama secondary provider & CLI --llm-status -------------------------------------------


def test_ollama_request_body_and_parse_defensive() -> None:
    captured: list[dict[str, Any]] = []

    def fake_ollama(url: str, *, method: str = "POST", headers: dict[str, str], body: bytes | None, timeout_s: float):
        if method == "GET":
            return 200, {"models": [{"name": "qwen2.5:3b"}]}
        captured.append(json.loads(body.decode("utf-8")))
        return 200, {"message": {"content": '{"type": "answer", "text": "Local reply."}'}}

    ol = OllamaProvider(url="http://localhost:11434", model="qwen2.5:3b", http_fn=fake_ollama)
    assert ol.is_available() is True
    out = ol.complete("sys", [{"role": "user", "content": "hi"}], 4.0)
    assert out == '{"type": "answer", "text": "Local reply."}'
    assert captured[0]["stream"] is False and captured[0]["format"] == "json"
    assert clean_llm_reply_text("Hello **world** `ok`!", 300) == "Hello world ok!"
    assert parse_llm_decision("noise before {\"type\":\"command\",\"command\":\"mute\"} after") is not None


def test_cli_llm_status_exits_zero_and_masks_key(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_SECRET_KEY)
    monkeypatch.setattr("jarvice.brain.llm._default_http_fn", lambda *_a, **_k: (503, b""))
    monkeypatch.setattr("jarvice.net.default_network.probe_network_online", lambda: True)
    rc = main_cli(["--data-dir", str(tmp_path), "--llm-status"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "provider=gemini" in out
    assert "gemini_key=set" in out
    assert "ollama_reachable=no" in out
    assert "online=yes" in out
    assert FAKE_SECRET_KEY not in out


# --- 9. Fix 1 (fuzzy setting wall) & Fix 2 (no double handle on TypeError) -------------------


@pytest.mark.parametrize("fuzzy_cmd", [
    "turn off the wife eye",
    "turn off blutooth",
    "switch to dark mood",
])
def test_llm_confirm_setting_fuzzy_refused_and_never_toggles(tmp_path: Path, fuzzy_cmd: str) -> None:
    spy = _SpyProvider(json.dumps({"type": "command", "command": fuzzy_cmd}))
    brain = LLMBrain(LLMConfig(provider="gemini"), provider=spy, logs_dir=tmp_path / "logs")
    env = _env(tmp_path, llm_brain=brain)
    env["backend"].theme = "light"

    spoken = _drive(env, ["the internet is way too distracting right now", "yes", None])
    assert "please say it directly:" in spoken[0] and fuzzy_cmd in spoken[0]
    assert not env["router"].context.has_active_pending()
    assert env["backend"].wifi == "on"
    assert env["backend"].bluetooth == "on"
    assert env["backend"].theme == "light"

    actions = (env["cfg"].logs_dir / "actions.log").read_text(encoding="utf-8")
    assert "accepted=False intent=confirm_setting_fuzzy" in actions


def test_direct_user_fuzzy_setting_still_prompts_and_confirms(tmp_path: Path) -> None:
    spy = _SpyProvider('{"type": "answer", "text": "Should never run."}')
    brain = LLMBrain(LLMConfig(provider="gemini"), provider=spy, logs_dir=tmp_path / "logs")
    env = _env(tmp_path, llm_brain=brain, user_title="boss!")

    spoken = _drive(env, ["turn off the wife eye", "yes", None])
    assert spy.calls == []
    assert spoken[0] == "Did you mean Wi-Fi, boss?"
    assert spoken[1] == "Wi-Fi is off."
    assert env["backend"].wifi == "off"


def test_session_handle_typeerror_propagates_and_runs_once() -> None:
    from jarvice.brain.context import ConversationContext
    from jarvice.brain.registry import ToolRegistry

    class _BuggyRouter:
        def __init__(self) -> None:
            self.context = ConversationContext()
            self.registry = ToolRegistry()
            self.calls: list[tuple[str, bool]] = []

        def match(self, _text: str):
            return type("M", (), {"intent": "unknown"})()

        def handle(self, text: str, *, allow_llm: bool = True):
            self.calls.append((text, allow_llm))
            raise TypeError("internal router bug")

    router = _BuggyRouter()
    queue: list[str] = ["hello there world"]

    def listen(_t: float, _s: float | None = None):
        return CaptureResult(
            audio=np.ones(1600, dtype=np.float32) * 0.1,
            sample_rate=16000,
            duration_s=0.1,
            peak_rms=0.1,
            vad_stopped_at=1.0,
            last_speech_at=0.9,
        )

    with pytest.raises(TypeError, match="internal router bug"):
        run_voice_session(
            router=router,  # type: ignore[arg-type]
            listen_fn=listen,
            transcribe_fn=lambda _c: queue.pop(0),
            speak_fn=lambda _s: TTSResult(backend="fake", synth_s=0.01, playback_started_at=1.0, total_s=0.02),
            sleep_fn=lambda _s: None,
            post_tts_delay_s=0.0,
            status_fn=lambda _m: None,
        )
    assert router.calls == [("hello there world", True)]


def test_session_legacy_router_without_allow_llm_called_once() -> None:
    from jarvice.brain.context import ConversationContext
    from jarvice.brain.registry import ToolRegistry, ToolResult

    class _LegacyRouter:
        def __init__(self) -> None:
            self.context = ConversationContext()
            self.registry = ToolRegistry()
            self.calls: list[str] = []

        def match(self, _text: str):
            return type("M", (), {"intent": "get_time"})()

        def handle(self, text: str):
            self.calls.append(text)
            return ToolResult(reply="It is 5 PM.", end_conversation=True)

    router = _LegacyRouter()
    turns = ["what time is it"]

    run_voice_session(
        router=router,  # type: ignore[arg-type]
        listen_fn=lambda _t, _s=None: CaptureResult(
            audio=np.ones(1600, dtype=np.float32) * 0.1,
            sample_rate=16000,
            duration_s=0.1,
            peak_rms=0.1,
            vad_stopped_at=1.0,
            last_speech_at=0.9,
        ),
        transcribe_fn=lambda _c: turns.pop(0),
        speak_fn=lambda _s: TTSResult(backend="fake", synth_s=0.01, playback_started_at=1.0, total_s=0.02),
        sleep_fn=lambda _s: None,
        post_tts_delay_s=0.0,
        status_fn=lambda _m: None,
    )
    assert router.calls == ["what time is it"]


# --- 10. Brief #4: model default, thinkingConfig per model, 404 circuit breaker, non-200 warnings ----


def _gem_ok_body(text: str = '{"type":"answer","text":"Paris."}') -> dict:
    return {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": text}]}}]}


def test_default_gemini_model_is_consistent_everywhere() -> None:
    import yaml

    from jarvice.config import DEFAULT_GEMINI_MODEL, PROJECT_ROOT

    assert DEFAULT_GEMINI_MODEL == "gemini-3.5-flash-lite"
    assert LLMConfig().gemini_model == DEFAULT_GEMINI_MODEL
    assert GeminiProvider().model == DEFAULT_GEMINI_MODEL
    shipped = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    assert shipped["llm"]["gemini_model"] == DEFAULT_GEMINI_MODEL
    fixture = yaml.safe_load((Path(__file__).parent / "fixtures" / "test_config.yaml").read_text(encoding="utf-8"))
    assert fixture["llm"]["gemini_model"] == DEFAULT_GEMINI_MODEL
    assert "gemini-2.5" not in (PROJECT_ROOT / "jarvice" / "brain" / "llm.py").read_text(encoding="utf-8")


def test_lite_model_never_sends_thinking_config_single_roundtrip(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []

    def fake_http(url, *, method="POST", headers, body, timeout_s):
        parsed = json.loads(body.decode("utf-8"))
        calls.append(parsed)
        if "thinkingConfig" in parsed["generationConfig"]:
            return 400, {"error": {"status": "INVALID_ARGUMENT", "message": "thinking is not supported by this model"}}
        return 200, _gem_ok_body()

    gem = GeminiProvider(model="gemini-3.5-flash-lite", api_key=FAKE_SECRET_KEY, online_fn=lambda: True,
                         http_fn=fake_http, logs_dir=tmp_path / "logs", print_fn=lambda _l: None)
    for _ in range(2):
        assert gem.complete("sys", [{"role": "user", "content": "capital of France"}], 5.0) == '{"type":"answer","text":"Paris."}'
    assert len(calls) == 2  # exactly one request per turn, no 400 round trip
    assert all("thinkingConfig" not in c["generationConfig"] for c in calls)


def test_non_lite_400_thinking_retries_once_then_never_sends_it(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []
    printed: list[str] = []

    def fake_http(url, *, method="POST", headers, body, timeout_s):
        parsed = json.loads(body.decode("utf-8"))
        calls.append(parsed)
        if "thinkingConfig" in parsed["generationConfig"]:
            return 400, {"error": {"status": "INVALID_ARGUMENT", "message": "Invalid JSON payload: thinkingConfig"}}
        return 200, _gem_ok_body()

    gem = GeminiProvider(model="gemini-3.5-flash", api_key=FAKE_SECRET_KEY, online_fn=lambda: True,
                         http_fn=fake_http, logs_dir=tmp_path / "logs", print_fn=printed.append)
    assert gem.complete("sys", [{"role": "user", "content": "a"}], 5.0) is not None
    assert gem.complete("sys", [{"role": "user", "content": "b"}], 5.0) is not None
    assert ["thinkingConfig" in c["generationConfig"] for c in calls] == [True, False, False]
    assert printed == []  # the thinking fallback is silent


def test_http_404_model_circuit_breaker_warns_once_and_stops_requests(tmp_path: Path) -> None:
    calls: list[str] = []
    printed: list[str] = []

    def fake_http(url, *, method="POST", headers, body, timeout_s):
        calls.append(url)
        return 404, {"error": {"code": 404, "status": "NOT_FOUND",
                               "message": "This model models/gemini-old is no longer available to new users."}}

    gem = GeminiProvider(model="gemini-old", api_key=FAKE_SECRET_KEY, online_fn=lambda: True,
                         http_fn=fake_http, logs_dir=tmp_path / "logs", print_fn=printed.append)
    assert gem.complete("sys", [{"role": "user", "content": "q1"}], 5.0) is None
    assert gem.is_available() is False
    assert gem.complete("sys", [{"role": "user", "content": "q2"}], 5.0) is None
    assert len(calls) == 1  # circuit breaker: no second request this session
    assert printed == ["[llm] Gemini model 'gemini-old' not available (HTTP 404) - set llm.gemini_model"]
    log = (tmp_path / "logs" / "actions.log").read_text(encoding="utf-8")
    assert "gemini status=404 model=gemini-old model_unavailable" in log and "NOT_FOUND" in log
    assert FAKE_SECRET_KEY not in log and all(FAKE_SECRET_KEY not in p for p in printed)


def test_other_non_200_warns_once_logs_and_backs_off(tmp_path: Path) -> None:
    now = [100.0]
    calls: list[str] = []
    printed: list[str] = []
    status = [400]

    def fake_http(url, *, method="POST", headers, body, timeout_s):
        calls.append(url)
        if status[0] == 200:
            return 200, _gem_ok_body()
        return status[0], {"error": {"status": "INVALID_ARGUMENT", "message": "Request contains an invalid argument."}}

    gem = GeminiProvider(model="gemini-3.5-flash-lite", api_key=FAKE_SECRET_KEY, online_fn=lambda: True,
                         http_fn=fake_http, clock_fn=lambda: now[0], logs_dir=tmp_path / "logs", print_fn=printed.append)
    assert gem.complete("sys", [{"role": "user", "content": "q1"}], 5.0) is None
    assert gem.is_in_cooldown() is True
    assert gem.complete("sys", [{"role": "user", "content": "q2"}], 5.0) is None and len(calls) == 1
    now[0] += 61.0
    assert gem.complete("sys", [{"role": "user", "content": "q3"}], 5.0) is None and len(calls) == 2
    assert len(printed) == 1 and "HTTP 400" in printed[0] and "INVALID_ARGUMENT" in printed[0]
    now[0] += 61.0
    status[0] = 200
    assert gem.complete("sys", [{"role": "user", "content": "q4"}], 5.0) == '{"type":"answer","text":"Paris."}'
    log = (tmp_path / "logs" / "actions.log").read_text(encoding="utf-8")
    assert log.count("gemini status=400") == 2 and FAKE_SECRET_KEY not in log


def test_router_404_falls_back_to_legacy_reply(tmp_path: Path, monkeypatch, capsys) -> None:
    calls: list[str] = []
    printed: list[str] = []

    def fake_http(url, *, method="POST", headers, body, timeout_s):
        calls.append(url)
        return 404, {"error": {"status": "NOT_FOUND", "message": "gone"}}

    brain = LLMBrain(LLMConfig(provider="gemini", gemini_model="gemini-old"), http_fn=fake_http,
                     online_fn=lambda: True, env_fn=lambda k, d=None: FAKE_SECRET_KEY if k == "GEMINI_API_KEY" else d,
                     logs_dir=tmp_path / "logs", print_fn=printed.append)
    env = _env(tmp_path, llm_brain=brain)
    assert env["router"].handle("tell me something interesting about owls").reply == "Sorry boss, say that again?"
    assert brain.active_provider() is None  # breaker open -> no provider for the rest of the session
    assert env["router"].handle("tell me something else interesting").reply == "Sorry, say that again?"
    assert len(calls) == 1 and len(printed) == 1
    assert FAKE_SECRET_KEY not in printed[0]

    monkeypatch.setenv("GEMINI_API_KEY", FAKE_SECRET_KEY)
    monkeypatch.setattr("jarvice.brain.llm._default_http_fn", lambda *_a, **_k: (503, b""))
    monkeypatch.setattr("jarvice.net.default_network.probe_network_online", lambda: True)
    assert main_cli(["--data-dir", str(tmp_path), "--llm-status"]) == 0
    status_out = capsys.readouterr().out
    assert "provider=gemini" in status_out and "gemini_key=set" in status_out and FAKE_SECRET_KEY not in status_out


# --- 11. Brief #7 / Task 5: plain-text answers, responseSchema + 400 fallback, context filter & grounding ---


def test_plain_text_becomes_cleaned_answer_and_command_looking_plain_text_never_executes(tmp_path: Path) -> None:
    spy = _SpyProvider("Head over to Howrah Bridge. Explore the flower market nearby. Third extra sentence.")
    brain = LLMBrain(LLMConfig(provider="gemini"), provider=spy, logs_dir=tmp_path / "logs")
    env = _env(tmp_path, llm_brain=brain)
    env["backend"].volume = 30

    res = env["router"].handle("then where should I go")
    assert res.success is True
    assert "Head over to Howrah Bridge." in res.reply
    assert "Explore the flower market nearby" in res.reply
    assert "Third extra" not in res.reply

    # Plain text that looks like a command ("set volume to 100") must be spoken only, never executed
    spy.payload = "set volume to 100"
    res_cmd_text = env["router"].handle("what do you think about music")
    assert res_cmd_text.success is True
    assert "set volume to 100" in res_cmd_text.reply
    assert env["backend"].volume == 30


def test_malformed_json_gives_fallback_and_logs_bad_json_reason(tmp_path: Path) -> None:
    spy = _SpyProvider('{"type": "answ')
    brain = LLMBrain(LLMConfig(provider="gemini"), provider=spy, logs_dir=tmp_path / "logs")
    env = _env(tmp_path, llm_brain=brain)

    res = env["router"].handle("tell me something unusual")
    assert "say that again" in res.reply.lower()
    actions = (env["cfg"].logs_dir / "actions.log").read_text(encoding="utf-8")
    assert "parse_error reason=bad_json" in actions


def test_gemini_request_includes_response_schema_and_400_fallback_drops_it(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []
    printed: list[str] = []

    def fake_http(url, *, method="POST", headers, body, timeout_s):
        parsed = json.loads(body.decode("utf-8"))
        calls.append(parsed)
        if "responseSchema" in parsed["generationConfig"]:
            return 400, {"error": {"status": "INVALID_ARGUMENT", "message": "Unknown name responseSchema"}}
        return 200, _gem_ok_body()

    gem = GeminiProvider(
        model="gemini-3.5-flash-lite",
        api_key=FAKE_SECRET_KEY,
        online_fn=lambda: True,
        http_fn=fake_http,
        logs_dir=tmp_path / "logs",
        print_fn=printed.append,
    )
    assert gem.complete("sys", [{"role": "user", "content": "q1"}], 5.0) == '{"type":"answer","text":"Paris."}'
    assert gem.complete("sys", [{"role": "user", "content": "q2"}], 5.0) == '{"type":"answer","text":"Paris."}'

    schema0 = calls[0]["generationConfig"]["responseSchema"]
    assert schema0["type"] == "OBJECT"
    assert schema0["required"] == ["type"]
    assert schema0["properties"]["type"]["enum"] == ["answer", "command", "clarify"]
    assert ["responseSchema" in c["generationConfig"] for c in calls] == [True, False, False]
    assert printed == []


def test_p3b_replay_rejects_ungrounded_volume_command_and_keeps_grounded_command(tmp_path: Path) -> None:
    class _P3bProvider:
        name = "gemini"
        model = "gemini-3.5-flash-lite"

        def __init__(self) -> None:
            self.calls: list[list[dict[str, str]]] = []
            self.reply = '{"type":"answer","text":"Start at Victoria Memorial."}'

        @staticmethod
        def is_available() -> bool:
            return True

        def complete(self, _sys: str, messages: list[dict[str, str]], timeout_s: float) -> str:
            self.calls.append(list(messages))
            return self.reply

    prov = _P3bProvider()
    brain = LLMBrain(LLMConfig(provider="gemini"), provider=prov, logs_dir=tmp_path / "logs")
    env = _env(tmp_path, llm_brain=brain)
    env["backend"].volume = 30
    env["backend"].brightness = 40

    # Device turn + Kolkata LLM exchange + ungrounded command returned on follow-up
    env["router"].handle("a bit louder")
    assert env["backend"].volume == 35
    env["router"].handle("I want to visit Kolkata, where should I go first?")

    prov.reply = '{"type":"command","command":"volume up"}'
    res = env["router"].handle("Then, where should I go?")
    assert "say that again" in res.reply.lower()
    assert env["backend"].volume == 35
    actions = (env["cfg"].logs_dir / "actions.log").read_text(encoding="utf-8")
    assert "accepted=False intent=set_setting reason=ungrounded" in actions

    # Grounded command still executes cleanly
    prov.reply = '{"type":"command","command":"set brightness to 80"}'
    res_bri = env["router"].handle("it's too dark in here")
    assert env["backend"].brightness == 80
    assert "80 percent" in res_bri.reply


def test_llm_history_filter_excludes_device_turns_and_clears_on_reset(tmp_path: Path) -> None:
    spy = _SpyProvider('{"type":"answer","text":"Start at Victoria Memorial."}')
    brain = LLMBrain(LLMConfig(provider="gemini"), provider=spy, logs_dir=tmp_path / "logs")
    env = _env(tmp_path, llm_brain=brain)

    env["router"].handle("a bit louder")
    env["router"].handle("what time is it")
    assert spy.calls == []

    env["router"].handle("I want to visit Kolkata, where should I go first?")
    assert len(spy.calls) == 1
    assert spy.calls[0][1] == [{"role": "user", "content": "I want to visit Kolkata, where should I go first?"}]

    spy.payload = '{"type":"answer","text":"Then visit Howrah Bridge."}'
    env["router"].handle("Then, where should I go?")
    assert len(spy.calls) == 2
    msgs2 = spy.calls[1][1]
    assert [m["role"] for m in msgs2] == ["user", "assistant", "user"]
    assert "I want to visit Kolkata" in msgs2[0]["content"]
    assert "Victoria Memorial" in msgs2[1]["content"]
    assert all("louder" not in m["content"].lower() and "volume" not in m["content"].lower() for m in msgs2)

    env["router"].context.reset_conversation()
    env["router"].handle("who built it")
    assert spy.calls[2][1] == [{"role": "user", "content": "who built it"}]
