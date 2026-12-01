"""Task 4 tests: level TTS prewarm, Wi-Fi network recovery, LLM parse diagnostics & retry, restricted prompt, and 1-line logs."""

from __future__ import annotations

import io
import json
import logging
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from jarvice.audio.tts import TTSEngine
from jarvice.brain.context import WAKE_ACK_POOL, get_all_prewarm_phrases, get_level_prewarm_phrases
from jarvice.brain.llm import (
    RESTRICTED_COMMAND_CATALOG,
    LLMBrain,
    LLMDecision,
    build_system_prompt,
    parse_llm_decision_with_reason,
)
from jarvice.config import JarviceConfig, LLMConfig, TTSConfig
from jarvice.logger import setup_logging
from jarvice.main import build_router
from jarvice.net import ConnectivityTracker
from jarvice.tools.power import PowerManager
from jarvice.tools.settings import SettingsManager
from tests.test_phase4 import _FakeSettingsBackend


def test_level_prewarm_cache_capacity_pausing_and_error_stop(tmp_path: Path) -> None:
    cfg = JarviceConfig(logs_dir=tmp_path / "logs", data_dir=tmp_path / "data")
    tracker = ConnectivityTracker(ttl_s=60.0, probe_fn=lambda: True)
    tts = TTSEngine(cfg.tts, network=tracker)

    level_phrases = get_level_prewarm_phrases()
    assert len(level_phrases) == 42
    assert "Brightness is at 0 percent." in level_phrases
    assert "Brightness is at 100 percent." in level_phrases
    assert "Volume is at 0 percent." in level_phrases
    assert "Volume is at 100 percent." in level_phrases

    sr = cfg.tts.sample_rate
    pcm = np.ones(sr // 10, dtype=np.float32) * 0.1

    all_startup = get_all_prewarm_phrases()
    assert len(set(all_startup) | set(level_phrases)) <= tts._cache_limit
    for p in all_startup:
        tts._cache_put(p, pcm, sr)

    order: list[str] = []
    gate = threading.Event()

    def _startup_job() -> None:
        time.sleep(0.02)
        order.append("startup_done")
        gate.set()

    startup_t = threading.Thread(target=_startup_job, daemon=True)
    startup_t.start()

    busy = {"flag": True}
    busy_checks = {"count": 0}

    def _is_busy() -> bool:
        busy_checks["count"] += 1
        if busy_checks["count"] >= 2:
            busy["flag"] = False
        return busy["flag"]

    def _synth(phrase: str) -> tuple[np.ndarray, int]:
        assert gate.is_set()
        order.append(phrase)
        return pcm, sr

    lvl_t = tts.prewarm_level_replies_async(
        phrases=level_phrases,
        after_thread=startup_t,
        is_busy_fn=_is_busy,
        synth_fn=_synth,
        poll_interval_s=0.01,
        wait_timeout_s=5.0,
    )
    assert lvl_t is not None
    assert not lvl_t.is_alive()
    assert order[0] == "startup_done"
    assert busy_checks["count"] >= 2
    for phrase in WAKE_ACK_POOL:
        assert tts.is_cached(phrase)
    for phrase in level_phrases:
        assert tts.is_cached(phrase)

    # Silent stop on synthesis error
    tts2 = TTSEngine(TTSConfig(), network=tracker)
    calls = {"n": 0}

    def _fail_second(_p: str):
        calls["n"] += 1
        if calls["n"] >= 2:
            raise RuntimeError("transient edge failure")
        return pcm, sr

    t_err = tts2.prewarm_level_replies_async(
        phrases=level_phrases,
        synth_fn=_fail_second,
        poll_interval_s=0.005,
        wait_timeout_s=2.0,
    )
    assert t_err is not None and not t_err.is_alive()
    assert calls["n"] == 2
    assert tts2.is_cached(level_phrases[0])
    assert not tts2.is_cached(level_phrases[1])


def test_network_recovery_after_wifi_on_and_10s_reprobe_throttle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now = {"t": 100.0}
    net_ok = {"ok": False}
    probe_calls = {"n": 0}

    def _probe() -> bool:
        probe_calls["n"] += 1
        return net_ok["ok"]

    tracker = ConnectivityTracker(
        ttl_s=60.0,
        probe_fn=_probe,
        time_fn=lambda: now["t"],
        print_fn=lambda _m: None,
    )
    monkeypatch.setattr("jarvice.brain.llm.default_network", tracker)

    # 1. Mark offline at t=100; t=105 stays offline without probing; t=110 probes once (still offline) -> t=114 skipped
    tracker.mark_network_offline("dns")
    http_calls = {"n": 0}

    def _http_fn(url: str, **_kw):
        http_calls["n"] += 1
        return 200, json.dumps(
            {"candidates": [{"content": {"parts": [{"text": '{"type":"answer","text":"New Delhi."}'}]}}]}
        ).encode("utf-8")

    brain = LLMBrain(
        LLMConfig(provider="gemini", gemini_model="gemini-3.5-flash-lite"),
        http_fn=_http_fn,
        env_fn=lambda k, d=None: "AIzaFakeKey123456" if k == "GEMINI_API_KEY" else d,
        clock_fn=lambda: now["t"],
        logs_dir=tmp_path / "logs",
    )

    now["t"] = 105.0
    assert brain.ask("What is the capital of India?") is None
    assert probe_calls["n"] == 0
    assert http_calls["n"] == 0

    now["t"] = 110.0
    assert brain.ask("What is the capital of India?") is None
    assert probe_calls["n"] == 1
    assert http_calls["n"] == 0

    # Within 10s after failed probe: no second probe
    now["t"] = 115.0
    assert brain.ask("What is the capital of India?") is None
    assert probe_calls["n"] == 1
    assert http_calls["n"] == 0

    # 2. Turn Wi-Fi back ON via SettingsManager -> clears offline immediately, schedules background re-probes, next question calls LLM
    net_ok["ok"] = True
    backend = _FakeSettingsBackend()
    backend.wifi = "off"
    mgr = SettingsManager(
        backend=backend,
        network=tracker,
        wifi_reprobe_delays=(0.01, 0.02),
        sleep_fn=lambda _s: None,
    )
    res = mgr.execute("wifi", "on")
    assert res.success and backend.wifi == "on"
    assert tracker.is_tts_degraded() is False

    dec = brain.ask("What is the capital of India?")
    assert dec == LLMDecision(type="answer", text="New Delhi.")
    assert http_calls["n"] == 1
    time.sleep(0.05)
    assert probe_calls["n"] >= 2  # background re-probes ran


def test_parse_failure_logging_and_budgeted_retry(tmp_path: Path) -> None:
    logs_dir = tmp_path / "logs"
    secret = "AIzaTestSecretKeyDoNotLeak"

    assert parse_llm_decision_with_reason("plain text") == (LLMDecision(type="answer", text="plain text"), "")
    assert parse_llm_decision_with_reason("{bad json") == (None, "bad_json")
    assert parse_llm_decision_with_reason('{"type": "answer", "text": ""}') == (None, "missing_text")
    assert parse_llm_decision_with_reason('{"type": "other", "text": "x"}') == (None, "unknown_type")

    # 1. Retryable HTTP 200 bad_json logged once with reason+snippet and succeeds on retry
    now = {"t": 10.0}
    responses = [
        (200, json.dumps({"candidates": [{"content": {"parts": [{"text": "{bad json\nnext line"}]}}]}).encode()),
        (200, json.dumps({"candidates": [{"content": {"parts": [{"text": '{"type":"answer","text":"Retried ok."}'}]}}]}).encode()),
    ]
    calls = {"n": 0}

    def _http_retry(_url: str, **_kw):
        idx = calls["n"]
        calls["n"] += 1
        return responses[idx]

    brain = LLMBrain(
        LLMConfig(provider="gemini", gemini_model="gemini-3.5-flash-lite", timeout_s=6.0),
        http_fn=_http_retry,
        online_fn=lambda: True,
        env_fn=lambda k, d=None: secret if k == "GEMINI_API_KEY" else d,
        clock_fn=lambda: now["t"],
        logs_dir=logs_dir,
    )
    dec = brain.ask("Explain gravity briefly")
    assert dec == LLMDecision(type="answer", text="Retried ok.")
    assert calls["n"] == 2
    action_lines = [
        ln for ln in (logs_dir / "actions.log").read_text(encoding="utf-8").splitlines() if "parse_error" in ln
    ]
    assert len(action_lines) == 1
    assert "reason=bad_json" in action_lines[0]
    assert "snippet='{bad json next line'" in action_lines[0]
    assert secret not in (logs_dir / "actions.log").read_text(encoding="utf-8")

    # 2. Budget exhausted (< 1.5s remaining after first call): logs reason, never retries
    calls2 = {"n": 0}

    def _http_slow_bad(_url: str, **_kw):
        calls2["n"] += 1
        now["t"] += 5.0
        return 200, json.dumps({"candidates": [{"content": {"parts": [{"text": "{broken"}]}}]}).encode()

    brain2 = LLMBrain(
        LLMConfig(provider="gemini", gemini_model="gemini-3.5-flash-lite", timeout_s=6.0),
        http_fn=_http_slow_bad,
        online_fn=lambda: True,
        env_fn=lambda k, d=None: secret if k == "GEMINI_API_KEY" else d,
        clock_fn=lambda: now["t"],
        logs_dir=logs_dir,
    )
    assert brain2.ask("Will budget block retry?") is None
    assert calls2["n"] == 1
    action_lines2 = [
        ln for ln in (logs_dir / "actions.log").read_text(encoding="utf-8").splitlines() if "parse_error" in ln
    ]
    assert len(action_lines2) == 2
    assert "reason=bad_json" in action_lines2[1]

    # 3. Blocked & empty_candidate HTTP 200 logged with exact reasons, no retry
    calls3 = {"n": 0}

    def _http_blocked_or_empty(_url: str, **_kw):
        calls3["n"] += 1
        if calls3["n"] == 1:
            return 200, json.dumps({"candidates": [{"finishReason": "SAFETY"}]}).encode()
        return 200, json.dumps({"candidates": []}).encode()

    brain3 = LLMBrain(
        LLMConfig(provider="gemini", gemini_model="gemini-3.5-flash-lite", timeout_s=6.0),
        http_fn=_http_blocked_or_empty,
        online_fn=lambda: True,
        env_fn=lambda k, d=None: secret if k == "GEMINI_API_KEY" else d,
        logs_dir=logs_dir,
    )
    assert brain3.ask("Blocked one") is None
    assert brain3.ask("Empty one") is None
    assert calls3["n"] == 2
    all_actions = (logs_dir / "actions.log").read_text(encoding="utf-8")
    assert "reason=blocked" in all_actions
    assert "reason=empty_candidate" in all_actions


def test_restricted_commands_prompt_and_shutdown_wall(tmp_path: Path) -> None:
    prompt = build_system_prompt()
    assert "Restricted commands" in prompt
    for cmd in RESTRICTED_COMMAND_CATALOG:
        assert cmd in prompt

    power_cmds: list[list[str]] = []
    cfg = JarviceConfig(logs_dir=tmp_path / "logs", data_dir=tmp_path / "data")
    cfg.power.dry_run = False
    power = PowerManager(
        cfg=cfg.power,
        run_cmd_fn=lambda cmd, **_k: power_cmds.append(list(cmd)),
        lock_fn=lambda: power_cmds.append(["lock"]),
        sleep_fn=lambda *_a: None,
    )

    class _ShutdownLLM(LLMBrain):
        def __init__(self) -> None:
            super().__init__(LLMConfig(provider="gemini", gemini_model="gemini-3.5-flash-lite"))

        def active_provider(self):
            class _P:
                name = "gemini"
                model = "gemini-3.5-flash-lite"

                @staticmethod
                def is_available() -> bool:
                    return True

                @staticmethod
                def complete(_sys, _msgs, timeout_s: float) -> str:
                    return '{"type":"command","command":"shut down the computer"}'

            return _P()

    _, _, router = build_router(cfg, power_manager=power, llm_brain=_ShutdownLLM())
    res = router.handle("please shut down my computer")
    assert not res.success
    assert "please say it directly: 'shut down the computer'" in res.reply
    assert power_cmds == []


def test_tts_timeout_logs_one_line_on_console_and_traceback_in_file(tmp_path: Path) -> None:
    root_logger = logging.getLogger("jarvice")
    saved_handlers = list(root_logger.handlers)
    saved_level = root_logger.level
    console_buf = io.StringIO()
    try:
        for h in list(root_logger.handlers):
            root_logger.removeHandler(h)
        setup_logging(logs_dir=tmp_path / "logs", level=logging.INFO, file_logging=True)
        for h in root_logger.handlers:
            if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler):
                h.setStream(console_buf)

        tracker = ConnectivityTracker(ttl_s=60.0, probe_fn=lambda: True, print_fn=lambda _m: None)
        tts = TTSEngine(TTSConfig(connect_timeout_s=3.0, retry_timeout_s=3.5), network=tracker)

        def _raise_timeout(*_a, **_kw):
            raise TimeoutError("simulated timeout")

        tts._speak_streaming_online = _raise_timeout  # type: ignore[method-assign]
        tts.synthesize_offline = lambda _t: (np.zeros(240, dtype=np.float32), 22050)  # type: ignore[method-assign]
        tts._play_samples = lambda *_a, **_kw: 1.0  # type: ignore[method-assign]

        res = tts.speak("Testing console noise")
        assert res.backend == "pyttsx3"

        console_out = console_buf.getvalue()
        assert "Traceback" not in console_out
        assert "[tts] edge-tts timed out (TimeoutError) after 3.0s - retrying" in console_out
        assert "[tts] edge-tts retry failed (timed out: TimeoutError, probe online 1/3) - offline voice for this reply only" in console_out
        assert len(console_out.strip().splitlines()) == 2

        log_text = (tmp_path / "logs" / "jarvice.log").read_text(encoding="utf-8")
        assert "Traceback (most recent call last):" in log_text
        assert "TimeoutError: simulated timeout" in log_text
    finally:
        for h in list(root_logger.handlers):
            root_logger.removeHandler(h)
            try:
                h.close()
            except Exception:
                pass
        for h in saved_handlers:
            root_logger.addHandler(h)
        root_logger.setLevel(saved_level)


def test_real_setup_logging_hides_cached_exc_text_on_console_while_keeping_file_traceback(tmp_path: Path) -> None:
    root_logger = logging.getLogger("jarvice")
    saved_handlers = list(root_logger.handlers)
    saved_level = root_logger.level
    console_buf = io.StringIO()
    try:
        for h in list(root_logger.handlers):
            root_logger.removeHandler(h)
        setup_logging(logs_dir=tmp_path / "logs", level=logging.INFO, file_logging=True)
        for h in root_logger.handlers:
            if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler):
                h.setStream(console_buf)

        try:
            raise TimeoutError("real setup warning boom")
        except TimeoutError:
            logging.getLogger("jarvice.tts").warning("edge blip %s", "3s", exc_info=True)

        try:
            raise RuntimeError("hotkey exception boom")
        except RuntimeError:
            logging.getLogger("jarvice.hotkey").exception("hotkey handler failed")

        console_out = console_buf.getvalue()
        console_lines = [ln for ln in console_out.splitlines() if ln.strip()]
        assert len(console_lines) == 2
        assert "Traceback" not in console_out
        assert "edge blip 3s" in console_lines[0]
        assert "hotkey handler failed" in console_lines[1]

        log_text = (tmp_path / "logs" / "jarvice.log").read_text(encoding="utf-8")
        assert log_text.count("Traceback (most recent call last):") == 2
        assert "TimeoutError: real setup warning boom" in log_text
        assert "RuntimeError: hotkey exception boom" in log_text
    finally:
        for h in list(root_logger.handlers):
            root_logger.removeHandler(h)
            try:
                h.close()
            except Exception:
                pass
        for h in saved_handlers:
            root_logger.addHandler(h)
        root_logger.setLevel(saved_level)
