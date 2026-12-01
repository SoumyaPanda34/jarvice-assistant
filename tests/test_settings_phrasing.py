"""Regression tests for natural volume/brightness phrasing, degree steps, level memory, and website/window guards."""

from __future__ import annotations

from datetime import datetime, timedelta  # noqa: F401
from pathlib import Path

import numpy as np
import pytest

from jarvice.audio.stt import STTResult
from jarvice.brain.context import PendingInteraction
from jarvice.brain.llm import LLMAskResult, LLMBrain, LLMDecision
from jarvice.brain.session import run_voice_session, should_allow_window_llm
from jarvice.config import JarviceConfig, LLMConfig
from jarvice.main import build_router
from jarvice.net import ConnectivityTracker
from jarvice.tools.basics import open_website
from jarvice.tools.installer import InstallerManager
from jarvice.tools.power import PowerManager
from jarvice.tools.reminders import ReminderManager
from jarvice.tools.settings import SettingsManager
from tests.test_phase4 import _FakeSettingsBackend, _make_capture, _make_tts


def _build_env(tmp_path: Path, *, llm_brain=None):
    cfg = JarviceConfig(logs_dir=tmp_path / "logs", data_dir=tmp_path / "data")
    cfg.power.dry_run = True
    backend = _FakeSettingsBackend()
    settings_mgr = SettingsManager(backend=backend)
    rem_mgr = ReminderManager(
        data_dir=cfg.data_dir,
        notify_fn=lambda _t, _b: None,
        speak_fn=lambda _t: None,
        tone_fn=lambda: None,
    )
    tracker = ConnectivityTracker(ttl_s=60.0, probe_fn=lambda: True)
    inst_mgr = InstallerManager(
        search_fn=lambda _q: (0, "", ""),
        install_fn=lambda _p: (0, "", ""),
        network=tracker,
        on_complete=lambda _m: None,
        async_install=False,
    )
    power_mgr = PowerManager(
        cfg=cfg.power,
        run_cmd_fn=lambda *_a, **_kw: None,
        lock_fn=lambda: None,
        sleep_fn=lambda *_a: None,
    )
    _, _, router = build_router(
        cfg,
        power_manager=power_mgr,
        settings_manager=settings_mgr,
        reminder_manager=rem_mgr,
        installer_manager=inst_mgr,
        llm_brain=llm_brain,
    )
    return router, backend


@pytest.mark.parametrize(
    ("phrase", "expected"),
    [
        # Brightness absolute
        ("set it at 100% brightness", ("set_setting", "brightness", "set", 100)),
        ("100% brightness", ("set_setting", "brightness", "set", 100)),
        ("set brightness 100", ("set_setting", "brightness", "set", 100)),
        ("make the brightness 100 percent", ("set_setting", "brightness", "set", 100)),
        ("put the brightness on 70", ("set_setting", "brightness", "set", 70)),
        ("turn the brightness up to 100", ("set_setting", "brightness", "set", 100)),
        ("turn brightness down to 30", ("set_setting", "brightness", "set", 30)),
        ("change the brightness to 50%", ("set_setting", "brightness", "set", 50)),
        ("brightness 100 percent", ("set_setting", "brightness", "set", 100)),
        ("brightness at 100%", ("set_setting", "brightness", "set", 100)),
        ("set the screen to 40% brightness", ("set_setting", "brightness", "set", 40)),
        ("can you set it to 80 percent brightness", ("set_setting", "brightness", "set", 80)),
        ("make it 100% brightness", ("set_setting", "brightness", "set", 100)),
        ("Can you reduce the brightness to 60%?", ("set_setting", "brightness", "set", 60)),
        ("turn brightness to 150%", ("set_setting", "brightness", "set", 100)),
        ("full brightness", ("set_setting", "brightness", "set", 100)),
        ("max brightness", ("set_setting", "brightness", "set", 100)),
        # Volume absolute
        ("50% volume", ("set_setting", "volume", "set", 50)),
        ("set volume 40", ("set_setting", "volume", "set", 40)),
        ("put the volume on 50", ("set_setting", "volume", "set", 50)),
        ("turn the volume down to 20", ("set_setting", "volume", "set", 20)),
        ("volume to 35 percent", ("set_setting", "volume", "set", 35)),
        ("turn volume all the way up", ("set_setting", "volume", "set", 100)),
        ("turn brightness all the way down", ("set_setting", "brightness", "set", 0)),
        ("volume max", ("set_setting", "volume", "set", 100)),
        # Degree words & comparatives
        ("a little brighter", ("set_setting", "brightness", "up", 5)),
        ("slightly dimmer", ("set_setting", "brightness", "down", 5)),
        ("turn the brightness up a bit", ("set_setting", "brightness", "up", 5)),
        ("brightness up a little", ("set_setting", "brightness", "up", 5)),
        ("much brighter", ("set_setting", "brightness", "up", 20)),
        ("a lot dimmer", ("set_setting", "brightness", "down", 20)),
        ("increase brightness by 10 percent", ("set_setting", "brightness", "up", 10)),
        ("lower the volume a bit", ("set_setting", "volume", "down", 5)),
        ("volume down a little", ("set_setting", "volume", "down", 5)),
        ("a bit louder", ("set_setting", "volume", "up", 5)),
        ("little quieter", ("set_setting", "volume", "down", 5)),
        ("way louder", ("set_setting", "volume", "up", 20)),
        ("make it brighter", ("set_setting", "brightness", "up", -1)),
        ("brighter please", ("set_setting", "brightness", "up", -1)),
        ("even dimmer", ("set_setting", "brightness", "down", 5)),
    ],
)
def test_no_memory_level_matrix(tmp_path: Path, phrase: str, expected: tuple[str, str, str, int]) -> None:
    router, _ = _build_env(tmp_path)
    m = router.match(phrase)
    assert (m.intent, m.args.get("setting"), m.args.get("action"), m.args.get("value")) == expected


@pytest.mark.parametrize(
    "phrase",
    [
        "turn it up",
        "turn it down",
        "more",
        "higher",
        "lower",
        "set it to 100",
        "go to 90",
        "set brightness to 1000",
    ],
)
def test_no_memory_bare_followups_and_4digit_numbers_do_not_match(tmp_path: Path, phrase: str) -> None:
    router, _ = _build_env(tmp_path)
    assert router.match(phrase).intent == "unknown"


@pytest.mark.parametrize(
    ("phrase", "expected_intent", "expected_site"),
    [
        ("go to 90", "unknown", None),
        ("go to 3.5", "unknown", None),
        ("website 90", "unknown", None),
        ("go to youtube", "open_website", "youtube"),
        ("visit youtube", "open_website", "youtube"),
        ("go to github.com", "open_website", "github.com"),
        ("I want to visit Kolkata, which places should I must go?", "unknown", None),
        ("I want to visit Kolkata, where should I go first?", "unknown", None),
        ("visit Kolkata", "unknown", None),
        ("go to the market tomorrow", "unknown", None),
        ("open website kolkata tourism", "open_website", "kolkata tourism"),
    ],
)
def test_website_visit_and_go_to_guard(
    tmp_path: Path,
    phrase: str,
    expected_intent: str,
    expected_site: str | None,
) -> None:
    router, _ = _build_env(tmp_path)
    m = router.match(phrase)
    assert m.intent == expected_intent
    assert m.args.get("site") == expected_site
    assert router.match("open website 90").intent != "open_website"


def test_open_website_tool_rejects_multiword_sentences_without_dot() -> None:
    opened: list[str] = []
    tracker = ConnectivityTracker(ttl_s=60.0, probe_fn=lambda: True)

    bad = open_website("kolkata which places should i go", network=tracker, open_fn=opened.append)
    assert not bad.success
    assert bad.reply == "I couldn't tell which website that is."
    assert opened == []

    good_two = open_website("kolkata tourism", network=tracker, open_fn=opened.append)
    assert good_two.success
    assert opened == ["https://kolkatatourism.com"]

    good_alias = open_website("youtube", network=tracker, open_fn=opened.append)
    assert good_alias.success
    assert opened[-1] == "https://www.youtube.com"


def test_should_allow_window_llm_question_mark_rule() -> None:
    assert should_allow_window_llm("I want to visit Kolkata, which places should I must go?") is True
    assert should_allow_window_llm("you think so?") is True
    assert should_allow_window_llm("hello?") is False
    assert should_allow_window_llm("yeah that was crazy") is False


def test_memory_scenario_1_brightness_thread(tmp_path: Path) -> None:
    router, backend = _build_env(tmp_path)
    assert backend.brightness == 80

    router.handle("reduce the brightness to 60%", allow_llm=False)
    assert backend.brightness == 60
    assert router.context.last_level_setting == "brightness"

    router.handle("set it at 100% brightness", allow_llm=False)
    assert backend.brightness == 100

    router.handle("make it 80", allow_llm=False)
    assert backend.brightness == 80

    router.handle("a bit more", allow_llm=False)
    assert backend.brightness == 85

    router.handle("turn it down", allow_llm=False)
    assert backend.brightness == 75

    router.handle("even dimmer", allow_llm=False)
    assert backend.brightness == 70

    router.handle("go to 90", allow_llm=False)
    assert backend.brightness == 90


def test_memory_scenario_2_volume_thread(tmp_path: Path) -> None:
    router, backend = _build_env(tmp_path)
    router.handle("set volume to 50", allow_llm=False)
    assert backend.volume == 50

    router.handle("louder", allow_llm=False)
    assert backend.volume == 60

    router.handle("turn it up a bit", allow_llm=False)
    assert backend.volume == 65

    router.handle("make it 30", allow_llm=False)
    assert backend.volume == 30


def test_memory_scenario_3_switch_from_brightness_to_volume(tmp_path: Path) -> None:
    router, backend = _build_env(tmp_path)
    router.handle("set brightness to 60", allow_llm=False)
    router.handle("set volume to 40", allow_llm=False)
    router.handle("turn it down", allow_llm=False)
    assert backend.volume == 30
    assert backend.brightness == 60


def test_memory_scenario_4_non_level_turn_clears_memory(tmp_path: Path) -> None:
    router, backend = _build_env(tmp_path)
    router.handle("set brightness to 60", allow_llm=False)
    assert router.context.last_level_setting == "brightness"

    router.handle("what time is it", allow_llm=False)
    assert router.context.last_level_setting is None

    res = router.handle("turn it up", allow_llm=False)
    assert res.is_unmatched
    assert backend.brightness == 60


def test_memory_scenario_5_no_memory_rejects_bare_followups(tmp_path: Path) -> None:
    router, backend = _build_env(tmp_path)
    for phrase in ("turn it up", "go to 90", "more"):
        res = router.handle(phrase, allow_llm=False)
        assert res.is_unmatched
    assert backend.brightness == 80
    assert backend.volume == 25


def test_pending_and_reset_guard_level_memory(tmp_path: Path) -> None:
    router, _ = _build_env(tmp_path)
    router.handle("set brightness to 60", allow_llm=False)
    assert router.context.last_level_setting == "brightness"

    router.context.attach_followup(
        PendingInteraction(kind="confirm", tool_name="power_action", partial_args={"action": "sleep"})
    )
    assert router.match("turn it up").intent == "unknown"

    router.context.clear_pending()
    router.context.reset_conversation()
    assert router.context.last_level_setting is None
    assert router.match("turn it up").intent == "unknown"


def test_level_chains_update_memory_in_step_order(tmp_path: Path) -> None:
    router, backend = _build_env(tmp_path)
    res = router.handle("set brightness 100 and 50% volume", allow_llm=False)
    assert res.success
    assert backend.brightness == 100
    assert backend.volume == 50
    assert router.context.last_level_setting == "volume"

    router.handle("turn it down", allow_llm=False)
    assert backend.volume == 40
    assert backend.brightness == 100

    router.handle("set brightness to 60 and what time is it", allow_llm=False)
    assert backend.brightness == 60
    assert router.context.last_level_setting is None


def test_voice_session_replay_user_log_and_window_question(tmp_path: Path) -> None:
    class _FakeLLM(LLMBrain):
        def __init__(self) -> None:
            super().__init__(LLMConfig(provider="gemini", gemini_model="gemini-3.5-flash-lite"))
            self.seen: list[str] = []

        def ask(self, user_text: str, history):
            self.seen.append(user_text)
            decision = LLMDecision(type="answer", text="Try Victoria Memorial and Howrah Bridge.")
            self.last_call = LLMAskResult(
                decision=decision,
                provider="gemini",
                model="gemini-3.5-flash-lite",
                ms=12.0,
                status_type="answer",
            )
            return decision

    llm = _FakeLLM()
    router, backend = _build_env(tmp_path, llm_brain=llm)

    turns = [
        "Can you reduce the brightness to 60%?",
        "set it at 100% brightness",
        "100% brightness",
        "brightness at 100%",
        "I want to visit Kolkata, which places should I must go?",
    ]
    idx = {"i": 0}
    spoken: list[str] = []

    def _listen(*_a, **_kw):
        if idx["i"] >= len(turns):
            return None
        return _make_capture()

    def _transcribe(_c):
        text = turns[idx["i"]]
        idx["i"] += 1
        return STTResult(text=text, language="en", elapsed_s=0.05, audio_duration_s=0.2)

    run_voice_session(
        router=router,
        listen_fn=_listen,
        transcribe_fn=_transcribe,
        speak_fn=lambda r: spoken.append(r) or _make_tts(),
        sleep_fn=lambda _d: None,
        status_fn=lambda _s: None,
        conversation_max_turns=10,
    )
    assert backend.brightness == 100
    assert spoken[:4] == [
        "Brightness is at 60 percent, boss!",
        "Brightness is at 100 percent.",
        "Brightness is at 100 percent.",
        "Brightness is at 100 percent.",
    ]
    assert "Victoria Memorial" in spoken[4]
    assert llm.seen == ["I want to visit Kolkata, which places should I must go?"]
