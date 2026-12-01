"""Unit tests for Phase 2 intent router, boss-once policy, action guard, and multi-turn flows."""

from __future__ import annotations

import re
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from jarvice.brain.context import (
    ConversationContext,
    FAREWELL_BYE_POOL_BOSS,
    FAREWELL_BYE_POOL_NOBOSS,
    FAREWELL_GENERAL_POOL_BOSS,
    FAREWELL_GENERAL_POOL_NOBOSS,
    FAREWELL_SLEEP_POOL_BOSS,
    FAREWELL_SLEEP_POOL_NOBOSS,
    NonRepeatingPicker,
    WAKE_ACK_POOL,
    format_boss_reply,
    strip_boss_address,
)
from jarvice.brain.intents import IntentRouter, normalize_text, strip_wake_prefix
from jarvice.brain.registry import ToolRegistry
from jarvice.tools.basics import register_basic_tools

_STRAY_PUNCT_RE = re.compile(r"[.,!?],")


def _make_router(tmp_path: Path) -> IntentRouter:
    registry = ToolRegistry(logs_dir=tmp_path / "logs")
    register_basic_tools(registry, screenshots_dir=tmp_path / "shots")
    return IntentRouter(registry=registry, context=ConversationContext(), user_title="boss!")


def test_strip_wake_prefix_and_normalization() -> None:
    assert strip_wake_prefix("Hey Jarvis, what time is it?") == "what time is it?"
    assert strip_wake_prefix("Jarvice, check the battery") == "check the battery"
    assert strip_wake_prefix("Okay Jarvis open github.com") == "open github.com"

    assert normalize_text("What's the time?") == "what is the time"
    assert normalize_text("What\u2019s the time?") == "what is the time"
    assert normalize_text("Hey Jarvis, what\u2019s today\u2019s date?!") == "what is today date"
    assert normalize_text("Can you close WhatsApp?") == "close whatsapp"
    assert normalize_text("Could you please check the weather?") == "check the weather"


def test_natural_boss_phrasing_and_strip_boss_address() -> None:
    samples = [
        format_boss_reply("It's 2:40 AM.", "boss!", include_boss=True),
        format_boss_reply("Which city should I check?", "boss!", include_boss=True),
        format_boss_reply("All systems nominal", "boss!", include_boss=True),
    ]
    for reply in samples:
        assert "boss" in reply.lower()
        assert not _STRAY_PUNCT_RE.search(reply), f"Stray punctuation found in: {reply!r}"

    assert strip_boss_address("Battery is at 100 percent and plugged in, boss!") == (
        "Battery is at 100 percent and plugged in."
    )
    assert strip_boss_address("Opening YouTube, boss!") == "Opening YouTube."
    assert strip_boss_address("Which website, boss?") == "Which website?"
    assert strip_boss_address("Sorry boss, say that again?") == "Sorry, say that again?"


def test_boss_only_once_per_conversation_except_errors(tmp_path: Path) -> None:
    router = _make_router(tmp_path)

    r1 = router.handle("What's the time?")
    assert "boss" in r1.reply.lower()

    r2 = router.handle("What's the date?")
    assert "boss" not in r2.reply.lower()

    # Errors keep 'boss' even after first turn
    with patch("jarvice.tools.basics.psutil.sensors_battery", return_value=None):
        err = router.handle("Battery percentage")
        assert not err.success
        assert "boss" in err.reply.lower()

    # Subsequent normal turn still omits 'boss'
    r3 = router.handle("Website")
    assert r3.reply == "Which website?"
    assert "boss" not in r3.reply.lower()

    # Resetting conversation (return to idle) restores 'boss' for next wake
    router.context.reset_conversation()
    r_new = router.handle("What's the time?")
    assert "boss" in r_new.reply.lower()


@pytest.mark.parametrize(
    "bye_phrase",
    [
        "thanks",
        "thank you",
        "Thank you, Jarvice.",
        "Thanks Jarvis",
        "thank you so much",
        "ok bye Jarvice",
        "that's all for now",
        "that's all",
        "that's it",
        "goodbye",
        "bye",
        "stop listening",
        "go to sleep",
    ],
)
def test_end_conversation_phrases_do_not_trigger_sleep_and_speak_pool_reply(tmp_path: Path, bye_phrase: str) -> None:
    router = _make_router(tmp_path)
    lowered = bye_phrase.lower()

    # As first reply in conversation -> boss-capable farewell pool
    res1 = router.handle(bye_phrase)
    assert res1.end_conversation
    assert not res1.should_exit
    if "go to sleep" in lowered:
        assert res1.reply in FAREWELL_SLEEP_POOL_BOSS
    elif "bye" in lowered:
        assert res1.reply in FAREWELL_BYE_POOL_BOSS
    else:
        assert res1.reply in FAREWELL_GENERAL_POOL_BOSS

    # After another turn in a conversation -> no-boss farewell pool
    router.context.reset_conversation()
    router.handle("What's the time?")
    res2 = router.handle(bye_phrase)
    assert res2.end_conversation
    assert not res2.should_exit
    if "go to sleep" in lowered:
        assert res2.reply in FAREWELL_SLEEP_POOL_NOBOSS
    elif "bye" in lowered:
        assert res2.reply in FAREWELL_BYE_POOL_NOBOSS
    else:
        assert res2.reply in FAREWELL_GENERAL_POOL_NOBOSS


def test_farewell_whole_word_boundaries_and_non_repeating_picker(tmp_path: Path) -> None:
    router = _make_router(tmp_path)
    for non_farewell in ("a thankless job", "byproduct of sound"):
        router.context.reset_conversation()
        res = router.handle(non_farewell)
        assert not res.end_conversation
        assert res.is_unmatched

    picker = NonRepeatingPicker()
    prev = None
    for _ in range(25):
        pick = picker.pick("ack", WAKE_ACK_POOL)
        assert pick in WAKE_ACK_POOL
        assert pick != prev
        prev = pick


def test_natural_time_date_battery_phrasings(tmp_path: Path) -> None:
    router = _make_router(tmp_path)

    for phrase in (
        "What's the time?",
        "What\u2019s the time?",
        "whats the time",
        "Hey Jarvis, what time is it?",
        "Can you tell me the time?",
    ):
        router.context.reset_conversation()
        res = router.handle(phrase)
        assert res.success, f"Failed on {phrase!r}: {res.reply}"
        assert "boss!" in res.reply

    for phrase in (
        "What's the date?",
        "What\u2019s the date today?",
        "what day is it",
        "Could you tell me the date?",
    ):
        router.context.reset_conversation()
        res = router.handle(phrase)
        assert res.success, f"Failed on {phrase!r}: {res.reply}"
        assert "boss!" in res.reply

    with patch("jarvice.tools.basics.psutil.sensors_battery") as mock_bat:
        mock_bat.return_value = type("Bat", (), {"percent": 82.0, "power_plugged": True})()
        for phrase in ("battery percentage", "how much battery", "battery level"):
            router.context.reset_conversation()
            res = router.handle(phrase)
            assert res.success, f"Failed on {phrase!r}: {res.reply}"
            assert "82 percent" in res.reply


def test_false_match_regressions_and_action_verb_guard(tmp_path: Path) -> None:
    """Verify exact reported regressions and action-verb safety guard."""
    router = _make_router(tmp_path)

    whatsapp_res = router.handle("Can you close WhatsApp?")
    assert "nominal" not in whatsapp_res.reply.lower()
    assert "whatsapp" in whatsapp_res.reply.lower()

    router.context.reset_conversation()
    cpu_res = router.handle("What is the CPU, is it?")
    assert not cpu_res.success
    assert cpu_res.is_unmatched
    assert cpu_res.reply == "Sorry boss, say that again?"

    for phrase in ("Please turn on the warp drive", "Can you set the mood", "Could you open"):
        router.context.reset_conversation()
        res = router.handle(phrase)
        assert not res.success
        assert res.is_unmatched
        assert res.reply == "Sorry boss, say that again?"


def test_website_single_word_triggers_followup_and_friendly_names(tmp_path: Path) -> None:
    router = _make_router(tmp_path)

    first = router.handle("website")
    assert first.reply == "Which website, boss?"
    assert router.context.get_active_pending() is not None

    with patch("jarvice.tools.basics.webbrowser.open") as mock_browser:
        second = router.handle("github")
        assert second.reply == "Opening GitHub."
        assert router.context.get_active_pending() is None
        mock_browser.assert_called_once_with("https://github.com")

    with patch("jarvice.tools.basics.webbrowser.open"):
        yt = router.handle("open YouTube")
        assert yt.reply == "Opening YouTube."
        ex = router.handle("open www.example.com")
        assert ex.reply == "Opening example.com."


@pytest.mark.parametrize(
    "phrase,expected_intent,expected_args",
    [
        ("reduce the brightness to 60%", "set_setting", {"setting": "brightness", "action": "set", "value": 60}),
        ("Can you decrease the brightness?", "set_setting", {"setting": "brightness", "action": "down", "value": -1}),
        ("brightness to 50", "set_setting", {"setting": "brightness", "action": "set", "value": 50}),
        ("make it brighter", "set_setting", {"setting": "brightness", "action": "up", "value": -1}),
        ("make it dimmer", "set_setting", {"setting": "brightness", "action": "down", "value": -1}),
        ("turn volume up", "set_setting", {"setting": "volume", "action": "up", "value": -1}),
        ("mute", "set_setting", {"setting": "volume", "action": "mute"}),
        ("set volume to 30", "set_setting", {"setting": "volume", "action": "set", "value": 30}),
        ("turn on Wi-Fi", "set_setting", {"setting": "wifi", "action": "on"}),
        ("disable bluetooth", "set_setting", {"setting": "bluetooth", "action": "off"}),
        ("turn on mobile hotspot", "set_setting", {"setting": "hotspot", "action": "on"}),
        ("enable battery saver", "set_setting", {"setting": "battery_saver", "action": "on"}),
        ("turn on power saving mode", "set_setting", {"setting": "battery_saver", "action": "on"}),
        ("turn airplane mode on", "set_setting", {"setting": "airplane", "action": "on"}),
        ("install VLC", "install_app", {"name": "VLC"}),
        ("download and install Spotify", "install_app", {"name": "Spotify"}),
    ],
)
def test_phase4_settings_and_installer_matching(
    tmp_path: Path, phrase: str, expected_intent: str, expected_args: dict[str, object]
) -> None:
    router = _make_router(tmp_path)
    match = router.match(phrase)
    assert match.intent == expected_intent
    assert match.args == expected_args

    # Unknown settings phrases must fall through cleanly instead of returning legacy "comes in Phase 4"
    unk = router.handle("He's the brightness.")
    assert unk.is_unmatched
    assert unk.reply == "Sorry boss, say that again?"
    assert "Phase 4" not in unk.reply


def test_unmatched_transcript_logged_with_timestamp(tmp_path: Path) -> None:
    bang_logs = tmp_path / "boss!" / "logs"
    registry = ToolRegistry(logs_dir=bang_logs)
    router = IntentRouter(registry=registry, context=ConversationContext(), user_title="boss!")

    res = router.handle("blargle flargle zzz")
    assert res.is_unmatched

    unmatched_file = bang_logs / "unmatched.log"
    assert unmatched_file.exists()
    content = unmatched_file.read_text(encoding="utf-8")
    assert "blargle flargle zzz" in content
    assert "|" in content


def test_strict_fuzzy_matching_requires_high_score_and_keyword(tmp_path: Path) -> None:
    router = _make_router(tmp_path)

    assert router.handle("wat is the time").success
    router.context.reset_conversation()
    assert router.handle("web serch").reply == "What should I search for, boss?"
    router.context.reset_conversation()
    with patch("jarvice.tools.basics.psutil.sensors_battery") as mock_bat:
        mock_bat.return_value = type("Bat", (), {"percent": 65.0, "power_plugged": False})()
        assert "65 percent" in router.handle("batry percentage").reply

    router.context.reset_conversation()
    assert router.handle("what is the GPU is it").reply == "Sorry boss, say that again?"


def test_multiturn_web_search_followup(tmp_path: Path) -> None:
    router = _make_router(tmp_path)

    with patch("jarvice.tools.basics.webbrowser.open") as mock_browser:
        first = router.handle("Hey Jarvis, search the web")
        assert first.reply == "What should I search for, boss?"
        assert router.context.get_active_pending() is not None

        second = router.handle("for Python 3.12 features")
        assert second.reply == "Searching the web for Python 3.12 features."
        assert router.context.get_active_pending() is None
        mock_browser.assert_called_once()
        assert "Python+3.12+features" in mock_browser.call_args.args[0]


def test_multiturn_weather_and_cancel(tmp_path: Path) -> None:
    router = _make_router(tmp_path)

    first = router.handle("check weather for a city")
    assert "Which city" in first.reply
    assert router.context.get_active_pending() is not None

    with patch(
        "jarvice.tools.basics._http_get_json",
        side_effect=[
            {"results": [{"name": "London", "latitude": 51.5, "longitude": -0.12}]},
            {"current": {"temperature_2m": 11.4, "weather_code": 2}},
        ],
    ):
        second = router.handle("in London")
        assert "11 degrees Celsius" in second.reply
        assert "London" in second.reply
        assert "boss" not in second.reply.lower()
        assert router.context.get_active_pending() is None

    router.handle("open a website")
    assert router.context.get_active_pending() is not None
    cancelled = router.handle("never mind")
    assert cancelled.reply == "Cancelled."
    assert cancelled.end_conversation
    assert router.context.get_active_pending() is None


def test_pending_followup_expires(tmp_path: Path) -> None:
    router = _make_router(tmp_path)
    router.context.set_pending("slot_fill", "web_search", missing_param="query", ttl_s=0.01)
    time.sleep(0.03)
    assert router.context.get_active_pending() is None


def test_unmatched_command_short_reply_and_app_routing(tmp_path: Path) -> None:
    router = _make_router(tmp_path)

    match = router.match("open Spotify")
    assert match.intent == "open_app"
    assert match.args == {"name": "Spotify"}

    router.context.reset_conversation()
    unknown_res = router.handle("blargle flargle zzz")
    assert not unknown_res.success
    assert unknown_res.reply == "Sorry boss, say that again?"

    router.context.reset_conversation()
    help_res = router.handle("what can you do")
    assert help_res.success
    assert "Hey Jarvis" in help_res.reply
