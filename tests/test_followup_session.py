"""Unit tests for Siri-style conversation window, boss-once policy, junk filter, and follow-ups."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from jarvice.audio.capture import CaptureResult
from jarvice.audio.stt import STTResult
from jarvice.audio.tts import TTSResult
from jarvice.brain.context import (
    ConversationContext,
    FAREWELL_BYE_POOL_NOBOSS,
    FAREWELL_GENERAL_POOL_NOBOSS,
    FAREWELL_SLEEP_POOL_NOBOSS,
    FIRST_TIMEOUT_POOL_BOSS,
    PendingInteraction,
)
from jarvice.brain.intents import IntentRouter
from jarvice.brain.registry import ToolRegistry, ToolResult, ToolSpec
from jarvice.brain.session import run_voice_session
from jarvice.tools.basics import register_basic_tools


def _make_capture() -> CaptureResult:
    """Create a real slotted CaptureResult instance."""
    return CaptureResult(
        audio=np.zeros(1600, dtype=np.float32),
        sample_rate=16000,
        duration_s=0.1,
        peak_rms=0.05,
        vad_stopped_at=10.0,
        last_speech_at=9.20,
    )


def _make_tts_result() -> TTSResult:
    return TTSResult(backend="pyttsx3", synth_s=0.1, playback_started_at=10.5, total_s=0.5)


def _make_router(tmp_path: Path) -> tuple[ToolRegistry, IntentRouter]:
    registry = ToolRegistry(logs_dir=tmp_path / "logs")
    register_basic_tools(registry, screenshots_dir=tmp_path / "shots")
    router = IntentRouter(registry=registry, context=ConversationContext(), user_title="boss!")
    return registry, router


def test_boss_only_in_first_reply_and_conversation_window_repeats_then_silent_timeout(tmp_path: Path) -> None:
    """Verify 'boss' appears only in reply 1, window repeats automatically, and 10s silence ends silently."""
    _, router = _make_router(tmp_path)
    events: list[str] = []
    statuses: list[str] = []
    silences: list[float] = []
    captures = iter([_make_capture(), _make_capture(), _make_capture(), None])
    utterances = iter(["What's the time?", "Battery percentage", "What's the date?"])

    def listen(timeout_s: float, silence_duration_s: float = 0.80) -> CaptureResult | None:
        silences.append(silence_duration_s)
        events.append(f"listen:{timeout_s}")
        return next(captures)

    def transcribe(_cap: CaptureResult) -> STTResult:
        return STTResult(text=next(utterances), language="en", elapsed_s=0.3, audio_duration_s=0.1)

    def speak(reply: str) -> TTSResult:
        events.append(f"speak:{reply}")
        return _make_tts_result()

    with patch("jarvice.tools.basics.psutil.sensors_battery") as mock_bat:
        mock_bat.return_value = type("Bat", (), {"percent": 100.0, "power_plugged": True})()
        outcome = run_voice_session(
            router,
            listen,
            transcribe,
            speak,
            sleep_fn=lambda dt: events.append(f"sleep:{dt}"),
            status_fn=statuses.append,
        )

    assert outcome.turns == 3
    assert outcome.timed_out
    spoken = [e.split(":", 1)[1] for e in events if e.startswith("speak:")]
    assert len(spoken) == 3  # Silent timeout -> NO "No problem" spoken
    assert "boss" in spoken[0].lower()
    assert "boss" not in spoken[1].lower()
    assert "boss" not in spoken[2].lower()
    assert spoken[1] == "Battery is at 100 percent and plugged in."
    assert silences == [0.80, 0.80, 0.80, 0.80]
    assert statuses == ["[Listening... 10s]", "[Listening... 10s]", "[Listening... 10s]"]


def test_conversation_window_disabled_closes_immediately(tmp_path: Path) -> None:
    _, router = _make_router(tmp_path)
    events: list[str] = []

    outcome = run_voice_session(
        router,
        listen_fn=lambda t, **_kw: events.append(f"listen:{t}") or _make_capture(),
        transcribe_fn=lambda _c: STTResult(text="What's the time?", language="en", elapsed_s=0.2, audio_duration_s=0.1),
        speak_fn=lambda r: events.append(f"speak:{r}") or _make_tts_result(),
        sleep_fn=lambda d: events.append(f"sleep:{d}"),
        conversation_window_enabled=False,
    )

    assert outcome.turns == 1
    assert len([e for e in events if e.startswith("listen:")]) == 1


@pytest.mark.parametrize(
    "end_phrase",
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
def test_thanks_and_goodbye_end_conversation_immediately(tmp_path: Path, end_phrase: str) -> None:
    _, router = _make_router(tmp_path)
    utterances = iter(["What's the time?", end_phrase])
    spoken: list[str] = []

    outcome = run_voice_session(
        router,
        listen_fn=lambda _t, **_kw: _make_capture(),
        transcribe_fn=lambda _c: STTResult(text=next(utterances), language="en", elapsed_s=0.2, audio_duration_s=0.1),
        speak_fn=lambda r: spoken.append(r) or _make_tts_result(),
        sleep_fn=lambda _d: None,
        status_fn=lambda _s: None,
    )

    assert outcome.turns == 2
    assert not outcome.should_exit
    assert len(spoken) == 2
    assert "boss" in spoken[0].lower()
    lowered = end_phrase.lower()
    if "go to sleep" in lowered:
        assert spoken[1] in FAREWELL_SLEEP_POOL_NOBOSS
    elif "bye" in lowered:
        assert spoken[1] in FAREWELL_BYE_POOL_NOBOSS
    else:
        assert spoken[1] in FAREWELL_GENERAL_POOL_NOBOSS


def test_first_command_silent_timeout_speaks_from_pool(tmp_path: Path) -> None:
    _, router = _make_router(tmp_path)
    spoken: list[str] = []

    outcome = run_voice_session(
        router,
        listen_fn=lambda _t, **_kw: None,
        transcribe_fn=lambda _c: STTResult(text="", language="en", elapsed_s=0.0, audio_duration_s=0.0),
        speak_fn=lambda r: spoken.append(r) or _make_tts_result(),
        sleep_fn=lambda _d: None,
        speak_on_first_timeout=True,
        status_fn=lambda _s: None,
    )

    assert outcome.timed_out
    assert outcome.turns == 0
    assert len(spoken) == 1
    assert spoken[0] in FIRST_TIMEOUT_POOL_BOSS
    assert not router.context.addressed_boss  # Silent timeout line never marks boss-addressed


def test_max_turns_safety_cap_stops_window(tmp_path: Path) -> None:
    _, router = _make_router(tmp_path)
    spoken: list[str] = []

    outcome = run_voice_session(
        router,
        listen_fn=lambda _t, **_kw: _make_capture(),
        transcribe_fn=lambda _c: STTResult(text="What's the time?", language="en", elapsed_s=0.1, audio_duration_s=0.1),
        speak_fn=lambda r: spoken.append(r) or _make_tts_result(),
        sleep_fn=lambda _d: None,
        conversation_max_turns=3,
        status_fn=lambda _s: None,
    )

    assert outcome.turns == 3
    assert len(spoken) == 3
    assert "boss" in spoken[0].lower()
    assert all("boss" not in s.lower() for s in spoken[1:])


def test_window_ignores_junk_transcripts_without_web_search(tmp_path: Path) -> None:
    """Short fragments (<2 chars) or filler noise ('uh', 'hmm', 'oh no') are treated as silence."""
    _, router = _make_router(tmp_path)
    captures = iter([_make_capture(), _make_capture(), _make_capture(), _make_capture(), _make_capture(), None])
    utterances = iter(["What's the time?", "a", "uh", "hmm", "oh no"])
    spoken: list[str] = []

    with patch("jarvice.tools.basics.webbrowser.open") as mock_browser:
        outcome = run_voice_session(
            router,
            listen_fn=lambda _t, **_kw: next(captures),
            transcribe_fn=lambda _c: STTResult(text=next(utterances), language="en", elapsed_s=0.1, audio_duration_s=0.1),
            speak_fn=lambda r: spoken.append(r) or _make_tts_result(),
            sleep_fn=lambda _d: None,
            status_fn=lambda _s: None,
        )

    assert outcome.turns == 1
    assert len(spoken) == 1
    assert not mock_browser.called


def test_window_unmatched_allows_two_reasks_then_no_problem_and_resets_on_match(tmp_path: Path) -> None:
    """Verify up to 2 consecutive re-asks, 'No problem.' when exhausted/silent, and reset on match."""
    # 1. Exhaust 2 re-asks -> 3rd unmatched plays "No problem." (no "boss") and ends
    _, router1 = _make_router(tmp_path)
    listen_timeouts1: list[float] = []
    utterances1 = iter(["What's the time?", "nonsense one", "nonsense two", "nonsense three"])
    spoken1: list[str] = []

    with patch("jarvice.tools.basics.webbrowser.open") as mock_browser:
        outcome1 = run_voice_session(
            router1,
            listen_fn=lambda t, **_kw: listen_timeouts1.append(t) or _make_capture(),
            transcribe_fn=lambda _c: STTResult(text=next(utterances1), language="en", elapsed_s=0.1, audio_duration_s=0.1),
            speak_fn=lambda r: spoken1.append(r) or _make_tts_result(),
            sleep_fn=lambda _d: None,
            window_max_reasks=2,
            status_fn=lambda _s: None,
        )

    assert not mock_browser.called
    assert spoken1 == [
        spoken1[0],  # time reply with boss
        "Sorry, say that again?",
        "Sorry, say that again?",
        "No problem.",
    ]
    assert "boss" in spoken1[0].lower()
    assert listen_timeouts1 == [7.0, 10.0, 10.0, 10.0]
    assert outcome1.turns == 4

    # 2. Silent after a re-ask -> speaks "No problem." (no "boss")
    _, router2 = _make_router(tmp_path)
    captures2 = iter([_make_capture(), _make_capture(), None])
    utterances2 = iter(["What's the time?", "nonsense one"])
    spoken2: list[str] = []
    outcome2 = run_voice_session(
        router2,
        listen_fn=lambda _t, **_kw: next(captures2),
        transcribe_fn=lambda _c: STTResult(text=next(utterances2), language="en", elapsed_s=0.1, audio_duration_s=0.1),
        speak_fn=lambda r: spoken2.append(r) or _make_tts_result(),
        sleep_fn=lambda _d: None,
        window_max_reasks=2,
        status_fn=lambda _s: None,
    )
    assert outcome2.timed_out
    assert spoken2[1:] == ["Sorry, say that again?", "No problem."]

    # 3. Matched command resets re-ask counter back to 0 so 2 more re-asks are allowed later
    _, router3 = _make_router(tmp_path)
    utterances3 = iter(
        [
            "What's the time?",
            "bad one",
            "bad two",
            "What's the date?",  # match resets counter!
            "bad three",
            "bad four",
            "bad five",
        ]
    )
    spoken3: list[str] = []
    run_voice_session(
        router3,
        listen_fn=lambda _t, **_kw: _make_capture(),
        transcribe_fn=lambda _c: STTResult(text=next(utterances3), language="en", elapsed_s=0.1, audio_duration_s=0.1),
        speak_fn=lambda r: spoken3.append(r) or _make_tts_result(),
        sleep_fn=lambda _d: None,
        window_max_reasks=2,
        status_fn=lambda _s: None,
    )
    assert spoken3[1:3] == ["Sorry, say that again?", "Sorry, say that again?"]
    assert "boss" not in spoken3[3].lower()  # date reply
    assert spoken3[4:] == ["Sorry, say that again?", "Sorry, say that again?", "No problem."]


def test_hes_the_brightness_falls_through_while_decrease_brightness_executes_never_silently(tmp_path: Path) -> None:
    """Unknown 'He's the brightness.' falls through to 'Sorry, say that again?' and real brightness works."""
    registry, router = _make_router(tmp_path)
    registry.register(
        ToolSpec(
            name="set_setting",
            description="Fake setting handler",
            handler=lambda setting, action, value=-1, value_str="", confirmed=False: ToolResult(
                reply="Brightness is at 70 percent."
            ),
            param_types={"setting": str, "action": str, "value": int, "value_str": str, "confirmed": bool},
            required=("setting", "action"),
        )
    )
    captures = iter([_make_capture(), _make_capture(), None])
    utterances = iter(["He's the brightness.", "Can you decrease the brightness?"])
    spoken: list[str] = []

    outcome = run_voice_session(
        router,
        listen_fn=lambda _t, **_kw: next(captures),
        transcribe_fn=lambda _c: STTResult(text=next(utterances), language="en", elapsed_s=0.1, audio_duration_s=0.1),
        speak_fn=lambda r: spoken.append(r) or _make_tts_result(),
        sleep_fn=lambda _d: None,
        status_fn=lambda _s: None,
    )

    assert outcome.turns == 2
    assert len(spoken) == 2
    assert spoken[0] == "Sorry boss, say that again?"
    assert spoken[1] == "Brightness is at 70 percent."
    assert all("Phase 4" not in s for s in spoken)


def test_decrease_and_increase_brightness_and_phase4_tools_via_session(tmp_path: Path) -> None:
    """Verify first-command and conversation-window paths execute real Phase 4 intents cleanly without legacy stubs."""
    registry, router = _make_router(tmp_path)
    registry.register(
        ToolSpec(
            name="set_setting",
            description="Fake setting handler",
            handler=lambda setting, action, value=-1, value_str="", confirmed=False: ToolResult(
                reply=f"{setting}:{action}:{value}"
            ),
            param_types={"setting": str, "action": str, "value": int, "value_str": str, "confirmed": bool},
            required=("setting", "action"),
        )
    )
    registry.register(
        ToolSpec(
            name="install_app",
            description="Fake installer handler",
            handler=lambda name="", confirmed=False: ToolResult(reply=f"install:{name}"),
            param_types={"name": str, "confirmed": bool},
            required=(),
        )
    )
    utterances = iter(
        [
            "Can you decrease the brightness?",
            "Can you increase the brightness?",
            "turn on wifi",
            "mute",
            "turn off bluetooth",
            "turn on hotspot",
            "enable battery saver",
            "airplane mode on",
            "install VLC",
            "blargle unmatched phrase",
        ]
    )
    spoken: list[str] = []

    outcome = run_voice_session(
        router,
        listen_fn=lambda _t, **_kw: _make_capture(),
        transcribe_fn=lambda _c: STTResult(text=next(utterances), language="en", elapsed_s=0.1, audio_duration_s=0.1),
        speak_fn=lambda r: spoken.append(r) or _make_tts_result(),
        sleep_fn=lambda _d: None,
        conversation_max_turns=10,
        status_fn=lambda _s: None,
    )

    assert outcome.turns == 10
    assert spoken == [
        "brightness:down:-1, boss!",
        "brightness:up:-1.",
        "wifi:on:-1.",
        "volume:mute:-1.",
        "bluetooth:off:-1.",
        "hotspot:on:-1.",
        "battery_saver:on:-1.",
        "airplane:on:-1.",
        "install:VLC.",
        "Sorry, say that again?",
    ]
    assert all("Phase 4" not in s for s in spoken)
    unmatched_log = tmp_path / "logs" / "unmatched.log"
    assert unmatched_log.exists()
    assert "blargle unmatched phrase" in unmatched_log.read_text(encoding="utf-8")


def test_followup_opens_mic_after_tts_plus_300ms_and_uses_055s_for_pending(tmp_path: Path) -> None:
    _, router = _make_router(tmp_path)
    events: list[str] = []
    statuses: list[str] = []
    silences: list[float] = []
    captures = iter([_make_capture(), _make_capture(), None])
    utterances = iter(["website", "github"])

    def listen(timeout_s: float, silence_duration_s: float = 0.80) -> CaptureResult | None:
        silences.append(silence_duration_s)
        events.append(f"listen:{timeout_s}")
        return next(captures)

    def transcribe(_cap: CaptureResult) -> STTResult:
        return STTResult(text=next(utterances), language="en", elapsed_s=0.4, audio_duration_s=0.1)

    def speak(reply: str) -> TTSResult:
        events.append(f"speak:{reply}")
        return _make_tts_result()

    with patch("jarvice.tools.basics.webbrowser.open") as mock_open:
        outcome = run_voice_session(
            router,
            listen,
            transcribe,
            speak,
            sleep_fn=lambda dt: events.append(f"sleep:{dt}"),
            status_fn=statuses.append,
        )

    assert outcome.turns == 2
    assert not router.context.has_active_pending()
    mock_open.assert_called_once_with("https://github.com")
    assert events == [
        "listen:7.0",
        "speak:Which website, boss?",
        "sleep:0.3",
        "listen:10.0",
        "speak:Opening GitHub.",
        "sleep:0.3",
        "listen:10.0",
    ]
    assert silences == [0.80, 0.55, 0.80]
    assert statuses == ["[Listening for answer... 10s]", "[Listening... 10s]"]


def test_pending_timeout_speaks_no_problem_and_clears_pending(tmp_path: Path) -> None:
    _, router = _make_router(tmp_path)
    captures = iter([_make_capture(), None])
    spoken: list[str] = []

    outcome = run_voice_session(
        router,
        listen_fn=lambda _t, **_kw: next(captures),
        transcribe_fn=lambda _c: STTResult(text="search the web", language="en", elapsed_s=0.3, audio_duration_s=0.1),
        speak_fn=lambda r: spoken.append(r) or _make_tts_result(),
        sleep_fn=lambda _d: None,
        status_fn=lambda _s: None,
    )

    assert outcome.timed_out
    assert outcome.last_reply == "No problem."
    assert spoken == ["What should I search for, boss?", "No problem."]
    assert not router.context.has_active_pending()


@pytest.mark.parametrize("cancel_phrase", ["cancel", "never mind", "stop", "forget it"])
def test_followup_cancel_words_abort_pending(tmp_path: Path, cancel_phrase: str) -> None:
    _, router = _make_router(tmp_path)
    utterances = iter(["website", cancel_phrase])
    spoken: list[str] = []

    outcome = run_voice_session(
        router,
        listen_fn=lambda _t, **_kw: _make_capture(),
        transcribe_fn=lambda _c: STTResult(text=next(utterances), language="en", elapsed_s=0.3, audio_duration_s=0.1),
        speak_fn=lambda r: spoken.append(r) or _make_tts_result(),
        sleep_fn=lambda _d: None,
        status_fn=lambda _s: None,
    )

    assert outcome.turns == 2
    assert spoken == ["Which website, boss?", "Cancelled."]
    assert not router.context.has_active_pending()


def test_followup_unintelligible_reasks_once_then_succeeds_or_gives_up(tmp_path: Path) -> None:
    _, router1 = _make_router(tmp_path)
    captures1 = iter([_make_capture(), _make_capture(), _make_capture(), None])
    utterances1 = iter(["website", "", "github"])
    spoken1: list[str] = []
    listen_timeouts1: list[float] = []

    with patch("jarvice.tools.basics.webbrowser.open") as mock_open:
        outcome1 = run_voice_session(
            router1,
            listen_fn=lambda t, **_kw: listen_timeouts1.append(t) or next(captures1),
            transcribe_fn=lambda _c: STTResult(text=next(utterances1), language="en", elapsed_s=0.2, audio_duration_s=0.1),
            speak_fn=lambda r: spoken1.append(r) or _make_tts_result(),
            sleep_fn=lambda _d: None,
            status_fn=lambda _s: None,
        )

    assert outcome1.turns == 2
    assert listen_timeouts1 == [7.0, 10.0, 10.0, 10.0]
    assert spoken1 == [
        "Which website, boss?",
        "Sorry, say that again?",
        "Opening GitHub.",
    ]
    mock_open.assert_called_once_with("https://github.com")

    _, router2 = _make_router(tmp_path)
    utterances2 = iter(["website", "   ", "[BLANK_AUDIO]"])
    spoken2: list[str] = []

    outcome2 = run_voice_session(
        router2,
        listen_fn=lambda _t, **_kw: _make_capture(),
        transcribe_fn=lambda _c: STTResult(text=next(utterances2), language="en", elapsed_s=0.2, audio_duration_s=0.1),
        speak_fn=lambda r: spoken2.append(r) or _make_tts_result(),
        sleep_fn=lambda _d: None,
        status_fn=lambda _s: None,
    )

    assert outcome2.last_reply == "No problem."
    assert spoken2 == [
        "Which website, boss?",
        "Sorry, say that again?",
        "No problem.",
    ]
    assert not router2.context.has_active_pending()


def test_generic_followup_chaining_across_multiple_slots(tmp_path: Path) -> None:
    """Verify multi-slot chaining works generically via PendingInteraction (Phase 4 pattern)."""
    registry, router = _make_router(tmp_path)

    def _chained_alarm(alarm_time: str | None = None, label: str | None = None) -> ToolResult:
        if not alarm_time:
            return ToolResult(
                reply="In what time, boss?",
                followup=PendingInteraction(
                    kind="slot_fill",
                    tool_name="chained_alarm",
                    missing_param="alarm_time",
                    partial_args={},
                ),
            )
        if not label:
            return ToolResult(
                reply="What label, boss?",
                followup=PendingInteraction(
                    kind="slot_fill",
                    tool_name="chained_alarm",
                    missing_param="label",
                    partial_args={"alarm_time": alarm_time},
                ),
            )
        return ToolResult(reply=f"Alarm set for {alarm_time} ({label}), boss!")

    registry.register(
        ToolSpec(
            name="chained_alarm",
            description="Test chained alarm slot filling",
            handler=_chained_alarm,
            param_types={"alarm_time": str, "label": str},
        )
    )

    first = router._finalize_tool_result(registry.execute("chained_alarm", {}))
    router.context.attach_followup(first.followup)

    captures = iter([_make_capture(), _make_capture(), None])
    utterances = iter(["6 AM", "Workout"])
    spoken: list[str] = [first.reply]
    listen_timeouts: list[float] = []

    outcome = run_voice_session(
        router,
        listen_fn=lambda t, **_kw: listen_timeouts.append(t) or next(captures),
        transcribe_fn=lambda _c: STTResult(text=next(utterances), language="en", elapsed_s=0.2, audio_duration_s=0.1),
        speak_fn=lambda r: spoken.append(r) or _make_tts_result(),
        sleep_fn=lambda _d: None,
        status_fn=lambda _s: None,
    )

    assert outcome.turns == 2
    assert listen_timeouts == [10.0, 10.0, 10.0]
    assert spoken == [
        "In what time, boss?",
        "What label?",
        "Alarm set for 6 AM (Workout).",
    ]
    assert not router.context.has_active_pending()
