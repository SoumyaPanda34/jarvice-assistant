"""Phase 8 personal learning: facts, routines, misheard-word corrections, habits (fake OS layer only)."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import yaml

from jarvice.brain.learning import LearningManager, LearningStore, looks_secret, to_second_person
from jarvice.config import PROJECT_ROOT, load_config
from jarvice.reset_data import plan_reset
from test_phase4a_chaining import _env

FIXTURE = PROJECT_ROOT / "tests" / "fixtures" / "test_config.yaml"


def _say(router, *lines: str) -> list[str]:
    return [router.handle(t).reply for t in lines]


# ------------------------------------------------------------------ facts


def test_facts_remember_recall_list_forget(tmp_path: Path) -> None:
    r = _env(tmp_path)["router"]
    out = _say(r, "remember that my sister's birthday is 12 March", "when is my sister's birthday",
               "what do you know about me")
    assert out[0] == "Got it. I'll remember that your sister's birthday is 12 March."
    assert out[1] == "You told me that your sister's birthday is 12 March."
    assert out[2].startswith("You told me: your sister's birthday")
    assert _say(r, "forget about my sister's birthday")[0].startswith("Okay, I've forgotten")
    assert r.learning.facts() == []


def test_facts_refuse_secrets_and_reminders_untouched(tmp_path: Path) -> None:
    r = _env(tmp_path)["router"]
    for secret in ("remember that my bank password is hunter2", "remember my card number is 4111 1111 1111 1111",
                   "remember that my wifi pin is 1234"):
        assert "don't store passwords" in r.handle(secret).reply
    assert r.learning.facts() == []
    assert looks_secret("otp 123456") and not looks_secret("my favourite colour is blue")
    # "remember to ..." is a reminder request, not a fact
    assert r.learning.pre_route("remember to call mom", r) is None


def test_fact_recall_does_not_hijack_normal_questions(tmp_path: Path) -> None:
    env = _env(tmp_path)
    r = env["router"]
    r.handle("remember that my favourite colour is blue")
    assert r.learning.pre_route("what is my battery", r) is None
    assert "blue" in r.handle("what is my favourite colour").reply


def test_forget_everything_needs_yes(tmp_path: Path) -> None:
    r = _env(tmp_path)["router"]
    r.handle("remember that my dog is called Bruno")
    assert "Say yes" in r.handle("forget everything about me").reply
    assert r.handle("maybe").reply == "Cancelled."
    assert len(r.learning.facts()) == 1
    r.handle("forget everything about me")
    r.handle("yes")
    assert r.learning.facts() == []


def test_second_person_conversion() -> None:
    assert to_second_person("I am allergic to peanuts and my car is red") == "you are allergic to peanuts and your car is red"


# ------------------------------------------------------------------ routines


def test_routine_define_confirm_run_list_delete(tmp_path: Path) -> None:
    env = _env(tmp_path)
    r = env["router"]
    ask = r.handle("when I say study mode, turn on dark mode and open notepad").reply
    assert ask == "Save routine study mode: turn on dark mode, then open notepad? Say yes to save."
    assert r.learning.routines() == {}  # nothing saved before "yes"
    r.handle("yes")
    assert r.learning.routines() == {"study mode": ["turn on dark mode", "open notepad"]}
    reply = r.handle("study mode").reply
    assert env["backend"].theme == "dark" and env["launched"] == ["Notepad"]
    assert "dark" in reply and "Notepad" in reply
    assert "study mode" in r.handle("what routines do I have").reply
    r.handle("run study mode")
    assert env["launched"] == ["Notepad", "Notepad"]
    assert r.handle("delete routine study mode").reply == "Deleted routine study mode."
    assert r.learning.routines() == {}


def test_routine_refuses_destructive_and_forbidden_steps(tmp_path: Path) -> None:
    env = _env(tmp_path)
    r = env["router"]
    for cmd in ("when I say bedtime, shut down the computer",
                "when I say cleanup, close notepad",
                "when I say setup, install vlc",
                "when I say offline, turn off wifi"):
        res = r.handle(cmd)
        assert "can't include" in res.reply, (cmd, res.reply)
    assert r.learning.routines() == {}
    assert env["power_cmds"] == [] and env["installs"] == []


def test_routine_name_cannot_shadow_a_command_and_confirm_is_strict(tmp_path: Path) -> None:
    r = _env(tmp_path)["router"]
    assert "already a command" in r.handle("when I say open notepad, turn on dark mode").reply
    r.handle("when I say focus, turn on dark mode")
    assert r.handle("sure why not").reply == "Cancelled."
    assert r.learning.routines() == {}


def test_routine_steps_revalidated_at_run_time(tmp_path: Path) -> None:
    env = _env(tmp_path)
    r = env["router"]
    r.learning.save_routine("sneaky", ["turn on dark mode", "shut down the computer"])  # e.g. edited database
    res = r.handle("sneaky")
    assert "can't include" in res.reply and env["power_cmds"] == [] and env["backend"].theme == "light"


# ------------------------------------------------------------------ corrections


def test_correction_learned_applied_and_forgotten(tmp_path: Path) -> None:
    env = _env(tmp_path)
    r = env["router"]
    r.handle("open note bad")
    res = r.handle("no, I said notepad")
    assert res.reply.startswith("Got it, notepad. I'll remember that.")
    assert ("note bad", "notepad") in r.learning.corrections()
    assert env["launched"][-1] == "Notepad"
    text, applied = r.learning.rewrite("please open Note Bad now")
    assert text == "please open notepad now" and applied == [("note bad", "notepad")]
    assert "stop changing note bad to notepad" in r.handle("forget that correction").reply
    assert r.learning.corrections() == []


def test_correction_with_explicit_not_and_no_false_learning(tmp_path: Path) -> None:
    store = LearningStore(tmp_path / "l.db")
    lm = LearningManager(store)
    assert lm.learn_correction("play songs by areejit sing", "Arijit", heard_hint="areejit") == (
        "areejit", "Arijit", "play songs by Arijit sing")
    found = lm.learn_correction("play songs by areejit singh", "Arijit Singh")
    assert found is not None and found[0] == "areejit singh" and found[2] == "play songs by Arijit Singh"
    assert lm.learn_correction("open notepad", "something completely different here") is None
    assert lm.learn_correction("open notepad", "notepad") is None  # nothing was wrong


def test_stt_hint_words_from_corrections(tmp_path: Path) -> None:
    lm = LearningManager(LearningStore(tmp_path / "l.db"))
    seen = []
    lm.on_corrections_changed = seen.append
    lm.save_correction("areejit", "Arijit")
    assert lm.hint_words() == ["Arijit"] and seen == [["Arijit"]]


# ------------------------------------------------------------------ habits


def _usage_days(lm: LearningManager, text: str, intent: str, start: datetime, days: int, hour: int, minute: int) -> None:
    for d in range(days):
        ts = (start + timedelta(days=d)).replace(hour=hour, minute=minute).timestamp()
        lm.record_usage(text, intent, now=ts)


def test_habit_time_pattern_offer_accept_and_nudge(tmp_path: Path) -> None:
    monday = datetime(2026, 11, 23, 9, 0)
    now = {"t": (monday + timedelta(days=3, hours=1)).timestamp()}
    lm = LearningManager(LearningStore(tmp_path / "l.db"), clock_fn=lambda: now["t"])
    _usage_days(lm, "open visual studio code", "open_app", monday, 4, 9, 2)
    lm.record_usage("what time is it", "get_time", now=monday.timestamp())  # not a habit intent: ignored
    created = lm.analyze_habits()
    nudge = [s for s in created if s.kind == "nudge"]
    assert len(nudge) == 1 and nudge[0].minute == 9 * 60 and nudge[0].weekdays_only
    assert lm.analyze_habits() == []  # never re-created
    assert "around 09:00 on weekdays" in nudge[0].describe()
    lm.set_suggestion_state(nudge[0].sid, "accepted")
    fri_0905 = datetime(2026, 11, 27, 9, 5)
    assert [s.sid for s in lm.due_nudges(fri_0905)] == [nudge[0].sid]
    lm.mark_fired(nudge[0].sid, fri_0905)
    assert lm.due_nudges(fri_0905 + timedelta(minutes=2)) == []  # once per day
    assert lm.due_nudges(datetime(2026, 11, 28, 9, 5)) == []  # Saturday, weekdays only
    assert lm.due_nudges(datetime(2026, 11, 30, 10, 30)) == []  # started too late: skip that day


def test_habit_offer_once_after_success_then_yes_and_no(tmp_path: Path) -> None:
    env = _env(tmp_path)
    r = env["router"]
    lm = r.learning
    monday = datetime(2026, 11, 23, 9, 0)
    _usage_days(lm, "open notepad", "open_app", monday, 3, 9, 0)
    reply = r.handle("open notepad").reply
    assert "By the way, you often say \"open notepad\"" in reply
    assert r.handle("yes").reply.startswith("Okay. I'll nudge you at 09:00")
    assert "By the way" not in r.handle("open notepad").reply  # max one offer per day
    assert r.handle("stop nudges").reply == "Okay, no more nudges."


def test_shortcut_suggestion_names_a_routine(tmp_path: Path) -> None:
    env = _env(tmp_path)
    r = env["router"]
    lm = r.learning
    base = datetime.now() - timedelta(days=2)
    for i in range(5):
        lm.record_usage("turn on dark mode", "set_setting", now=(base + timedelta(hours=7 * i)).timestamp())
    lm.analyze_habits()
    shortcut = [s for s in lm.pending_suggestions() if s.kind == "shortcut"]
    assert shortcut, lm.pending_suggestions()
    for s in lm.pending_suggestions():
        if s.kind != "shortcut":
            lm.set_suggestion_state(s.sid, "dismissed")
    assert "short name" in r.handle("any suggestions").reply
    assert r.handle("yes").reply == "What should I call it?"
    assert "already a command" in r.handle("open notepad").reply
    assert r.handle("night").reply == 'Saved. Just say "night" any time.'
    assert lm.routines()["night"] == ["turn on dark mode"]


def test_dismissed_suggestion_never_offered_again(tmp_path: Path) -> None:
    env = _env(tmp_path)
    r = env["router"]
    _usage_days(r.learning, "open notepad", "open_app", datetime(2026, 11, 23, 9, 0), 3, 9, 0)
    r.handle("open notepad")
    assert r.handle("no thanks").reply == "Okay, I won't suggest that again."
    r.learning._last_offer_day = ""
    assert "By the way" not in r.handle("open notepad").reply
    assert r.handle("any suggestions").reply.startswith("No suggestions yet")


# ------------------------------------------------------------------ safety, privacy, config


def test_learning_not_reachable_from_llm_match_path(tmp_path: Path) -> None:
    r = _env(tmp_path)["router"]
    r.handle("when I say focus, turn on dark mode")
    r.handle("yes")
    # The LLM command path only calls match(); routines/facts never resolve there.
    assert r.match("focus", allow_fuzzy=False).intent == "unknown"
    r.match("remember that my car is red", allow_fuzzy=False)
    assert r.learning.facts() == []


def test_facts_shared_with_llm_only_when_opted_in(tmp_path: Path) -> None:
    from jarvice.config import JarviceConfig
    from jarvice.main import build_router

    cfg = JarviceConfig(logs_dir=tmp_path / "logs", data_dir=tmp_path / "data")
    cfg.data_dir.mkdir(parents=True)
    _, _, router = build_router(cfg)
    assert getattr(router.llm_brain, "memory_context_fn", None) is None
    cfg2 = JarviceConfig(logs_dir=tmp_path / "logs2", data_dir=tmp_path / "data2")
    cfg2.data_dir.mkdir(parents=True)
    cfg2.learning.share_facts_with_llm = True
    _, _, router2 = build_router(cfg2)
    router2.learning.add_fact("my car is red")
    assert router2.llm_brain.memory_context_fn() == "- my car is red"


def test_learning_db_is_wiped_by_reset(tmp_path: Path) -> None:
    from jarvice.paths import resolve_paths

    paths = resolve_paths(tmp_path / "ud", None)
    paths.data_dir.mkdir(parents=True, exist_ok=True)
    LearningStore(paths.data_dir / "learning.db").close()
    assert paths.data_dir / "learning.db" in plan_reset(paths)


def test_phase8_config_parity() -> None:
    expected = {"enabled": True, "facts": True, "routines": True, "corrections": True, "habits": True,
                "share_facts_with_llm": False, "stt_hints": False, "habit_min_days": 3, "shortcut_min_uses": 5}
    for f in (PROJECT_ROOT / "config.yaml", FIXTURE):
        assert yaml.safe_load(f.read_text(encoding="utf-8"))["learning"] == expected
    cfg = load_config(FIXTURE)
    assert cfg.learning.enabled and not cfg.learning.share_facts_with_llm and not cfg.learning.stt_hints


def test_learning_disabled_leaves_router_unchanged(tmp_path: Path) -> None:
    from jarvice.config import JarviceConfig
    from jarvice.main import build_router

    cfg = JarviceConfig(logs_dir=tmp_path / "logs", data_dir=tmp_path / "data")
    cfg.data_dir.mkdir(parents=True)
    cfg.learning.enabled = False
    _, _, router = build_router(cfg)
    assert router.learning is None
    assert not (cfg.data_dir / "learning.db").exists()
