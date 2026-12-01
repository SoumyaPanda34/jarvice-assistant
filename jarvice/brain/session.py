"""Siri-style conversation session handling continuous window, re-ask limits, and echo filtering."""

from __future__ import annotations

import inspect
import re
import time
from dataclasses import dataclass
from typing import Any, Callable

from jarvice.audio.stt import validate_song_transcript
from jarvice.brain.context import (
    FIRST_TIMEOUT_POOL_BOSS,
    FIRST_TIMEOUT_POOL_NOBOSS,
    count_real_words,
    is_short_junk_transcript,
    is_unintelligible_transcript,
)
from jarvice.brain.intents import IntentRouter, is_bare_spotify_mention
from jarvice.tools.media import _VAGUE_PLAY_QUERIES, _clean_music_query


@dataclass(slots=True)
class SessionOutcome:
    """Summary of one complete wake-to-idle conversation session."""

    turns: int = 0
    should_exit: bool = False
    timed_out: bool = False
    last_reply: str = ""


def _extract_transcript_text(stt_output: Any) -> str:
    """Extract plain transcript text from an STTResult object or raw string."""
    if stt_output is None:
        return ""
    if hasattr(stt_output, "text"):
        return str(stt_output.text)
    return str(stt_output)


def _call_listen(
    listen_fn: Callable[..., Any],
    timeout_s: float,
    silence_duration_s: float,
) -> Any:
    """Invoke listen_fn with optional silence_duration_s while keeping 1-arg test mocks working."""
    try:
        return listen_fn(timeout_s, silence_duration_s=silence_duration_s)
    except TypeError:
        return listen_fn(timeout_s)


_WINDOW_QUESTION_WORD_RE = re.compile(
    r"^(?:what|who|when|where|why|how|which|can|could|would|should|is|are|do|does|tell|explain)"
    r"(?:['\u2019](?:s|re|d|ll))?\b",
    re.IGNORECASE,
)
_WINDOW_WAKE_NAME_RE = re.compile(r"\bjarv(?:is|ice)\b", re.IGNORECASE)


def should_allow_window_llm(text: str) -> bool:
    """Allow LLM fallback in later window turns only on >=3-word questions or explicit wake-name address."""
    tokens = re.findall(r"[a-zA-Z0-9'\u2019]+", text or "")
    if len(tokens) < 3:
        return False
    if _WINDOW_WAKE_NAME_RE.search(text):
        return True
    if (text or "").strip().endswith("?"):
        return True
    return bool(_WINDOW_QUESTION_WORD_RE.match((text or "").lstrip(" ,.:;!?\"'")))


def _router_accepts_allow_llm(router: Any) -> bool:
    """Inspect router.handle signature once to check whether it accepts allow_llm."""
    try:
        sig = inspect.signature(router.handle)
    except (TypeError, ValueError):
        return False
    for name, param in sig.parameters.items():
        if name == "allow_llm" or param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return False


def _call_router_handle(
    router: Any,
    text: str,
    *,
    allow_llm: bool,
    accepts_allow_llm: bool | None = None,
) -> Any:
    """Call router.handle exactly once, passing allow_llm only when supported by its signature."""
    use_kw = _router_accepts_allow_llm(router) if accepts_allow_llm is None else accepts_allow_llm
    if use_kw:
        return router.handle(text, allow_llm=allow_llm)
    return router.handle(text)


def is_window_junk(text: str, router: IntentRouter) -> bool:
    """Ignore laughter/fillers ('ha ha ha', 'hmm', 'oh', 'hey') and <2 real-word fragments in the window."""
    if is_short_junk_transcript(text):
        return True
    if router.match(text).intent == "unknown":
        play_spec = router.registry._tools.get("play_music") if hasattr(router.registry, "_tools") else None
        media_mgr = getattr(getattr(play_spec, "handler", None), "__self__", None)
        if media_mgr is not None and hasattr(media_mgr, "match_music_context"):
            if media_mgr.match_music_context(text) is not None:
                return False
        if count_real_words(text) < 2:
            return True
    return False


def _pick_first_timeout_line(router: IntentRouter) -> str:
    """Pick a non-repeating silent-timeout line without flipping the first-reply boss flag."""
    if router.context.addressed_boss:
        return router.context.picker.pick("first_timeout_noboss", FIRST_TIMEOUT_POOL_NOBOSS)
    line = router.context.picker.pick("first_timeout_boss", FIRST_TIMEOUT_POOL_BOSS)
    retitle = getattr(router, "retitle", None)
    return retitle(line) if callable(retitle) else line


def run_voice_session(
    router: IntentRouter,
    listen_fn: Callable[..., Any],
    transcribe_fn: Callable[[Any], Any],
    speak_fn: Callable[[str], Any],
    sleep_fn: Callable[[float], None] = time.sleep,
    first_command_timeout_s: float = 7.0,
    followup_timeout_s: float = 10.0,
    post_tts_delay_s: float = 0.30,
    command_silence_duration_s: float = 0.80,
    pending_silence_duration_s: float = 0.55,
    conversation_window_enabled: bool = True,
    conversation_max_turns: int = 10,
    window_max_reasks: int = 2,
    speak_on_first_timeout: bool = True,
    status_fn: Callable[[str], None] = print,
    on_turn_fn: Callable[[str, str, Any, Any, Any], None] | None = None,
    song_stt: Any | None = None,
    stage_log_fn: Callable[[str], None] = print,
    on_turn_end: Callable[[], None] | None = None,
    idle_after_playback: bool = True,
) -> SessionOutcome:
    """Execute one Siri-style conversation from wake trigger until return to idle.

    - First command waits up to `first_command_timeout_s` (7s) with `0.80s` end-silence; if
      silent for the full window, speaks a short line from FIRST_TIMEOUT_POOL and returns idle.
    - Pending questions open the mic (`[Listening for answer... 10s]`) with `0.55s` end-silence,
      re-ask once on unintelligible input, and speak "No problem." only if timed out/exhausted.
    - When `conversation_window_enabled=True`, after any reply that doesn't end the conversation,
      waits until TTS playback ends + `post_tts_delay_s` (300 ms), prints `[Listening... 10s]`,
      and listens for up to `followup_timeout_s` (10s) with `0.80s` end-silence.
    - Allows up to `window_max_reasks` (2) consecutive "Sorry, say that again?" re-asks in the
      conversation window (each opening a fresh 10s listen, resetting after any matched command).
      If re-asks run out or the window is silent after a re-ask, speaks "No problem." and idles.
    - Plain silence after a successful matched reply ends silently.
    - When `idle_after_playback=True`, a turn that actually starts/resumes music (and leaves no pending
      question) returns to idle right away instead of listening while the song plays into the mic.
    """
    outcome = SessionOutcome()
    window_reasks = 0
    awaiting_reask_reply = False
    junk_ignores = 0
    window_deadline: float | None = None

    play_spec = router.registry._tools.get("play_music") if hasattr(router.registry, "_tools") else None
    media_mgr = getattr(getattr(play_spec, "handler", None), "__self__", None)
    accepts_allow_llm = _router_accepts_allow_llm(router)

    def _known_music_sets() -> tuple[set[str] | None, set[str] | None]:
        if media_mgr is None or getattr(media_mgr, "store", None) is None:
            return None, None
        try:
            return media_mgr.store.get_known_artist_names(), media_mgr.store.get_known_title_norms()
        except Exception:
            return None, None

    while True:
        pending_obj = router.context.get_active_pending()
        is_pending = pending_obj is not None
        is_window = (not is_pending) and (outcome.turns > 0)

        if is_window and not conversation_window_enabled:
            break
        if (not is_pending) and outcome.turns >= conversation_max_turns:
            break

        if is_pending:
            assert pending_obj is not None
            timeout = float(pending_obj.metadata.get("listen_timeout_s") or followup_timeout_s)
            silence_s = pending_silence_duration_s
            window_deadline = None
            status_fn(f"[Listening for answer... {int(round(timeout))}s]")
        elif is_window:
            if window_deadline is None:
                window_deadline = time.monotonic() + followup_timeout_s
                status_fn(f"[Listening... {int(round(followup_timeout_s))}s]")
            remaining = window_deadline - time.monotonic()
            if remaining <= 0.2:
                outcome.timed_out = True
                if awaiting_reask_reply:
                    msg = "No problem."
                    speak_fn(msg)
                    outcome.last_reply = msg
                break
            timeout = min(followup_timeout_s, remaining)
            silence_s = command_silence_duration_s
        else:
            timeout = first_command_timeout_s
            silence_s = command_silence_duration_s
            window_deadline = None

        capture = _call_listen(listen_fn, timeout, silence_s)
        if capture is None:
            outcome.timed_out = True
            if is_pending:
                pending_obj = router.context.get_active_pending()
                router.context.clear_pending()
                if pending_obj is not None and pending_obj.kind == "confirm":
                    msg = router.format_reply("Cancelled.")
                else:
                    msg = router.format_reply("No problem.")
                speak_fn(msg)
                outcome.last_reply = msg
            elif is_window and awaiting_reask_reply:
                msg = "No problem."
                speak_fn(msg)
                outcome.last_reply = msg
            elif (not is_window) and speak_on_first_timeout:
                msg = _pick_first_timeout_line(router)
                speak_fn(msg)
                outcome.last_reply = msg
            # Plain silence after a successful reply in the open window ends silently.
            break

        pending_kind = pending_obj.kind if pending_obj is not None else None
        base_str = "0.00s"
        turbo_str = "-"
        cmp_rank_s = 0.0
        cmp_spotify_s = 0.0
        is_play_turn = pending_kind in {"awaiting_song", "awaiting_artist"}

        if is_play_turn and song_stt is not None:
            check_artist_only = pending_kind == "awaiting_song"
            if song_stt.is_loaded():
                # Direct GPU pass: skip base.en completely when awaiting song/artist
                song_res = song_stt.transcribe_song(
                    capture.audio,
                    sample_rate=getattr(capture, "sample_rate", 16000),
                    check_artist_only=check_artist_only,
                )
                if song_res.status == "ok":
                    text = song_res.text
                    stt_output = text
                    base_str = "skip"
                    turbo_str = f"{song_res.elapsed_s:.2f}s"
                else:
                    stt_output = transcribe_fn(capture)
                    text = _extract_transcript_text(stt_output)
                    base_str = f"{getattr(stt_output, 'elapsed_s', 0.0):.2f}s"
                    turbo_str = (
                        f"{song_res.elapsed_s:.2f}s({song_res.status})"
                        if song_res.elapsed_s > 0
                        else song_res.status
                    )
                    if song_res.status == "rejected" and pending_kind == "awaiting_song":
                        k_art, k_tit = _known_music_sets()
                        ok_base, _ = validate_song_transcript(
                            text,
                            capture.audio,
                            known_artists=k_art,
                            known_titles=k_tit,
                            check_artist_only=True,
                        )
                        if not ok_base:
                            text = "Mm-hm"  # trigger Which song? re-ask cleanly
            else:
                song_stt.ensure_loading_async()
                stt_output = transcribe_fn(capture)
                text = _extract_transcript_text(stt_output)
                base_str = f"{getattr(stt_output, 'elapsed_s', 0.0):.2f}s"
                turbo_str = song_stt.state_label()
        else:
            stt_output = transcribe_fn(capture)
            text = _extract_transcript_text(stt_output)
            base_str = f"{getattr(stt_output, 'elapsed_s', 0.0):.2f}s"

        bare_spotify = is_bare_spotify_mention(text)
        if media_mgr is not None and "spotify" in text.lower() and not bare_spotify:
            if router.match(text).intent in {"play_music", "unknown"} and not re.match(
                r"^(?:(?:can|could|would|please)\s+(?:you\s+)?)*(?:turn\s+on|switch\s+on|open|start|launch)\b",
                text.strip().lower(),
            ):
                media_mgr.prelaunch_spotify()

        if is_unintelligible_transcript(text):
            if is_pending:
                pending_obj = router.context.get_active_pending()
                if pending_obj is not None and pending_obj.kind in {"confirm", "confirm_top_candidate"}:
                    router.context.clear_pending()
                    msg_txt = "Cancelled." if pending_obj.kind == "confirm" else "No problem."
                    msg = router.format_reply(msg_txt)
                    speak_fn(msg)
                    outcome.last_reply = msg
                    break
                if router.context.try_reask():
                    msg = router.format_reply("Sorry boss, say that again?")
                    speak_fn(msg)
                    outcome.last_reply = msg
                    sleep_fn(post_tts_delay_s)
                    continue
                router.context.clear_pending()
                msg = router.format_reply("No problem.")
                speak_fn(msg)
                outcome.last_reply = msg
                break
            if is_window:
                junk_ignores += 1
                if junk_ignores >= 8:
                    outcome.timed_out = True
                    if awaiting_reask_reply:
                        msg = "No problem."
                        speak_fn(msg)
                        outcome.last_reply = msg
                    break
                continue
            break

        if is_window and is_window_junk(text, router):
            junk_ignores += 1
            if junk_ignores >= 8:
                outcome.timed_out = True
                if awaiting_reask_reply:
                    msg = "No problem."
                    speak_fn(msg)
                    outcome.last_reply = msg
                break
            continue

        # Phase 4a: a compound command ("set volume to 50 and play Starboy") keeps the base transcript;
        # the GPU song re-transcription would rewrite the whole utterance into a single play request.
        chain_preview = router.plan_chain(text) if (not is_pending and hasattr(router, "plan_chain")) else None

        # Normal command vs play request routing for Pass 2 (GPU song STT)
        if chain_preview is not None:
            is_play_turn = False
        elif not is_pending and song_stt is not None:
            prelim = router.match(text)
            is_open_or_app = prelim.intent in {
                "open_app",
                "close_app",
                "open_website",
                "end_conversation",
                "set_setting",
                "set_alarm",
                "set_timer",
                "set_reminder",
                "install_app",
                "power_action",
            } or bool(
                re.match(
                    r"^(?:(?:can|could|would|please)\s+(?:you\s+)?)*(?:turn\s+on|switch\s+on|open|start|launch)\s+\S+",
                    text.strip().lower(),
                )
                and not re.search(r"\bplay\b", text.lower())
            )
            should_run_song_stt = (prelim.intent == "play_music") or (
                "spotify" in text.lower() and prelim.intent == "unknown" and not is_open_or_app and not bare_spotify
            )
            if (
                not should_run_song_stt
                and prelim.intent == "unknown"
                and media_mgr is not None
                and hasattr(media_mgr, "is_music_context_active")
                and media_mgr.is_music_context_active()
                and media_mgr.match_music_context(text) is None
            ):
                song_ctx = song_stt.transcribe_song(
                    capture.audio,
                    sample_rate=getattr(capture, "sample_rate", 16000),
                    check_artist_only=False,
                )
                if song_ctx.status == "ok" and router.match(song_ctx.text).intent == "play_music":
                    turbo_str = f"{song_ctx.elapsed_s:.2f}s"
                    ctx_m = router.match(song_ctx.text)
                    ctx_q = str(ctx_m.args.get("query") or song_ctx.text).strip()
                    ctx_art = str(ctx_m.args.get("artist") or "").strip()
                    cand_phrase = f"{ctx_q} by {ctx_art}".strip() if ctx_art else ctx_q
                    if media_mgr.match_music_context(cand_phrase) is not None:
                        text = cand_phrase
                    else:
                        text = song_ctx.text
                        is_play_turn = True
            if should_run_song_stt:
                is_play_turn = True
                q_val = str(prelim.args.get("query") or "").strip()
                art_val = str(prelim.args.get("artist") or "").strip()
                q_clean_low = _clean_music_query(q_val).lower()
                run_for_play = (
                    prelim.intent != "play_music"
                    or bool(art_val)
                    or (bool(q_val) and q_val != "__resume_anything__" and q_clean_low not in _VAGUE_PLAY_QUERIES)
                )
                if run_for_play:
                    song_res = song_stt.transcribe_song(
                        capture.audio,
                        sample_rate=getattr(capture, "sample_rate", 16000),
                        check_artist_only=False,
                    )
                    if song_res.status == "ok":
                        turbo_str = f"{song_res.elapsed_s:.2f}s"
                        if media_mgr is not None and hasattr(media_mgr, "compare_play_transcripts"):
                            chosen_text, _, cmp_rank_s, cmp_spotify_s = media_mgr.compare_play_transcripts(
                                text, song_res.text, router.match
                            )
                            text = chosen_text
                        else:
                            text = (
                                song_res.text
                                if router.match(song_res.text).intent == "play_music"
                                else f"play {song_res.text}"
                            )
                    else:
                        turbo_str = (
                            f"{song_res.elapsed_s:.2f}s({song_res.status})"
                            if song_res.elapsed_s > 0
                            else song_res.status
                        )
                        if song_res.status == "rejected":
                            k_art, k_tit = _known_music_sets()
                            target_txt = art_val or q_val
                            ok_base, _ = validate_song_transcript(
                                target_txt,
                                capture.audio,
                                known_artists=k_art,
                                known_titles=k_tit,
                                check_artist_only=False,
                            )
                            if not ok_base:
                                text = "play"  # falls back cleanly to "Which song, boss?"
        elif not is_pending:
            is_play_turn = router.match(text).intent == "play_music"

        junk_ignores = 0
        window_deadline = None

        if media_mgr is not None and hasattr(media_mgr, "set_defer_playback"):
            media_mgr.set_defer_playback(not getattr(media_mgr.music_cfg, "play_before_speak", True))
        plays_before = int(getattr(media_mgr, "playback_started_count", 0) or 0)
        allow_llm = (not is_pending) and ((not is_window) or should_allow_window_llm(text))
        result = _call_router_handle(router, text, allow_llm=allow_llm, accepts_allow_llm=accepts_allow_llm)
        outcome.turns += 1
        outcome.last_reply = result.reply

        def _log_play_timing(spoken_res: Any) -> None:
            if not is_play_turn:
                return
            final_rank_s = cmp_rank_s + (
                float(media_mgr.last_timing.get("rank_s", 0.0)) if media_mgr is not None else 0.0
            )
            final_sp_s = cmp_spotify_s + (
                float(media_mgr.last_timing.get("spotify_s", 0.0)) if media_mgr is not None else 0.0
            )
            tts_s = float(getattr(spoken_res, "total_s", 0.0) or 0.0)
            sp_calls = int(media_mgr.last_timing.get("http_calls", 0)) if media_mgr is not None else 0
            dev_wait_s = float(media_mgr.last_timing.get("device_wait_s", 0.0)) if media_mgr is not None else 0.0
            dev_polls = int(media_mgr.last_timing.get("device_polls", 0)) if media_mgr is not None else 0
            search_s = float(media_mgr.last_timing.get("search_s", 0.0)) if media_mgr is not None else 0.0
            wake_key_s = float(media_mgr.last_timing.get("wake_key_s", 0.0)) if media_mgr is not None else 0.0
            pb_s = float(media_mgr.last_timing.get("start_playback_s", 0.0)) if media_mgr is not None else 0.0
            stage_log_fn(
                f"[stt base.en {base_str} | turbo {turbo_str} | "
                f"rank {final_rank_s:.2f}s | spotify {final_sp_s:.2f}s (calls={sp_calls}, search={search_s:.2f}s, "
                f"dev_wait={dev_wait_s:.2f}s, polls={dev_polls}, wake={wake_key_s:.2f}s, play={pb_s:.2f}s) | tts {tts_s:.2f}s]"
            )

        if is_window and result.is_unmatched and not is_pending:
            if window_reasks < window_max_reasks:
                window_reasks += 1
                awaiting_reask_reply = True
                tts_res = speak_fn(result.reply)
                _log_play_timing(tts_res)
                if on_turn_fn is not None:
                    on_turn_fn(text, result.reply, capture, tts_res, stt_output)
                sleep_fn(post_tts_delay_s)
                window_deadline = None  # Open a fresh full 10s listen
                continue
            msg = "No problem."
            tts_res = speak_fn(msg)
            outcome.last_reply = msg
            if on_turn_fn is not None:
                on_turn_fn(text, msg, capture, tts_res, stt_output)
            break

        if result.is_reask:
            if router.context.try_reask():
                tts_res = speak_fn(result.reply)
                _log_play_timing(tts_res)
                if on_turn_fn is not None:
                    on_turn_fn(text, result.reply, capture, tts_res, stt_output)
                sleep_fn(post_tts_delay_s)
                continue
            router.context.clear_pending()
            msg = router.format_reply("No problem.")
            tts_res = speak_fn(msg)
            outcome.last_reply = msg
            if on_turn_fn is not None:
                on_turn_fn(text, msg, capture, tts_res, stt_output)
            break

        if not result.is_unmatched:
            window_reasks = 0
            awaiting_reask_reply = False
        else:
            # First turn after wake was unmatched -> allow window re-asks & speak "No problem." on silence.
            awaiting_reask_reply = True

        tts_res = speak_fn(result.reply)
        if media_mgr is not None and hasattr(media_mgr, "flush_deferred_playback"):
            media_mgr.flush_deferred_playback()
        _log_play_timing(tts_res)
        if on_turn_fn is not None:
            on_turn_fn(text, result.reply, capture, tts_res, stt_output)
        if on_turn_end is not None:
            try:
                on_turn_end()
            except Exception:
                pass

        if result.should_exit:
            outcome.should_exit = True
            break

        if result.end_conversation:
            break

        if router.context.has_active_pending():
            sleep_fn(post_tts_delay_s)
            continue

        plays_after = int(getattr(media_mgr, "playback_started_count", 0) or 0)
        if idle_after_playback and plays_after > plays_before:
            status_fn("[Music started; returning to idle]")
            break

        if conversation_window_enabled and outcome.turns < conversation_max_turns:
            sleep_fn(post_tts_delay_s)
            continue

        break

    return outcome
