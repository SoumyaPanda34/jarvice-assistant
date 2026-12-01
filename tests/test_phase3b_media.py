"""Comprehensive Phase 3b tests through run_voice_session + real IntentRouter + ToolRegistry."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np

from jarvice.audio.capture import CaptureResult
from jarvice.audio.stt import STTResult
from jarvice.audio.tts import TTSResult
from jarvice.brain.session import run_voice_session
from jarvice.config import JarviceConfig, MusicConfig, enrich_stt_with_music_keywords, load_config
from jarvice.main import build_router
from jarvice.tools.apps import AppEntry, AppManager, is_junk_shortcut_name
from jarvice.tools.media import (
    _VK_MEDIA_NEXT_TRACK,
    _VK_MEDIA_PLAY_PAUSE,
    _VK_MEDIA_PREV_TRACK,
    _VK_MEDIA_STOP,
    MediaManager,
    TrackCandidate,
)


class FakeHttpError(Exception):
    """Simulates spotipy.SpotifyException with http_status and reason."""

    def __init__(self, http_status: int, reason: str, message: str = "") -> None:
        self.http_status = http_status
        self.reason = reason
        super().__init__(message or reason)


class FakeSpotifyClient:
    """In-memory stand-in for spotipy.Spotify."""

    def __init__(
        self,
        tracks: list[dict] | None = None,
        tracks_by_query: dict[str, list[dict]] | None = None,
        devices: list[dict] | None = None,
        playback_error: Exception | None = None,
    ) -> None:
        self.tracks = tracks or [
            {
                "name": "Self Aware (Remix)",
                "id": "t_remix",
                "uri": "spotify:track:t_remix",
                "artists": [{"name": "Random DJ"}],
            },
            {
                "name": "Self Aware",
                "id": "t_exact",
                "uri": "spotify:track:t_exact",
                "artists": [{"name": "Qveen Herby"}],
            },
            {
                "name": "Self Aware (Live)",
                "id": "t_live",
                "uri": "spotify:track:t_live",
                "artists": [{"name": "Band X"}],
            },
            {
                "name": "Self Aware (Acoustic)",
                "id": "t_ac",
                "uri": "spotify:track:t_ac",
                "artists": [{"name": "Band Y"}],
            },
        ]
        self.tracks_by_query = tracks_by_query or {}
        self._devices = (
            devices
            if devices is not None
            else [{"id": "dev_desktop", "name": "My-PC", "is_active": True, "type": "Computer"}]
        )
        self.playback_error = playback_error
        self.searches: list[tuple[str, str, int]] = []
        self.playback_calls: list[tuple[str | None, list[str] | None]] = []

    def search(self, q: str, type: str = "track", limit: int = 10) -> dict:
        self.searches.append((q, type, limit))
        if q in self.tracks_by_query:
            return {"tracks": {"items": self.tracks_by_query[q][:limit]}}
        return {"tracks": {"items": self.tracks[:limit]}}

    def devices(self) -> dict:
        return {"devices": list(self._devices)}

    def current_user(self) -> dict:
        return {"display_name": "Boss", "product": "premium"}

    def start_playback(self, device_id: str | None = None, uris: list[str] | None = None) -> None:
        self.playback_calls.append((device_id, list(uris) if uris is not None else None))
        if self.playback_error is not None:
            raise self.playback_error


def _run_session_turns(router, transcripts: list[str | None], idle_after_playback: bool = True):
    """Drive real run_voice_session with real IntentRouter + ToolRegistry and faked mic/TTS."""
    queue = list(transcripts)
    stt_queue = [t for t in transcripts if t is not None]
    spoken: list[str] = []
    listen_timeouts: list[float] = []

    def fake_listen(timeout_s: float, silence_duration_s: float | None = None):
        listen_timeouts.append(timeout_s)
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

    def fake_stt(capture: CaptureResult) -> STTResult:
        text = stt_queue.pop(0) if stt_queue else ""
        return STTResult(text=text, language="en", elapsed_s=0.05, audio_duration_s=0.1)

    def fake_speak(text: str) -> TTSResult:
        spoken.append(text)
        return TTSResult(backend="fake", synth_s=0.01, playback_started_at=1.0, total_s=0.02)

    outcome = run_voice_session(
        router=router,
        listen_fn=fake_listen,
        transcribe_fn=fake_stt,
        speak_fn=fake_speak,
        sleep_fn=lambda _s: None,
        first_command_timeout_s=7.0,
        followup_timeout_s=10.0,
        post_tts_delay_s=0.0,
        conversation_window_enabled=True,
        idle_after_playback=idle_after_playback,
        conversation_max_turns=12,
        window_max_reasks=2,
    )
    return outcome, spoken, listen_timeouts


def _make_stack(
    tmp_path: Path,
    *,
    spotify_installed: bool = True,
    with_client_id: bool = True,
    with_token: bool = True,
    spotify_running: bool = True,
    spotify_client: FakeSpotifyClient | None = None,
    yt_results: list[TrackCandidate] | None = None,
    aliases: dict[str, str] | None = None,
):
    cfg = JarviceConfig()
    cfg.data_dir = tmp_path / "data"
    cfg.logs_dir = tmp_path / "logs"
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    cfg.logs_dir.mkdir(parents=True, exist_ok=True)
    cfg.music = MusicConfig(
        provider_order=["spotify_api", "spotify_uri", "youtube"],
        redirect_uri="http://127.0.0.1:8888/callback",
        device_wait_s=0.05,
        aliases=aliases
        or {
            "beliver": "Believer Imagine Dragons",
            "kangna tera ni": "Kangna Tera Ni",
            "kangda tera nahi": "Kangna Tera Ni",
            "kangna tera nahi": "Kangna Tera Ni",
        },
    )

    launched_apps: list[str] = []
    sent_keys: list[int] = []
    launched_uris: list[str] = []
    opened_urls: list[str] = []
    diags: list[str] = []

    app_manager = AppManager(
        data_dir=cfg.data_dir,
        logs_dir=cfg.logs_dir,
        apps_cfg=cfg.apps,
        launch_fn=lambda entry: launched_apps.append(entry.name),
    )
    entries = [AppEntry(name="Notepad", kind="lnk", target="notepad.exe", exe_hint="notepad")]
    if spotify_installed:
        entries.append(
            AppEntry(
                name="Spotify",
                kind="uwp",
                target="SpotifyAB.SpotifyMusic_zpdnekdrzrea0!Spotify",
                exe_hint="spotify",
            )
        )
    app_manager.set_apps(entries)

    if with_token:
        (cfg.data_dir / "spotify_token").write_text('{"access_token": "fake"}', encoding="utf-8")

    yt_calls: list[tuple[str, int]] = []

    def fake_yt(query: str, limit: int):
        yt_calls.append((query, limit))
        default = [
            TrackCandidate(
                title="Self Aware (Official)",
                url="https://www.youtube.com/watch?v=yt1",
                track_id="yt1",
                provider="youtube",
            ),
            TrackCandidate(
                title="Self Aware (Remix)",
                url="https://www.youtube.com/watch?v=yt2",
                track_id="yt2",
                provider="youtube",
            ),
        ]
        pool = yt_results if yt_results is not None else default
        return pool[:limit]

    fake_sp = spotify_client or FakeSpotifyClient()
    media = MediaManager(
        data_dir=cfg.data_dir,
        app_manager=app_manager,
        music_cfg=cfg.music,
        send_key_fn=lambda vk: sent_keys.append(vk),
        uri_launch_fn=lambda uri: launched_uris.append(uri),
        browser_open_fn=lambda url: (opened_urls.append(url) or True),
        spotify_client_factory=lambda **_kwargs: fake_sp,
        yt_search_fn=fake_yt,
        is_spotify_running_fn=lambda: spotify_running,
        sleep_fn=lambda _s: None,
        env_getter=lambda key: "fake-client-id" if (key == "SPOTIFY_CLIENT_ID" and with_client_id) else None,
        diag_fn=lambda line: diags.append(line),
    )
    registry, context, router = build_router(cfg, app_manager=app_manager, media_manager=media)
    return {
        "cfg": cfg,
        "router": router,
        "registry": registry,
        "context": context,
        "media": media,
        "app_manager": app_manager,
        "sp": fake_sp,
        "sent_keys": sent_keys,
        "launched_uris": launched_uris,
        "opened_urls": opened_urls,
        "launched_apps": launched_apps,
        "yt_calls": yt_calls,
        "diags": diags,
    }


def test_config_loads_aliases_and_enriches_whisper_prompt() -> None:
    cfg = load_config()
    assert cfg.music.provider_order == ["spotify_api", "spotify_uri", "youtube"]
    assert cfg.music.aliases.get("kangda tera nahi") == "Kangna Tera Ni"
    prompt_low = cfg.stt.initial_prompt.lower()
    hw_low = cfg.stt.hotwords.lower()
    for word in ("play", "pause", "resume", "next song", "previous song", "kangna tera ni"):
        assert word in prompt_low
        assert word in hw_low

    # Also verify enrich helper directly on custom config
    custom = JarviceConfig()
    custom.music.aliases = {"test alias": "Custom Song Name"}
    enrich_stt_with_music_keywords(custom)
    assert "Custom Song Name" in custom.stt.initial_prompt
    assert "Custom Song Name" in custom.stt.hotwords


def test_play_self_aware_picks_best_rapidfuzz_match_on_desktop(tmp_path: Path) -> None:
    env = _make_stack(tmp_path)
    _, spoken, _ = _run_session_turns(env["router"], ["play self aware", None])
    # RapidFuzz picks exact "Self Aware" by Qveen Herby over "Self Aware (Remix)"
    assert spoken == ["Playing Self Aware by Qveen Herby, boss!"]
    assert env["sp"].searches[0] == ("self aware", "track", 10)
    assert env["sp"].playback_calls == [("dev_desktop", ["spotify:track:t_exact"])]


def test_play_kangna_tera_ni_with_alias(tmp_path: Path) -> None:
    sp = FakeSpotifyClient(
        tracks=[
            {"name": "Kangna Tera Ni", "id": "kt1", "uri": "spotify:track:kt1", "artists": [{"name": "Dr Zeus"}]}
        ]
    )
    env = _make_stack(tmp_path, spotify_client=sp)
    _, spoken, _ = _run_session_turns(env["router"], ["play kangda tera nahi", None])
    assert env["sp"].searches[0][0] == "Kangna Tera Ni"
    assert spoken == ["Playing Kangna Tera Ni by Dr Zeus, boss!"]


def test_play_a_song_then_raw_title_not_routed_as_command_with_15s_window(tmp_path: Path) -> None:
    sp = FakeSpotifyClient(
        tracks=[
            {"name": "Call Me Maybe", "id": "cm1", "uri": "spotify:track:cm1", "artists": [{"name": "Carly Rae Jepsen"}]}
        ]
    )
    env = _make_stack(tmp_path, spotify_client=sp)
    # "Call Me Maybe" starts with unsupported verb "call" and "Kangna Tera Ni" is raw song title;
    # awaiting_song must NOT run it through IntentRouter.match().
    _, spoken, timeouts = _run_session_turns(env["router"], ["play a song", "Call Me Maybe", None])
    assert spoken[0] == "Which song, boss?"
    assert 15.0 in timeouts
    assert env["sp"].searches[0][0] == "Call Me Maybe"
    assert spoken[1] == "Playing Call Me Maybe by Carly Rae Jepsen."


def test_play_a_song_then_anything_resumes_playback_or_media_key(tmp_path: Path) -> None:
    # Case 1: Spotify desktop resumes with no URIs
    env1 = _make_stack(tmp_path / "case1")
    _, spoken1, _ = _run_session_turns(env1["router"], ["play a song", "anything", None])
    assert spoken1[0] == "Which song, boss?"
    assert env1["sp"].playback_calls == [("dev_desktop", None)]
    assert spoken1[1] == "Resuming playback on Spotify."

    # Case 2: No Spotify API token -> falls back to media Play key
    env2 = _make_stack(tmp_path / "case2", with_client_id=False, with_token=False)
    _, spoken2, _ = _run_session_turns(env2["router"], ["play music", "surprise me", None])
    assert spoken2[0] == "Which song, boss?"
    assert env2["sent_keys"] == [_VK_MEDIA_PLAY_PAUSE]
    assert spoken2[1] == "Resuming playback."


def test_spotify_status_and_test_diagnostics(tmp_path: Path) -> None:
    # 1. Env var source
    env = _make_stack(tmp_path / "env_src")
    ok_status, status_txt = env["media"].spotify_status()
    assert ok_status is True
    assert "Spotify Client ID: set (source: SPOTIFY_CLIENT_ID env var)" in status_txt
    assert "fake-client-id" not in status_txt
    assert "plan (product): premium" in status_txt
    assert "My-PC" in status_txt

    # 2. Config fallback source (SPOTIFY_CLIENT_ID unset, music_spotify_client_id set)
    env_cfg = _make_stack(tmp_path / "cfg_src", with_client_id=False)
    env_cfg["cfg"].music.spotify_client_id = "config-public-id"
    ok_cfg, cfg_txt = env_cfg["media"].spotify_status()
    assert ok_cfg is True
    assert "Spotify Client ID: set (source: config.yaml (music_spotify_client_id))" in cfg_txt
    assert "config-public-id" not in cfg_txt
    _, spoken_cfg, _ = _run_session_turns(env_cfg["router"], ["play self aware", None])
    assert spoken_cfg == ["Playing Self Aware by Qveen Herby, boss!"]

    # 3. Neither set -> mentions both places
    env_none = _make_stack(tmp_path / "none_src", with_client_id=False, with_token=False)
    ok_none, none_txt = env_none["media"].spotify_status()
    assert ok_none is False
    assert "SPOTIFY_CLIENT_ID" in none_txt
    assert "music_spotify_client_id" in none_txt
    ok_login, login_txt = env_none["media"].spotify_login()
    assert ok_login is False
    assert "SPOTIFY_CLIENT_ID" in login_txt
    assert "music_spotify_client_id" in login_txt

    ok_test, test_txt = env["media"].spotify_test("self aware")
    assert ok_test is True
    assert "Top 3 ranked results:" in test_txt
    assert "HTTP 204 No Content" in test_txt


def test_awaiting_song_rejects_wake_ack_filler_and_echo_then_reasks_once(tmp_path: Path) -> None:
    sp = FakeSpotifyClient(
        tracks=[
            {"name": "Kangna Tera Ni", "id": "kt1", "uri": "spotify:track:kt1", "artists": [{"name": "Dr Zeus"}]}
        ]
    )
    # 1. STT returns "Go ahead." during awaiting_song -> re-asks "Which song, boss?" without searching
    env = _make_stack(tmp_path / "go_ahead", spotify_client=sp)
    _, spoken, _ = _run_session_turns(env["router"], ["play a song", "Go ahead.", "Kangna Tera Ni", None])
    assert spoken == [
        "Which song, boss?",
        "Which song, boss?",
        "Playing Kangna Tera Ni by Dr Zeus.",
    ]
    assert sp.searches[0][0] == "Kangna Tera Ni"

    # 2. Other wake-acks / echo of Jarvice's own prompt re-ask once, and a 2nd consecutive filler exits cleanly
    for bad in ("I'm listening.", "mm-hm", "thank you", "Which song, boss?"):
        sp_sub = FakeSpotifyClient()
        env_sub = _make_stack(tmp_path / f"sub_{abs(hash(bad))}", spotify_client=sp_sub)
        _, spoken_sub, _ = _run_session_turns(env_sub["router"], ["play music", bad, "Okay.", None])
        assert spoken_sub == ["Which song, boss?", "Which song, boss?", "No problem."]
        assert sp_sub.searches == []


def test_vague_play_variants_all_ask_which_song_and_anything_resumes(tmp_path: Path) -> None:
    for idx, phrase in enumerate(
        ("play the music", "play my music", "play some music", "play music", "resume the music")
    ):
        env = _make_stack(tmp_path / f"vague_{idx}")
        _, spoken, _ = _run_session_turns(env["router"], [phrase, "anything", None])
        assert spoken == ["Which song, boss?", "Resuming playback on Spotify."]
        assert env["sp"].playback_calls == [("dev_desktop", None)]


def test_play_x_by_y_uses_field_filters_and_falls_back_to_plain(tmp_path: Path) -> None:
    sp = FakeSpotifyClient(
        tracks_by_query={
            "track:Believer artist:Imagine Dragons": [],
            "Believer Imagine Dragons": [
                {"name": "Believer", "id": "b1", "uri": "spotify:track:b1", "artists": [{"name": "Imagine Dragons"}]}
            ],
        }
    )
    env = _make_stack(tmp_path, spotify_client=sp)
    _, spoken, _ = _run_session_turns(env["router"], ["play Believer by Imagine Dragons", None])
    assert [s[0] for s in env["sp"].searches] == [
        "track:Believer artist:Imagine Dragons",
        "Believer Imagine Dragons",
    ]
    assert spoken == ["Playing Believer by Imagine Dragons, boss!"]


def test_please_self_aware_variants_and_real_command_protection(tmp_path: Path) -> None:
    env = _make_stack(tmp_path)
    _, spoken, _ = _run_session_turns(
        env["router"],
        ["please self-aware", "what time is it", "please call Mom", None],
        idle_after_playback=False,  # multi-turn follow-ups after a song started (re-wake in live use since idle_after_playback)
    )
    assert spoken[0] == "Playing Self Aware by Qveen Herby, boss!"
    assert "It's " in spoken[1]
    assert spoken[2] == "I can't do that yet."

    # Check "plea", "plays", "plate" mishears too
    for variant in ("plea self aware", "plays self aware", "plate self aware"):
        m = env["router"].match(variant)
        assert m.intent == "play_music"
        assert m.args["query"].lower() == "self aware"


def test_compound_open_spotify_and_play_self_aware_prelaunches_and_never_opens_as_single_app(tmp_path: Path) -> None:
    env = _make_stack(tmp_path, spotify_running=False)
    _, spoken, _ = _run_session_turns(env["router"], ["open Spotify and play self-aware", None])
    # Wait briefly for daemon pre-launch thread
    if env["media"]._prelaunch_thread is not None:
        env["media"]._prelaunch_thread.join(timeout=1.0)
    assert env["launched_apps"] == ["Spotify"]
    assert env["sp"].searches[0][0] == "self-aware"
    assert spoken == ["Playing Self Aware by Qveen Herby, boss!"]


def test_junk_app_index_filter_blocks_vlc_reset_and_docs(tmp_path: Path) -> None:
    assert is_junk_shortcut_name("VLC media player - reset preferences and cache files")
    assert is_junk_shortcut_name("Spotify - Uninstall")
    assert is_junk_shortcut_name("ReadMe")
    assert is_junk_shortcut_name("Release Notes")
    assert is_junk_shortcut_name("License Agreement")
    assert not is_junk_shortcut_name("Spotify")

    env = _make_stack(tmp_path, spotify_installed=False)
    env["app_manager"].set_apps(
        [
            AppEntry(
                name="VLC media player - reset preferences and cache files",
                kind="lnk",
                target="vlc_reset.lnk",
                exe_hint="vlc",
            ),
            AppEntry(name="VLC media player", kind="lnk", target="vlc.lnk", exe_hint="vlc"),
        ]
    )
    # Even asking for "reset preferences" or "Spotify" never returns the junk reset shortcut
    res = env["app_manager"].open_app("reset preferences")
    assert not res.success


def test_403_fallthrough_speaks_reason_logs_diag_and_only_uses_spotify_search_uri(tmp_path: Path) -> None:
    sp = FakeSpotifyClient(playback_error=FakeHttpError(403, "PREMIUM_REQUIRED"))
    env = _make_stack(tmp_path, spotify_client=sp)
    _, spoken, _ = _run_session_turns(env["router"], ["play self aware", None])
    assert any("spotify_api: HTTP 403 PREMIUM_REQUIRED" in d for d in env["diags"])
    assert env["launched_uris"] == ["spotify:search:self%20aware"]
    assert all(":track:" not in uri for uri in env["launched_uris"])
    assert spoken == ["Spotify Premium is required, so I opened it in Spotify, boss!"]


def test_no_device_fallthrough_speaks_reason_and_logs_diag(tmp_path: Path) -> None:
    sp = FakeSpotifyClient(devices=[{"id": "phone1", "name": "Pixel", "is_active": True, "type": "Smartphone"}])
    env = _make_stack(tmp_path, spotify_client=sp)
    _, spoken, _ = _run_session_turns(env["router"], ["play self aware", None])
    assert any("spotify_api: no desktop device" in d for d in env["diags"])
    assert "spotify:" in env["launched_uris"]
    assert env["launched_uris"][-1] == "spotify:search:self%20aware"
    assert "desktop device" in spoken[0].lower()


def test_not_that_one_cycles_three_candidates_then_asks_artist(tmp_path: Path) -> None:
    env = _make_stack(tmp_path)
    _, spoken, timeouts = _run_session_turns(
        env["router"],
        ["play self aware", "not that one", "wrong song", "next one", "Qveen Herby", None],
        idle_after_playback=False,  # multi-turn follow-ups after a song started (re-wake in live use since idle_after_playback)
    )
    # Candidate #1 (exact), #2, #3 -> 3rd reject asks artist with 15s window -> plays with artist
    assert len(env["sp"].playback_calls) == 4
    assert env["sp"].playback_calls[0][1] == ["spotify:track:t_exact"]
    assert "What is the artist's name?" in spoken[3]
    assert 15.0 in timeouts
    assert "track:self aware artist:Qveen Herby" in [s[0] for s in env["sp"].searches]


def test_search_spotify_media_keys_youtube_and_unsupported_verbs(tmp_path: Path) -> None:
    env = _make_stack(tmp_path)
    with patch("jarvice.tools.basics.webbrowser.open") as web_mock:
        _, spoken, _ = _run_session_turns(
            env["router"],
            [
                "search for Believer in Spotify",
                "pause the music",
                "resume",
                "next song",
                "previous song",
                "stop the music",
                "play Believer on YouTube",
                "call Mom",
                "garbage xqz",
                "garbage abc",
                "garbage zzz",
                None,
            ],
            idle_after_playback=False,  # multi-turn follow-ups after a song started (re-wake in live use since idle_after_playback)
        )
    web_mock.assert_not_called()
    assert env["launched_uris"] == ["spotify:search:Believer"]
    assert env["sent_keys"] == [
        _VK_MEDIA_PLAY_PAUSE,
        _VK_MEDIA_PLAY_PAUSE,
        _VK_MEDIA_NEXT_TRACK,
        _VK_MEDIA_PREV_TRACK,
        _VK_MEDIA_STOP,
    ]
    assert env["opened_urls"] == ["https://www.youtube.com/watch?v=yt1"]
    assert spoken[0] == "Searching Spotify for Believer, boss!"
    assert spoken[6] == "Playing Self Aware (Official) on YouTube."
    assert spoken[7] == "I can't do that yet."
    assert spoken[8] == "Sorry, say that again?"
    assert spoken[9] == "Sorry, say that again?"
    assert spoken[10] == "No problem."
    assert "call Mom" in (env["cfg"].logs_dir / "unmatched.log").read_text(encoding="utf-8")
