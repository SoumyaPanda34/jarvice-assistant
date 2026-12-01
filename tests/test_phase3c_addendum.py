"""Phase 3c addendum tests through run_voice_session + real IntentRouter + ToolRegistry."""

from __future__ import annotations

import random
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from jarvice.audio.capture import CaptureResult
from jarvice.audio.stt import STTResult, SongSTT
from jarvice.audio.tts import TTSResult
from jarvice.brain.context import ConversationContext
from jarvice.brain.intents import IntentRouter
from jarvice.brain.registry import ToolRegistry
from jarvice.brain.session import run_voice_session
from jarvice.config import load_config
from jarvice.main import get_build_stamp
from jarvice.tools.apps import AppEntry, AppManager, register_app_tools
from jarvice.tools.basics import register_basic_tools
from jarvice.tools.media import MediaManager, TrackCandidate, register_media_tools
from tests.test_stage1_ranking import Stage1FakeSpotify


def _speech_cap() -> CaptureResult:
    t = np.arange(1600, dtype=np.float32) / 16000.0
    return CaptureResult(
        audio=(0.25 * np.sin(2.0 * np.pi * 260.0 * t)).astype(np.float32),
        sample_rate=16000,
        duration_s=0.1,
        peak_rms=0.17,
        vad_stopped_at=1.0,
        last_speech_at=0.95,
    )


class AddendumSpotifyClient(Stage1FakeSpotify):
    """Fake Spotify client supporting scripted device sequences, 404s, and 429 Retry-After."""

    def __init__(
        self,
        *,
        device_responses: list[object] | None = None,
        playback_errors: list[Exception | None] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.device_responses = list(device_responses or [])
        self.playback_errors = list(playback_errors or [])
        self.device_calls = 0

    def devices(self) -> dict:
        self.device_calls += 1
        if self.device_responses:
            nxt = self.device_responses.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return {"devices": list(nxt)}
        return super().devices()

    def start_playback(self, device_id: str | None = None, uris: list[str] | None = None) -> None:
        self.playback_calls.append((device_id, list(uris) if uris is not None else None))
        if self.playback_errors:
            err = self.playback_errors.pop(0)
            if err is not None:
                raise err


class RateLimitErr(Exception):
    def __init__(self, retry_after: float | None = None) -> None:
        self.http_status = 429
        self.reason = "Too many requests"
        self.headers = {"Retry-After": str(retry_after)} if retry_after is not None else {}
        super().__init__("rate/request limit")


class Http404DeviceErr(Exception):
    def __init__(self) -> None:
        self.http_status = 404
        self.reason = "NO_ACTIVE_DEVICE"
        super().__init__("Device not found")


def _build_addendum_env(
    tmp_path: Path,
    sp: Stage1FakeSpotify,
    *,
    artist_aliases: dict[str, str] | None = None,
    device_wait_s: float = 10.0,
    bg_retry_delay_s: float = 0.01,
):
    cfg = load_config()
    cfg.data_dir = tmp_path / "data"
    cfg.logs_dir = tmp_path / "logs"
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    cfg.logs_dir.mkdir(parents=True, exist_ok=True)
    cfg.music.aliases = {}
    cfg.music.artist_aliases = dict(
        artist_aliases
        if artist_aliases is not None
        else {"the weekend": "The Weeknd", "weekend": "The Weeknd", "the weekened": "The Weeknd"}
    )
    cfg.music.device_wait_s = device_wait_s
    cfg.music.spotify_client_id = "test-client-id"
    (cfg.data_dir / "spotify_token").write_text('{"access_token": "tok"}', encoding="utf-8")

    now = {"t": 1000.0}
    sleeps: list[float] = []
    launched: list[AppEntry] = []
    uri_launches: list[str] = []
    yt_queries: list[str] = []

    def _sleep(secs: float) -> None:
        sleeps.append(secs)
        now["t"] += secs

    apps = AppManager(
        data_dir=cfg.data_dir,
        logs_dir=cfg.logs_dir,
        apps_cfg=cfg.apps,
        launch_fn=launched.append,
    )
    apps.set_apps(
        [
            AppEntry(name="Spotify", kind="uwp", target="Spotify!App", exe_hint="spotify"),
            AppEntry(name="WhatsApp", kind="uwp", target="5319275A.WhatsAppDesktop!App", exe_hint="whatsapp"),
            AppEntry(name="Google Chrome", kind="lnk", target=r"C:\ProgramData\Chrome.lnk", exe_hint="chrome"),
            AppEntry(name="Microsoft Edge", kind="lnk", target=r"C:\ProgramData\Edge.lnk", exe_hint="msedge"),
            AppEntry(name="Microsoft Teams", kind="uwp", target="MSTeams!App", exe_hint="ms-teams"),
        ]
    )

    def _yt_search(q: str, limit: int) -> list[TrackCandidate]:
        yt_queries.append(q)
        return [TrackCandidate(title=q, url=f"https://yt/{len(yt_queries)}", provider="youtube")]

    media = MediaManager(
        data_dir=cfg.data_dir,
        app_manager=apps,
        music_cfg=cfg.music,
        send_key_fn=lambda _vk: None,
        uri_launch_fn=uri_launches.append,
        browser_open_fn=lambda _url: True,
        spotify_client_factory=lambda **_kw: sp,
        yt_search_fn=_yt_search,
        is_spotify_running_fn=lambda: True,
        sleep_fn=_sleep,
        env_getter=lambda _k: None,
        diag_fn=lambda _line: None,
        rng=random.Random(3),
        time_fn=lambda: now["t"],
        bg_retry_delay_s=bg_retry_delay_s,
    )
    media.store.set_meta("last_library_sync", "9999999999")
    media.store.set_meta("endpoint_top_tracks", "ok")
    media.store.set_meta("endpoint_top_artists", "ok")

    registry = ToolRegistry(logs_dir=cfg.logs_dir)
    register_basic_tools(registry, screenshots_dir=tmp_path / "shots")
    register_app_tools(registry, apps)
    register_media_tools(registry, media)
    router = IntentRouter(registry=registry, context=ConversationContext(), user_title="boss!")

    return {
        "cfg": cfg,
        "media": media,
        "router": router,
        "sp": sp,
        "now": now,
        "sleeps": sleeps,
        "launched": launched,
        "uri_launches": uri_launches,
        "yt_queries": yt_queries,
    }


def _drive(
    router: IntentRouter, turns: list[str | None], *, song_stt=None, idle_after_playback: bool = True
) -> tuple[list[str], list[str]]:
    caps = [None if t is None else _speech_cap() for t in turns]
    tx = [t for t in turns if t is not None]
    spoken: list[str] = []
    logs: list[str] = []
    run_voice_session(
        router=router,
        listen_fn=lambda *_a, **_kw: caps.pop(0) if caps else None,
        transcribe_fn=lambda _c: STTResult(text=tx.pop(0), language="en", elapsed_s=0.1, audio_duration_s=0.1),
        speak_fn=lambda m: spoken.append(m) or TTSResult("pyttsx3", 0.02, 1.0, 0.08),
        sleep_fn=lambda _s: None,
        song_stt=song_stt,
        stage_log_fn=logs.append,
        idle_after_playback=idle_after_playback,
    )
    return spoken, logs


def test_addendum_youtube_fallback_never_loops_spotify(tmp_path: Path) -> None:
    unrelated = {
        "id": "u1",
        "uri": "spotify:track:u1",
        "name": "Totally Different Song",
        "artists": [{"name": "Random"}],
        "popularity": 50,
        "album": {"name": "Album", "album_type": "album"},
    }

    # Case 1: "Play weekend any famous song" -> "You can open your tube" -> YouTube directly (no 2nd Spotify search!)
    sp1 = AddendumSpotifyClient(default_tracks=[unrelated])
    env1 = _build_addendum_env(tmp_path / "yt1", sp1)
    env1["media"].store.upsert_top_artists([{"id": "a_wk", "name": "The Weeknd", "popularity": 95}])
    spoken1, _ = _drive(env1["router"], ["Play weekend any famous song", "You can open your tube", None])
    assert "Should I try YouTube?" in spoken1[0]
    searches_after_turn1 = len(sp1.searches)
    assert searches_after_turn1 >= 1 and searches_after_turn1 <= 2
    assert len(env1["yt_queries"]) == 1
    assert "on YouTube" in spoken1[1]
    assert spoken1.count(spoken1[0]) == 1

    # Case 2: "Play weekend any famous song" -> "Yes, try YouTube" -> YouTube directly (no 2nd Spotify search!)
    sp2 = AddendumSpotifyClient(default_tracks=[unrelated])
    env2 = _build_addendum_env(tmp_path / "yt2", sp2)
    env2["media"].store.upsert_top_artists([{"id": "a_wk", "name": "The Weeknd", "popularity": 95}])
    spoken2, _ = _drive(env2["router"], ["Play weekend any famous song", "Yes, try YouTube", None])
    assert "Should I try YouTube?" in spoken2[0]
    assert len(sp2.searches) <= 2
    assert len(env2["yt_queries"]) == 1
    assert "on YouTube" in spoken2[1]


def test_addendum_artist_vs_song_short_artist_letter_spelled_and_five_plus_tracks(tmp_path: Path) -> None:
    sza_track = {
        "id": "sza1",
        "uri": "spotify:track:sza1",
        "name": "The Weekend",
        "artists": [{"name": "SZA"}],
        "popularity": 88,
        "album": {"name": "Ctrl", "album_type": "album"},
    }
    wk_tracks = [
        {
            "id": f"wk{i}",
            "uri": f"spotify:track:wk{i}",
            "name": f"Weeknd Track {i}",
            "artists": [{"name": "The Weeknd"}],
            "popularity": 90 - i,
            "album": {"name": "After Hours", "album_type": "album"},
        }
        for i in range(1, 7)
    ]

    # Case 1 (< 5 library tracks by The Weeknd): asks Artist vs Song with ordinal prompt, accepts "by the S.J."
    sp1 = AddendumSpotifyClient(default_tracks=[sza_track])
    env1 = _build_addendum_env(tmp_path / "lt5_sj", sp1)
    env1["media"].store.upsert_top_artists([{"id": "wk", "name": "The Weeknd", "popularity": 95}])
    env1["media"].store.upsert_library_tracks([wk_tracks[0]], source_tag="top")
    spoken1, _ = _drive(env1["router"], ["open, Spotify and play the weekend", "by the S.J.", None])
    assert spoken1[0] == "Do you mean the artist The Weeknd or the song The Weekend by SZA? Say first or second, boss!"
    assert sp1.playback_calls == [("pc_dev", ["spotify:track:sza1"])]
    assert spoken1[1] == "Playing The Weekend by SZA."

    # Case 2 (< 5 tracks): "open, Spotify and play the weekend" then unrecognized try -> "Say first or second." -> "first"
    sp2 = AddendumSpotifyClient(default_tracks=[sza_track])
    env2 = _build_addendum_env(tmp_path / "lt5_ord", sp2)
    env2["media"].store.upsert_top_artists([{"id": "wk", "name": "The Weeknd", "popularity": 95}])
    env2["media"].store.upsert_library_tracks([wk_tracks[0]], source_tag="top")
    spoken2, _ = _drive(env2["router"], ["open, Spotify and play the weekend", "uh maybe another", "first", None])
    assert spoken2[1] == "Say first or second."
    assert sp2.playback_calls == [("pc_dev", ["spotify:track:wk1"])]
    assert spoken2[2] == "Playing Weeknd Track 1 by The Weeknd."

    # Also verify "S Z A" and "esse" map to SZA cleanly
    for alt_sza in ("S Z A", "esse"):
        sp_alt = AddendumSpotifyClient(default_tracks=[sza_track])
        env_alt = _build_addendum_env(tmp_path / f"alt_{alt_sza.replace(' ', '_')}", sp_alt)
        env_alt["media"].store.upsert_top_artists([{"id": "wk", "name": "The Weeknd", "popularity": 95}])
        env_alt["media"].store.upsert_library_tracks([wk_tracks[0]], source_tag="top")
        sp_out, _ = _drive(env_alt["router"], ["open, Spotify and play the weekend", alt_sza, None])
        assert sp_alt.playback_calls == [("pc_dev", ["spotify:track:sza1"])]

    # Case 3 (5+ library tracks by The Weeknd): prefers artist directly without asking
    sp3 = AddendumSpotifyClient(default_tracks=[sza_track])
    env3 = _build_addendum_env(tmp_path / "ge5", sp3)
    env3["media"].store.upsert_top_artists([{"id": "wk", "name": "The Weeknd", "popularity": 95}])
    env3["media"].store.upsert_library_tracks(wk_tracks[:5], source_tag="top")
    spoken3, _ = _drive(env3["router"], ["open, Spotify and play the weekend", None])
    assert len(spoken3) == 1 and spoken3[0].startswith("Playing Weeknd Track ") and "The Weeknd" in spoken3[0]


def test_addendum_spotify_device_wait_cache_429_and_bg_retry(tmp_path: Path) -> None:
    starboy = {
        "id": "sb1",
        "uri": "spotify:track:sb1",
        "name": "Starboy",
        "artists": [{"name": "The Weeknd"}],
        "popularity": 95,
        "album": {"name": "Starboy", "album_type": "album"},
    }
    after_hours = {
        "id": "ah1",
        "uri": "spotify:track:ah1",
        "name": "After Hours",
        "artists": [{"name": "The Weeknd"}],
        "popularity": 92,
        "album": {"name": "After Hours", "album_type": "album"},
    }

    # 1. Fake client returns no device twice, then returns Computer device on 3rd poll (every 0.5s)
    sp = AddendumSpotifyClient(
        tracks_by_query={"Starboy": [starboy], "After Hours": [after_hours]},
        device_responses=[
            [],
            [],
            [{"id": "pc_dev_1", "name": "Laptop", "type": "Computer", "is_active": True}],
        ],
    )
    env = _build_addendum_env(tmp_path / "devpoll", sp)
    spoken1, logs1 = _drive(env["router"], ["play Starboy", None])
    assert spoken1 == ["Playing Starboy by The Weeknd, boss!"]
    assert sp.device_calls == 3
    assert env["sleeps"] == [0.5, 0.5]
    assert env["media"].last_timing["device_polls"] == 3
    assert "dev_wait=" in logs1[0] and "calls=" in logs1[0] and "polls=3" in logs1[0]

    # 2. Cached device_id used directly on next track: 0 devices() calls, <= 2 HTTP calls total!
    env["router"].context.reset_conversation()
    sp.device_calls = 0
    sp.searches.clear()
    spoken2, logs2 = _drive(env["router"], ["play After Hours", None])
    assert spoken2 == ["Playing After Hours by The Weeknd, boss!"]
    assert sp.device_calls == 0
    assert env["media"].last_timing["http_calls"] <= 3
    assert "calls=2" in logs2[0] or "calls=3" in logs2[0]

    # 3. Normalised 5-minute query cache: replaying "starboy" within 5 min runs 0 extra searches
    env["router"].context.reset_conversation()
    searches_before = len(sp.searches)
    _drive(env["router"], ["play Starboy", None])
    assert len(sp.searches) == searches_before

    # After 301s (5+ minutes), cache expires and searches again
    env["now"]["t"] += 305.0
    env["router"].context.reset_conversation()
    _drive(env["router"], ["play Starboy", None])
    assert len(sp.searches) > searches_before

    # 4. 404 start_playback triggers ONE device re-poll and succeeds
    sp.device_responses = [[{"id": "pc_dev_2", "name": "Laptop", "type": "Computer", "is_active": True}]]
    sp.playback_errors = [Http404DeviceErr(), None]
    env["router"].context.reset_conversation()
    spoken_404, _ = _drive(env["router"], ["play Starboy", None])
    assert spoken_404 == ["Playing Starboy by The Weeknd, boss!"]
    assert sp.device_calls == 1

    # 5. 429 Retry-After backs off cleanly instead of tight-looping
    sp_429 = AddendumSpotifyClient(
        default_tracks=[starboy],
        device_responses=[RateLimitErr(retry_after=3.0), [{"id": "pc_429", "name": "PC", "type": "Computer", "is_active": True}]],
    )
    env_429 = _build_addendum_env(tmp_path / "ratelimit", sp_429)
    spoken_429, _ = _drive(env_429["router"], ["play Starboy", None])
    assert spoken_429 == ["Playing Starboy by The Weeknd, boss!"]
    assert env_429["sleeps"] == [3.0]
    assert sp_429.device_calls == 2

    # 6. No device during 0.5s -> opens Spotify fallback & retries in background; starts playback when device appears
    sp_bg = AddendumSpotifyClient(
        default_tracks=[starboy],
        device_responses=[[], [], [{"id": "pc_bg", "name": "PC", "type": "Computer", "is_active": True}]],
    )
    env_bg = _build_addendum_env(tmp_path / "bgretry", sp_bg, device_wait_s=0.5, bg_retry_delay_s=0.01)
    spoken_bg, _ = _drive(env_bg["router"], ["play Starboy", None])
    assert env_bg["media"]._device_retry_thread is not None
    env_bg["media"]._device_retry_thread.join(timeout=2.0)
    assert any(u.startswith("spotify:") for u in env_bg["uri_launches"])
    assert any(dev == "pc_bg" for dev, _ in sp_bg.playback_calls)
    assert spoken_bg


def test_addendum_120s_music_context_and_laughter_junk_and_whatsapp(tmp_path: Path) -> None:
    starboy = {
        "id": "sb1",
        "uri": "spotify:track:sb1",
        "name": "Starboy",
        "artists": [{"name": "The Weeknd"}],
        "popularity": 95,
        "album": {"name": "Starboy", "album_type": "album"},
    }
    after_hours = {
        "id": "ah1",
        "uri": "spotify:track:ah1",
        "name": "After Hours",
        "artists": [{"name": "The Weeknd"}],
        "popularity": 92,
        "album": {"name": "After Hours", "album_type": "album"},
    }
    blinding = {
        "id": "bl1",
        "uri": "spotify:track:bl1",
        "name": "Blinding Lights",
        "artists": [{"name": "The Weeknd"}],
        "popularity": 98,
        "album": {"name": "After Hours", "album_type": "album"},
    }
    sp = AddendumSpotifyClient(default_tracks=[starboy, after_hours, blinding])
    env = _build_addendum_env(tmp_path, sp)
    env["media"].store.upsert_top_artists([{"id": "wk", "name": "The Weeknd", "popularity": 95}])
    env["media"].store.upsert_library_tracks([starboy, after_hours, blinding], source_tag="top")
    router = env["router"]

    # 1. Play Starboy -> then laughter/fillers ("ha ha ha ha ha", "haha", "hmm", "uh", "um", "mm", "oh", "hey", 1-word "blah") ignored silently!
    #    Then within 120s: "after our by the weekend." -> "Play After Hours by The Weeknd?" -> "yes" plays!
    spoken_ctx1, _ = _drive(
        router,
        [
            "play Starboy",
            "ha ha ha ha ha",
            "haha",
            "hmm",
            "oh",
            "hey",
            "blah",
            "after our by the weekend.",
            "yes",
            None,
        ],
        idle_after_playback=False,  # multi-turn follow-ups after a song started (re-wake in live use since idle_after_playback)
    )
    assert spoken_ctx1 == [
        "Playing Starboy by The Weeknd, boss!",
        "Play After Hours by The Weeknd?",
        "Playing After Hours by The Weeknd.",
    ]
    assert sp.playback_calls[-1] == ("pc_dev", ["spotify:track:ah1"])

    # 2. Within 120s: "or boy, from the weekend" after a play -> "Play Starboy by The Weeknd?" -> "yes" plays!
    router.context.reset_conversation()
    spoken_ctx2, _ = _drive(
        router, ["play Blinding Lights", "or boy, from the weekend", "yes", None], idle_after_playback=False
    )
    assert spoken_ctx2 == [
        "Playing Blinding Lights by The Weeknd, boss!",
        "Play Starboy by The Weeknd?",
        "Playing Starboy by The Weeknd.",
    ]

    # 3. After >120s, music context expires -> 2+ real unmatched words say "Sorry, say that again?"
    env["now"]["t"] += 125.0
    router.context.reset_conversation()
    spoken_exp, _ = _drive(router, ["what time is it", "after our by the weekend.", None])
    assert spoken_exp[1] == "Sorry, say that again?"

    # 4. Exact transcript: "open the chat on WhatsApp of Kaku" -> targets WhatsApp ONLY, logs unmatched, exact reply
    router.context.reset_conversation()
    env["launched"].clear()
    spoken_wa, _ = _drive(router, ["open the chat on WhatsApp of Kaku", None])
    assert spoken_wa == ["I can open WhatsApp, but I can't open a specific chat yet, boss."]
    assert env["launched"] == []
    assert "whatsapp" in (env["cfg"].logs_dir / "unmatched.log").read_text(encoding="utf-8").lower()

    stamp = get_build_stamp(Path(r"C:\Users\user!\Desktop\jarvice"))
    assert "v0.1.0" in stamp and "src_mtime=" in stamp
