"""Stage 1 ranking, music.db caching, phonetic matching, song memory, and disambiguation tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from jarvice.audio.capture import CaptureResult
from jarvice.audio.stt import STTResult
from jarvice.audio.tts import TTSResult
from jarvice.brain.session import run_voice_session
from jarvice.config import JarviceConfig, MusicConfig
from jarvice.main import build_router
from jarvice.tools.apps import AppEntry, AppManager
from jarvice.tools.media import MediaManager, TrackCandidate
from jarvice.tools.music_store import (
    MusicStore,
    phonetic_key,
    score_and_rank_candidates,
)


class HttpErr(Exception):
    def __init__(self, http_status: int, reason: str) -> None:
        self.http_status = http_status
        self.reason = reason
        super().__init__(reason)


class Stage1FakeSpotify:
    """Fake Spotify Web API supporting search popularity/albums + library endpoints + devices."""

    def __init__(
        self,
        tracks_by_query: dict[str, list[dict]] | None = None,
        default_tracks: list[dict] | None = None,
        top_tracks: list[dict] | None = None,
        top_artists: list[dict] | None = None,
        recent_tracks: list[dict] | None = None,
        saved_tracks: list[dict] | None = None,
        recent_error: Exception | None = None,
        devices: list[dict] | None = None,
    ) -> None:
        self.tracks_by_query = tracks_by_query or {}
        self.default_tracks = default_tracks or []
        self.top_tracks = top_tracks or []
        self.top_artists = top_artists or []
        self.recent_tracks = recent_tracks or []
        self.saved_tracks = saved_tracks or []
        self.recent_error = recent_error
        self._devices = (
            devices
            if devices is not None
            else [{"id": "pc_dev", "name": "Laptop", "type": "Computer", "is_active": True}]
        )
        self.searches: list[str] = []
        self.playback_calls: list[tuple[str | None, list[str] | None]] = []

    def current_user_top_artists(self, limit: int = 20) -> dict:
        return {"items": self.top_artists[:limit]}

    def search(self, q: str, type: str = "track", limit: int = 10) -> dict:
        self.searches.append(q)
        if q in self.tracks_by_query:
            return {"tracks": {"items": self.tracks_by_query[q][:limit]}}
        return {"tracks": {"items": self.default_tracks[:limit]}}

    def devices(self) -> dict:
        return {"devices": list(self._devices)}

    def current_user(self) -> dict:
        return {"display_name": "Boss", "product": "premium"}

    def current_user_top_tracks(self, limit: int = 50) -> dict:
        return {"items": self.top_tracks[:limit]}

    def current_user_recently_played(self, limit: int = 50) -> dict:
        if self.recent_error is not None:
            raise self.recent_error
        return {"items": [{"track": t} for t in self.recent_tracks[:limit]]}

    def current_user_saved_tracks(self, limit: int = 50) -> dict:
        return {"items": [{"track": t} for t in self.saved_tracks[:limit]]}

    def start_playback(self, device_id: str | None = None, uris: list[str] | None = None) -> None:
        self.playback_calls.append((device_id, list(uris) if uris is not None else None))


def _starboy_fixture() -> list[dict]:
    return [
        {
            "id": "sb_slow",
            "uri": "spotify:track:sb_slow",
            "name": "Starboy (Slowed & Reverb)",
            "artists": [{"name": "EditMaster"}],
            "album": {"name": "TikTok Edits"},
            "popularity": 85,
        },
        {
            "id": "sb_karaoke",
            "uri": "spotify:track:sb_karaoke",
            "name": "Starboy (Karaoke Version)",
            "artists": [{"name": "Karaoke Kings"}],
            "album": {"name": "Originally Performed by The Weeknd"},
            "popularity": 60,
        },
        {
            "id": "sb_lofi",
            "uri": "spotify:track:sb_lofi",
            "name": "Starboy - Lofi Instrumental",
            "artists": [{"name": "Chill Tribute"}],
            "album": {"name": "Beats"},
            "popularity": 65,
        },
        {
            "id": "sb_remix",
            "uri": "spotify:track:sb_remix",
            "name": "Starboy - Kygo Remix",
            "artists": [{"name": "The Weeknd"}, {"name": "Kygo"}],
            "album": {"name": "Starboy Remixes"},
            "popularity": 72,
        },
        {
            "id": "sb_orig",
            "uri": "spotify:track:sb_orig",
            "name": "Starboy",
            "artists": [{"name": "The Weeknd"}, {"name": "Daft Punk"}],
            "album": {"name": "Starboy"},
            "popularity": 94,
        },
    ]


def _lost_in_fire_fixture() -> list[dict]:
    return [
        {
            "id": "lf_cover",
            "uri": "spotify:track:lf_cover",
            "name": "Lost in the Fire (Acoustic Cover)",
            "artists": [{"name": "Some Cover Band"}],
            "album": {"name": "Tribute Hits"},
            "popularity": 50,
        },
        {
            "id": "lf_orig",
            "uri": "spotify:track:lf_orig",
            "name": "Lost in the Fire (feat. The Weeknd)",
            "artists": [{"name": "Gesaffelstein"}, {"name": "The Weeknd"}],
            "album": {"name": "Hyperion"},
            "popularity": 89,
        },
    ]


def _kangna_fixture() -> list[dict]:
    return [
        {
            "id": "kg_remix",
            "uri": "spotify:track:kg_remix",
            "name": "Kangna Tera Ni - DJ Slowed Mix",
            "artists": [{"name": "DJ Bootleg"}],
            "album": {"name": "Mixes"},
            "popularity": 45,
        },
        {
            "id": "kg_orig",
            "uri": "spotify:track:kg_orig",
            "name": "Kangna Tera Ni",
            "artists": [{"name": "Dr Zeus"}, {"name": "Master Rakesh"}],
            "album": {"name": "Unda Da Influence"},
            "popularity": 74,
        },
    ]


def _make_stage1_env(tmp_path: Path, sp: Stage1FakeSpotify, *, aliases: dict[str, str] | None = None):
    cfg = JarviceConfig()
    cfg.data_dir = tmp_path / "data"
    cfg.logs_dir = tmp_path / "logs"
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    cfg.logs_dir.mkdir(parents=True, exist_ok=True)
    cfg.music = MusicConfig(
        provider_order=["spotify_api", "spotify_uri", "youtube"],
        spotify_client_id="public-test-client-id",
        redirect_uri="http://127.0.0.1:8888/callback",
        device_wait_s=0.1,
        aliases=aliases or {},
    )
    (cfg.data_dir / "spotify_token").write_text('{"access_token": "tok"}', encoding="utf-8")

    apps = AppManager(data_dir=cfg.data_dir, logs_dir=cfg.logs_dir, apps_cfg=cfg.apps, launch_fn=lambda _e: None)
    apps.set_apps([AppEntry(name="Spotify", kind="uwp", target="Spotify!App", exe_hint="spotify")])

    media = MediaManager(
        data_dir=cfg.data_dir,
        app_manager=apps,
        music_cfg=cfg.music,
        send_key_fn=lambda _vk: None,
        uri_launch_fn=lambda _uri: None,
        browser_open_fn=lambda _url: True,
        spotify_client_factory=lambda **_kw: sp,
        yt_search_fn=lambda q, limit: [TrackCandidate(title=q, url="https://youtube.com/watch?v=1", provider="youtube")],
        is_spotify_running_fn=lambda: True,
        sleep_fn=lambda _s: None,
        env_getter=lambda _k: None,
        diag_fn=lambda _line: None,
    )
    registry, context, router = build_router(cfg, app_manager=apps, media_manager=media)
    return cfg, media, router


def _run_session(router, transcripts: list[str | None], idle_after_playback: bool = True) -> list[str]:
    q = list(transcripts)
    stt_q = [t for t in transcripts if t is not None]
    spoken: list[str] = []

    def listen_fn(_t, silence_duration_s=None):
        if not q:
            return None
        nxt = q.pop(0)
        if nxt is None:
            return None
        return CaptureResult(
            audio=np.ones(800, dtype=np.float32) * 0.1,
            sample_rate=16000,
            duration_s=0.05,
            peak_rms=0.1,
            vad_stopped_at=1.0,
            last_speech_at=0.95,
        )

    def stt_fn(_cap):
        txt = stt_q.pop(0) if stt_q else ""
        return STTResult(text=txt, language="en", elapsed_s=0.02, audio_duration_s=0.05)

    def speak_fn(text: str):
        spoken.append(text)
        return TTSResult(backend="fake", synth_s=0.01, playback_started_at=1.0, total_s=0.01)

    run_voice_session(
        router=router,
        listen_fn=listen_fn,
        transcribe_fn=stt_fn,
        speak_fn=speak_fn,
        sleep_fn=lambda _s: None,
        post_tts_delay_s=0.0,
        conversation_window_enabled=True,
        idle_after_playback=idle_after_playback,
    )
    return spoken


def test_starboy_original_beats_slowed_karaoke_lofi_remix() -> None:
    fixtures = _starboy_fixture()

    ranked_default = score_and_rank_candidates("starboy", fixtures)
    assert ranked_default[0].uri == "spotify:track:sb_orig"
    assert ranked_default[0].penalty == 0.0
    assert any(c.penalty >= 45.0 for c in ranked_default[1:])

    # Explicit variant word requested -> NOT penalized
    ranked_slowed = score_and_rank_candidates("starboy slowed", fixtures)
    assert ranked_slowed[0].uri == "spotify:track:sb_slow"

    # Explicit "original" excludes all variant tracks
    ranked_orig = score_and_rank_candidates("starboy original", fixtures)
    assert len(ranked_orig) == 1
    assert ranked_orig[0].uri == "spotify:track:sb_orig"


def test_lost_in_the_fire_accent_tolerant_artist_by_the_weekend(tmp_path: Path) -> None:
    sp = Stage1FakeSpotify(default_tracks=_lost_in_fire_fixture())
    _, _, router = _make_stage1_env(tmp_path, sp)
    spoken = _run_session(router, ["play Lost in the Fire by the weekend", None])
    assert spoken == ["Playing Lost in the Fire by Gesaffelstein and The Weeknd, boss!"]
    assert sp.playback_calls == [("pc_dev", ["spotify:track:lf_orig"])]


def test_kangna_tera_ni_library_phonetic_first_and_restricted_endpoint_tolerance(tmp_path: Path) -> None:
    assert "kngn" in phonetic_key("Kangna Tera Ni")
    sp = Stage1FakeSpotify(
        default_tracks=_kangna_fixture(),
        top_tracks=[
            {
                "id": "kg_orig",
                "uri": "spotify:track:kg_orig",
                "name": "Kangna Tera Ni",
                "artists": [{"name": "Dr Zeus"}, {"name": "Master Rakesh"}],
                "popularity": 74,
            }
        ],
        recent_error=HttpErr(403, "Restricted in Development Mode"),
        saved_tracks=[
            {
                "id": "sb_orig",
                "uri": "spotify:track:sb_orig",
                "name": "Starboy",
                "artists": [{"name": "The Weeknd"}, {"name": "Daft Punk"}],
                "popularity": 94,
            }
        ],
    )
    _, media, router = _make_stage1_env(tmp_path, sp, aliases={})
    # Pre-sync caches top_tracks & saved_tracks in music.db and records recent_error cleanly
    ok_status, status_txt = media.spotify_status()
    assert ok_status is True
    assert "recently_played=restricted" in status_txt
    assert media.store.get_library_stats()["tracks"] == 2

    # Garbled Hinglish transcription ("kangda tera nahi") without aliases still resolves via music.db phonetic match
    spoken = _run_session(router, ["play kangda tera nahi", None])
    assert sp.playback_calls == [("pc_dev", ["spotify:track:kg_orig"])]
    assert "Kangna Tera Ni" in spoken[0]


def test_song_memory_learns_from_not_that_one_and_prefers_chosen_track(tmp_path: Path) -> None:
    sp = Stage1FakeSpotify(
        default_tracks=[
            {
                "id": "v1",
                "uri": "spotify:track:v1",
                "name": "Self Aware",
                "artists": [{"name": "Artist One"}],
                "album": {"name": "Self Aware Album", "album_type": "album"},
                "popularity": 85,
            },
            {
                "id": "v2",
                "uri": "spotify:track:v2",
                "name": "Self Aware",
                "artists": [{"name": "Artist Two"}],
                "album": {"name": "Self Aware Single", "album_type": "single"},
                "popularity": 20,
            },
        ]
    )
    _, media, router = _make_stage1_env(tmp_path, sp)
    spoken1 = _run_session(router, ["play self aware", "not that one", None], idle_after_playback=False)
    assert "Artist One" in spoken1[0]
    assert "Artist Two" in spoken1[1]

    # Second fresh conversation remembers Artist Two URI for "self aware"
    sp.playback_calls.clear()
    router.context.reset_conversation()
    spoken2 = _run_session(router, ["play self aware", None])
    assert sp.playback_calls == [("pc_dev", ["spotify:track:v2"])]
    assert "Artist Two" in spoken2[0]


def test_low_confidence_asks_did_you_mean_and_voice_first_second_and_rejects_fragments(tmp_path: Path) -> None:
    # Candidates pass min_title_score (>= 70) yet stay < 82 title_sim -> LOW CONFIDENCE
    sp = Stage1FakeSpotify(
        default_tracks=[
            {
                "id": "d1",
                "uri": "spotify:track:d1",
                "name": "Alpha Morning Dew",
                "artists": [{"name": "Artist One"}],
                "album": {"name": "Various Hits", "album_type": "compilation"},
                "popularity": 0,
            },
            {
                "id": "d2",
                "uri": "spotify:track:d2",
                "name": "Alpha Morning Cloud",
                "artists": [{"name": "Artist One"}],
                "album": {"name": "Various Hits 2", "album_type": "compilation"},
                "popularity": 0,
            },
        ]
    )
    _, _, router = _make_stage1_env(tmp_path, sp)

    # 1. Fragment phrases never auto-play
    for bad in ("play from my playlist", "play it solo"):
        router.context.reset_conversation()
        spoken_frag = _run_session(router, [bad, None])
        assert spoken_frag == ["Which song, boss?", "No problem."]
        assert sp.playback_calls == []

    # 2. Low confidence asks "Did you mean ...?", "no" offers first/second, "second" plays #2
    router.context.reset_conversation()
    spoken_lc = _run_session(router, ["play Alpha Morning Sunburst", "no", "second", None])
    assert spoken_lc[0] == "Did you mean Alpha Morning Dew by Artist One, boss?"
    assert "first:" in spoken_lc[1].lower()
    assert "second:" in spoken_lc[1].lower()
    assert sp.playback_calls == [("pc_dev", ["spotify:track:d2"])]
    assert "Alpha Morning Cloud" in spoken_lc[2]


def test_blinding_lights_dedupe_album_top_artist_and_tommymuzzic_penalty(tmp_path: Path) -> None:
    bl_items = [
        # Duplicate #1 (single version of Blinding Lights by The Weeknd)
        {
            "id": "bl_wk_single",
            "uri": "spotify:track:bl_wk_single",
            "name": "Blinding Lights",
            "artists": [{"name": "The Weeknd"}],
            "album": {"name": "Blinding Lights (Single)", "album_type": "single"},
            "popularity": 0,
        },
        # Unknown uploader clone with identical title and popularity=0
        {
            "id": "bl_tommy",
            "uri": "spotify:track:bl_tommy",
            "name": "Blinding Lights",
            "artists": [{"name": "TommyMuzzic"}],
            "album": {"name": "Blinding Lights", "album_type": "single"},
            "popularity": 0,
        },
        # Duplicate #2 (album version of Blinding Lights by The Weeknd - should win dedupe!)
        {
            "id": "bl_wk_album",
            "uri": "spotify:track:bl_wk_album",
            "name": "Blinding Lights",
            "artists": [{"name": "The Weeknd"}],
            "album": {"name": "After Hours", "album_type": "album"},
            "popularity": 0,
        },
        {
            "id": "bl_slow",
            "uri": "spotify:track:bl_slow",
            "name": "Blinding Lights (Slowed)",
            "artists": [{"name": "Edits"}],
            "album": {"name": "Slowed", "album_type": "single"},
            "popularity": 0,
        },
        {
            "id": "bl_remix",
            "uri": "spotify:track:bl_remix",
            "name": "Blinding Lights - Remix",
            "artists": [{"name": "DJ X"}],
            "album": {"name": "Remixes", "album_type": "single"},
            "popularity": 0,
        },
    ]

    # Direct ranking verification
    ranked = score_and_rank_candidates(
        "blinding lights",
        bl_items,
        top_artists_norm={"the weeknd"},
    )
    assert len(ranked) == 4  # 2 The Weeknd duplicates collapsed into 1
    assert ranked[0].uri == "spotify:track:bl_wk_album"
    assert ranked[0].merged_count == 1
    assert ranked[0].album_type == "album"
    tommy = next(c for c in ranked if c.uri == "spotify:track:bl_tommy")
    assert tommy.uploader_penalty == 30.0

    # Through run_voice_session
    sp = Stage1FakeSpotify(
        default_tracks=bl_items,
        top_artists=[{"id": "wk_id", "name": "The Weeknd", "popularity": 0}],
    )
    _, media, router = _make_stage1_env(tmp_path, sp)
    spoken = _run_session(router, ["play blinding lights", None])
    assert spoken == ["Playing Blinding Lights by The Weeknd, boss!"]
    assert sp.playback_calls == [("pc_dev", ["spotify:track:bl_wk_album"])]


def test_save_your_tears_with_only_montero_refuses_autoplay_and_asks_artist(tmp_path: Path) -> None:
    montero_only = [
        {
            "id": "montero_1",
            "uri": "spotify:track:montero_1",
            "name": "MONTERO (Call Me By Your Name)",
            "artists": [{"name": "Lil Nas X"}],
            "album": {"name": "MONTERO", "album_type": "album"},
            "popularity": 0,
        }
    ]
    real_syt = [
        {
            "id": "syt_wk",
            "uri": "spotify:track:syt_wk",
            "name": "Save Your Tears",
            "artists": [{"name": "The Weeknd"}],
            "album": {"name": "After Hours", "album_type": "album"},
            "popularity": 0,
        }
    ]

    sp = Stage1FakeSpotify(
        tracks_by_query={
            "save your tears": montero_only,
            'track:"save your tears"': montero_only,
            "track:save your tears artist:The Weeknd": real_syt,
        },
        # Even if MONTERO is in library & song_memory, min_title_score=70 must reject it!
        top_tracks=montero_only,
    )
    _, media, router = _make_stage1_env(tmp_path, sp)
    media.store.upsert_library_tracks(montero_only, source_tag="top")
    media.store.save_memory("save your tears", "spotify:track:montero_1", "montero_1", "MONTERO (Call Me By Your Name)", "Lil Nas X")

    # Strict library match rejects MONTERO against "save your tears"
    assert media.store.search_library("save your tears", min_title_score=70.0) == []

    # Debug shows raw subscores (WRatio=85.5 vs strict title_sim=41.9) and HARD STOP
    ok, dbg = media.spotify_debug("save your tears")
    assert ok is True
    assert "WRatio=85.5" in dbg
    assert "full=41.9" in dbg
    assert "HARD STOP" in dbg

    # Voice session refuses to auto-play MONTERO, asks "Should I try YouTube?", treats non-yes as "No problem."
    spoken = _run_session(router, ["play save your tears", "The Weeknd", None])
    assert spoken == ["I couldn't find save your tears, boss. Should I try YouTube?", "No problem."]
    assert sp.playback_calls == []

    # Explicit "play <song> by <artist>" still plays cleanly
    spoken_by = _run_session(router, ["play save your tears by The Weeknd", None])
    assert sp.playback_calls == [("pc_dev", ["spotify:track:syt_wk"])]
    assert spoken_by == ["Playing Save Your Tears by The Weeknd."]

    # Answering "yes" launches YouTube fallback cleanly on a fresh store
    sp.playback_calls.clear()
    _, _, router_yt = _make_stage1_env(tmp_path / "yt_case", sp)
    spoken_yt = _run_session(router_yt, ["play save your tears", "yes", None])
    assert spoken_yt[0] == "I couldn't find save your tears, boss. Should I try YouTube?"
    assert "youtube" in spoken_yt[1].lower()


def test_open_spotify_and_play_we_can_voice_session_no_crash(tmp_path: Path) -> None:
    """Reproduce live bug: 'Open Spotify and play, we can' must not crash on tuple unpack or autoplay wrong song."""
    unrelated = [
        {
            "id": "u1",
            "uri": "spotify:track:u1",
            "name": "We Can't Stop",
            "artists": [{"name": "Miley Cyrus"}],
            "album": {"name": "Bangerz", "album_type": "album"},
            "popularity": 80,
        }
    ]
    sp = Stage1FakeSpotify(
        tracks_by_query={"we can": unrelated, 'track:"we can"': unrelated},
        top_tracks=unrelated,
    )
    _, media, router = _make_stage1_env(tmp_path, sp)
    media.store.upsert_library_tracks(unrelated, source_tag="top")

    spoken = _run_session(router, ["Open Spotify and play, we can", "yes", None])
    assert "hit a snag" not in " ".join(spoken).lower()
    assert sp.playback_calls == []
    assert spoken[0] == "I couldn't find we can, boss. Should I try YouTube?"
    assert "youtube" in spoken[1].lower()


def test_artist_tie_within_threshold_asks_artist_a_or_artist_b(tmp_path: Path) -> None:
    tie_tracks = [
        {
            "id": "ch_1",
            "uri": "spotify:track:ch_1",
            "name": "Changes",
            "artists": [{"name": "Artist Alpha"}],
            "album": {"name": "Changes", "album_type": "single"},
            "popularity": 0,
        },
        {
            "id": "ch_2",
            "uri": "spotify:track:ch_2",
            "name": "Changes",
            "artists": [{"name": "Artist Beta"}],
            "album": {"name": "Changes", "album_type": "single"},
            "popularity": 0,
        },
    ]
    sp = Stage1FakeSpotify(default_tracks=tie_tracks)
    _, _, router = _make_stage1_env(tmp_path, sp)
    spoken = _run_session(router, ["play Changes", "Artist Beta", None])
    assert spoken[0] == "Changes by Artist Alpha, or by Artist Beta, boss?"
    assert sp.playback_calls == [("pc_dev", ["spotify:track:ch_2"])]
    assert "Artist Beta" in spoken[1]


def test_spotify_debug_prints_breakdown_and_does_not_play(tmp_path: Path) -> None:
    sp = Stage1FakeSpotify(default_tracks=_starboy_fixture())
    _, media, _ = _make_stage1_env(tmp_path, sp)
    media.store.upsert_library_tracks([_starboy_fixture()[-1]], source_tag="liked")
    ok, debug_out = media.spotify_debug("starboy")
    assert ok is True
    assert "Starboy" in debug_out
    assert "lib=+22" in debug_out
    assert "var_pen=-" in debug_out
    assert "AUTO-PLAY" in debug_out
    assert sp.playback_calls == []


def test_missing_stage1_scopes_triggers_clean_relogin_diag_instead_of_prompt(tmp_path: Path) -> None:
    class OutdatedAuthCache:
        def get_cached_token(self):
            return {"access_token": "old", "scope": "user-read-playback-state user-modify-playback-state"}

    class OutdatedAuthMgr:
        cache_handler = OutdatedAuthCache()

    sp = Stage1FakeSpotify()
    sp.auth_manager = OutdatedAuthMgr()
    _, media, _ = _make_stage1_env(tmp_path, sp)
    client, diag, spoken = media._get_spotify_client(open_browser=False)
    assert client is None
    assert "run --spotify-login" in (diag or "")
    assert "re-login" in (spoken or "").lower()
