"""Phase 3c regression tests through run_voice_session + real IntentRouter + ToolRegistry."""

from __future__ import annotations

import random
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from jarvice.audio.capture import CaptureResult
from jarvice.audio.stt import STTResult, SongSTT
from jarvice.audio.tts import TTSResult
from jarvice.brain.context import ConversationContext, sanitize_tts_text
from jarvice.brain.intents import IntentRouter
from jarvice.brain.registry import ToolRegistry
from jarvice.brain.session import run_voice_session
from jarvice.config import load_config
from jarvice.main import build_router, get_build_stamp
from jarvice.tools.apps import AppEntry, AppManager
from jarvice.tools.basics import (
    FOLDERID_DESKTOP,
    FOLDERID_PICTURES,
    ScreenshotManager,
    get_known_folder_path,
    register_basic_tools,
)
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


def _make_loaded_turbo(cfg_song, media: MediaManager, turbo_fn):
    class FakeModel:
        def __init__(self, *_a, **_kw):
            pass

        def transcribe(self, audio, **kwargs):
            return turbo_fn(audio, kwargs)

    song_stt = SongSTT(
        cfg_song,
        model_factory=FakeModel,
        known_artists_provider=media.store.get_known_artist_names,
        known_titles_provider=media.store.get_known_title_norms,
        print_fn=lambda _s: None,
    )
    with patch("jarvice.audio.stt.detect_cuda_runtime", return_value=(True, "ok")):
        song_stt._load_sync()
    return song_stt


def _build_env(
    tmp_path: Path,
    sp: Stage1FakeSpotify | None = None,
    *,
    play_before_speak: bool = True,
    artist_aliases: dict[str, str] | None = None,
    events: list[str] | None = None,
):
    cfg = load_config()
    cfg.data_dir = tmp_path / "data"
    cfg.logs_dir = tmp_path / "logs"
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    cfg.logs_dir.mkdir(parents=True, exist_ok=True)
    cfg.music.aliases = {}
    cfg.music.artist_aliases = dict(artist_aliases or {})
    cfg.music.play_before_speak = play_before_speak
    cfg.music.spotify_client_id = "test-client-id"
    cfg.music.device_wait_s = 0.1
    (cfg.data_dir / "spotify_token").write_text('{"access_token": "tok"}', encoding="utf-8")

    launched: list[str] = []

    def _launch(entry: AppEntry) -> None:
        launched.append(entry.name)
        if events is not None:
            events.append(f"launch:{entry.name}")

    apps = AppManager(
        data_dir=cfg.data_dir,
        logs_dir=cfg.logs_dir,
        apps_cfg=cfg.apps,
        launch_fn=_launch,
    )
    apps.set_apps(
        [
            AppEntry(name="Spotify", kind="uwp", target="Spotify!App", exe_hint="spotify"),
            AppEntry(name="Chrome", kind="exe", target="chrome.exe", exe_hint="chrome"),
        ]
    )

    spotify = sp if sp is not None else Stage1FakeSpotify()
    is_running = {"flag": True}

    media = MediaManager(
        data_dir=cfg.data_dir,
        app_manager=apps,
        music_cfg=cfg.music,
        send_key_fn=lambda _vk: None,
        uri_launch_fn=lambda _uri: None,
        browser_open_fn=lambda _url: True,
        spotify_client_factory=lambda **_kw: spotify,
        yt_search_fn=lambda q, limit: [TrackCandidate(title=q, url="https://yt/1", provider="youtube")],
        is_spotify_running_fn=lambda: is_running["flag"],
        sleep_fn=lambda _s: None,
        env_getter=lambda _k: None,
        diag_fn=lambda _line: None,
        rng=random.Random(7),
    )

    desktop_dir = tmp_path / "KnownDesktop"
    pictures_dir = tmp_path / "KnownPictures"
    clipboard_calls: list[Path] = []
    opened_paths: list[Path] = []
    grab_count = {"n": 0}

    def _fake_grab() -> Image.Image:
        grab_count["n"] += 1
        return Image.new("RGB", (8, 8), color=(grab_count["n"] % 255, 10, 20))

    ss_mgr = ScreenshotManager(
        default_dir=None,
        logs_dir=cfg.logs_dir,
        desktop_dir_fn=lambda: desktop_dir,
        pictures_dir_fn=lambda: pictures_dir,
        grab_fn=_fake_grab,
        clipboard_fn=clipboard_calls.append,
        open_path_fn=opened_paths.append,
    )

    registry = ToolRegistry(logs_dir=cfg.logs_dir)
    register_basic_tools(registry, screenshot_manager=ss_mgr)
    register_media_tools(registry, media)
    router = IntentRouter(registry=registry, context=ConversationContext(), user_title="boss!")

    return {
        "cfg": cfg,
        "media": media,
        "router": router,
        "sp": spotify,
        "launched": launched,
        "is_running": is_running,
        "ss_mgr": ss_mgr,
        "desktop_dir": desktop_dir,
        "pictures_dir": pictures_dir,
        "clipboard_calls": clipboard_calls,
        "opened_paths": opened_paths,
        "grab_count": grab_count,
    }


def _drive_session(
    router: IntentRouter,
    turns: list[str | None],
    *,
    song_stt: SongSTT | None = None,
    events: list[str] | None = None,
) -> tuple[list[str], list[str]]:
    caps = [None if t is None else _speech_cap() for t in turns]
    tx = [t for t in turns if t is not None]
    spoken: list[str] = []
    stage_logs: list[str] = []

    def _speak(msg: str) -> TTSResult:
        spoken.append(msg)
        if events is not None:
            events.append(f"speak:{msg}")
        return TTSResult("pyttsx3", 0.05, 1.0, 0.12)

    run_voice_session(
        router=router,
        listen_fn=lambda *_a, **_kw: caps.pop(0) if caps else None,
        transcribe_fn=lambda _c: STTResult(text=tx.pop(0), language="en", elapsed_s=0.10, audio_duration_s=0.10),
        speak_fn=_speak,
        sleep_fn=lambda _s: None,
        song_stt=song_stt,
        stage_log_fn=stage_logs.append,
    )
    return spoken, stage_logs


def test_phase3c_play_detection_exact_transcripts_prelaunch_and_turbo(tmp_path: Path) -> None:
    self_aware = {
        "id": "sa1",
        "uri": "spotify:track:sa1",
        "name": "Self Aware",
        "artists": [{"name": "Qveen Herby"}],
        "popularity": 75,
        "album": {"name": "Self Aware", "album_type": "album"},
    }
    choo_lo = {
        "id": "cl1",
        "uri": "spotify:track:cl1",
        "name": "Choo Lo",
        "artists": [{"name": "The Local Train"}],
        "popularity": 80,
        "album": {"name": "Aalas Ka Pedh", "album_type": "album"},
    }
    sp = Stage1FakeSpotify(default_tracks=[self_aware, choo_lo])
    env = _build_env(tmp_path, sp)
    router = env["router"]
    media = env["media"]
    cfg = env["cfg"]
    env["is_running"]["flag"] = False

    # Turbo counters verify pass 2 executes for every exact transcript
    turbo_calls = {"n": 0, "reply": "Self Aware"}

    def _turbo_fn(_a, _k):
        turbo_calls["n"] += 1
        return ([SimpleNamespace(text=turbo_calls["reply"], no_speech_prob=0.0, avg_logprob=-0.1)], None)

    turbo = _make_loaded_turbo(cfg.song_stt, media, _turbo_fn)

    # 1. "pens, Spotify and play, self-aware" -> pre-launches Spotify, runs turbo, plays Self Aware
    spoken1, logs1 = _drive_session(router, ["pens, Spotify and play, self-aware", None], song_stt=turbo)
    assert turbo_calls["n"] == 1
    assert "Spotify" in env["launched"]
    assert sp.playback_calls[-1] == ("pc_dev", ["spotify:track:sa1"])
    assert spoken1 == ["Playing Self Aware by Qveen Herby, boss!"]
    assert "| tts 0.12s]" in logs1[0]

    # 2. "opens, Spotify and play a self-aware." -> matches <anything> Spotify and play X, runs turbo, plays Self Aware
    router.context.reset_conversation()
    media.clear_search_cache()
    sp.playback_calls.clear()
    turbo_calls["reply"] = "a self aware"
    spoken2, _ = _drive_session(router, ["opens, Spotify and play a self-aware.", None], song_stt=turbo)
    assert turbo_calls["n"] == 2
    assert sp.playback_calls[-1] == ("pc_dev", ["spotify:track:sa1"])
    assert spoken2 == ["Playing Self Aware by Qveen Herby, boss!"]

    # 3. "Now play 2-lo" -> strips leading "Now", runs turbo -> turbo "Choo Lo" plays Choo Lo by The Local Train
    router.context.reset_conversation()
    media.clear_search_cache()
    turbo_calls["reply"] = "Choo Lo"
    spoken3, _ = _drive_session(router, ["Now play 2-lo", None], song_stt=turbo)
    assert turbo_calls["n"] == 3
    assert sp.playback_calls[-1] == ("pc_dev", ["spotify:track:cl1"])
    assert spoken3 == ["Playing Choo Lo by The Local Train, boss!"]

    # 4. "Now play through the local train" -> strips "Now", runs turbo -> turbo "Choo Lo by The Local Train" plays it
    router.context.reset_conversation()
    media.clear_search_cache()
    turbo_calls["reply"] = "Choo Lo by The Local Train"
    spoken4, _ = _drive_session(router, ["Now play through the local train", None], song_stt=turbo)
    assert turbo_calls["n"] == 4
    assert sp.playback_calls[-1] == ("pc_dev", ["spotify:track:cl1"])
    assert spoken4 == ["Playing Choo Lo by The Local Train, boss!"]

    # 5. Any transcript containing "spotify" that fails to parse still pre-launches Spotify & runs turbo
    router.context.reset_conversation()
    media._last_prelaunch_at = 0.0
    env["launched"].clear()
    turbo_calls["reply"] = "Self Aware"
    spoken5, _ = _drive_session(router, ["hmm spotify mumble blur", None], song_stt=turbo)
    assert turbo_calls["n"] == 5
    assert "Spotify" in env["launched"]
    assert spoken5 == ["Playing Self Aware by Qveen Herby, boss!"]


def test_phase3c_artist_requests_and_disambiguation_reproduction(tmp_path: Path) -> None:
    starboy = {
        "id": "sb1",
        "uri": "spotify:track:sb1",
        "name": "Starboy",
        "artists": [{"name": "The Weeknd"}],
        "popularity": 92,
        "album": {"name": "Starboy", "album_type": "album"},
    }
    lost_fire = {
        "id": "lf1",
        "uri": "spotify:track:lf1",
        "name": "Lost in the Fire (feat. The Weeknd)",
        "artists": [{"name": "Gesaffelstein"}, {"name": "The Weeknd"}],
        "popularity": 88,
        "album": {"name": "Hyperion", "album_type": "album"},
    }
    sp = Stage1FakeSpotify(default_tracks=[starboy, lost_fire])

    # Verify artist_top_tracks is NEVER required or called
    def _no_top_tracks(*_a, **_kw):
        raise AssertionError("artist_top_tracks must never be called")

    sp.artist_top_tracks = _no_top_tracks

    env = _build_env(
        tmp_path,
        sp,
        artist_aliases={"the weekend": "The Weeknd", "weekend": "The Weeknd", "the weekened": "The Weeknd"},
    )
    media = env["media"]
    router = env["router"]
    media.store.upsert_library_tracks([starboy], source_tag="top")
    media.store.upsert_top_artists([{"id": "art_wk", "name": "The Weeknd", "popularity": 95}])

    # 1. Explicit & implicit artist requests resolve fuzzy/phonetic/alias & play top library track
    for cmd in ("play any weekend song", "play something by the weekened", "songs by The Weeknd", "play The Weeknd"):
        router.context.reset_conversation()
        sp.playback_calls.clear()
        spoken, _ = _drive_session(router, [cmd, None])
        assert sp.playback_calls == [("pc_dev", ["spotify:track:sb1"])]
        assert spoken == ["Playing Starboy by The Weeknd, boss!"]

    # 2. Exact reproduction: after a question for "play any weekend song" (when no library track was cached yet),
    # answering "launched in the fire the weekend" plays Lost in the Fire by The Weeknd!
    env2 = _build_env(tmp_path / "repro", Stage1FakeSpotify(default_tracks=[lost_fire]))
    env2["media"].store.upsert_top_artists([{"id": "art_wk", "name": "The Weeknd", "popularity": 95}])
    env2["media"].store.upsert_library_tracks([lost_fire], source_tag="liked")
    # Simulate spotify-only ambiguous response when searching raw phrase without library shortcut by mocking
    # _play_artist_request on the first turn ONLY to yield a 2-option disambiguation question for "play any weekend song":
    r2 = env2["router"]
    env2["sp"].default_tracks = [
        {"id": "x1", "uri": "spotify:track:x1", "name": "Weekend Song A", "artists": [{"name": "Artist One"}], "popularity": 10},
        {"id": "x2", "uri": "spotify:track:x2", "name": "Weekend Song B", "artists": [{"name": "Artist Two"}], "popularity": 10},
        lost_fire,
    ]
    with patch.object(
        env2["media"],
        "_play_artist_request",
        side_effect=lambda *a, **kw: env2["media"]._offer_voice_candidates(
            [
                TrackCandidate(title="Weekend Vibe ($pecial) 🔥", artist="Artist One, Artist Feature", uri="spotify:track:x1", track_id="x1"),
                TrackCandidate(title="After Weekend [Mix]", artist="Artist Two, Other", uri="spotify:track:x2", track_id="x2"),
            ],
            "any weekend song",
        ),
    ):
        spoken_repro, _ = _drive_session(r2, ["play any weekend song", "launched in the fire the weekend", None])

    assert "$" not in spoken_repro[0] and "🔥" not in spoken_repro[0] and "[" not in spoken_repro[0]
    assert "Artist Feature" not in spoken_repro[0] and "Other" not in spoken_repro[0]
    assert env2["sp"].playback_calls == [("pc_dev", ["spotify:track:lf1"])]
    assert spoken_repro[-1] == "Playing Lost in the Fire by Gesaffelstein and The Weeknd."  # Phase 7 G: requested featured artist kept


def test_phase3c_disambiguation_options_other_one_and_failed_try_to_confirm_top(tmp_path: Path) -> None:
    tie_tracks = [
        {
            "id": "c1",
            "uri": "spotify:track:c1",
            "name": "Ca$h [Live] 😎",
            "artists": [{"name": "Alpha Artist"}, {"name": "Second Featured"}],
            "album": {"name": "A1", "album_type": "single"},
            "popularity": 0,
        },
        {
            "id": "c2",
            "uri": "spotify:track:c2",
            "name": "Ca$h [Live] 😎",
            "artists": [{"name": "Beta Artist"}, {"name": "Third Featured"}],
            "album": {"name": "A2", "album_type": "single"},
            "popularity": 0,
        },
    ]
    assert sanitize_tts_text("Ca$h [Live] 😎 (feat. X)") == "CaSh Live feat. X"

    # 1. "the other one" selects option #2, only FIRST artist shown, TTS-safe
    env1 = _build_env(tmp_path / "opt", Stage1FakeSpotify(default_tracks=tie_tracks))
    spoken1, _ = _drive_session(env1["router"], ["play Cash", "the other one", None])
    assert "Second Featured" not in spoken1[0] and "Third Featured" not in spoken1[0]
    assert "$" not in spoken1[0] and "[" not in spoken1[0] and "😎" not in spoken1[0]
    assert env1["sp"].playback_calls == [("pc_dev", ["spotify:track:c2"])]
    assert "Beta Artist" in spoken1[1]

    # 2. Failed try -> NEVER "Say one of the artist names.", offers "Should I play X by Y?", "yes" plays
    env2 = _build_env(tmp_path / "yes", Stage1FakeSpotify(default_tracks=tie_tracks))
    spoken2, _ = _drive_session(env2["router"], ["play Cash", "mumble unrelated noise", "yes", None])
    assert "Say one of the artist names" not in " ".join(spoken2)
    assert spoken2[1].startswith("Should I play CaSh Live by Alpha Artist?")
    assert env2["sp"].playback_calls == [("pc_dev", ["spotify:track:c1"])]

    # 3. Failed try -> "Should I play X by Y?", "no" or silence cancels cleanly
    env3 = _build_env(tmp_path / "no", Stage1FakeSpotify(default_tracks=tie_tracks))
    spoken3, _ = _drive_session(env3["router"], ["play Cash", "hmm garbled", "no", None])
    assert env3["sp"].playback_calls == []
    assert spoken3[-1] == "No problem."

    env4 = _build_env(tmp_path / "sil", Stage1FakeSpotify(default_tracks=tie_tracks))
    spoken4, _ = _drive_session(env4["router"], ["play Cash", "hmm garbled", None])
    assert env4["sp"].playback_calls == []
    assert spoken4[-1] == "No problem."


def test_phase3c_screenshot_rules_session_and_known_folders(tmp_path: Path) -> None:
    # Known folder API returns real existing directories on Windows (never guessed Home paths)
    desktop_real = get_known_folder_path(FOLDERID_DESKTOP)
    pictures_real = get_known_folder_path(FOLDERID_PICTURES)
    assert desktop_real.is_dir() and pictures_real.is_dir()

    env = _build_env(tmp_path)
    router = env["router"]

    # 1. Capture once -> saves to Pictures\Jarvice Screenshots & remembers last_screenshot_path
    spoken_cap, _ = _drive_session(router, ["take a screenshot", None])
    assert env["grab_count"]["n"] == 1
    assert "Pictures" in spoken_cap[0]
    first_shot = env["ss_mgr"].last_screenshot_path
    assert first_shot is not None and first_shot.exists()

    # 2. Exact transcript: "Can you send this screenshot to chargegbt?" -> NO new capture, logs unmatched.log
    router.context.reset_conversation()
    spoken_send, _ = _drive_session(router, ["Can you send this screenshot to chargegbt?", None])
    assert env["grab_count"]["n"] == 1
    assert spoken_send == ["I can't send files yet, boss. I can copy it to the clipboard."]
    assert "chargegbt" in (env["cfg"].logs_dir / "unmatched.log").read_text(encoding="utf-8")

    # 3. Exact transcript: "Save the screenshot to my desktop" -> copies LAST file to Desktop, NO new capture
    router.context.reset_conversation()
    spoken_save, _ = _drive_session(router, ["Save the screenshot to my desktop", None])
    assert env["grab_count"]["n"] == 1
    assert spoken_save == ["Screenshot saved to your Desktop, boss!"] or spoken_save == ["Screenshot saved to your Desktop."]
    assert "Desktop" in spoken_save[0]
    saved_desktop = env["desktop_dir"] / first_shot.name
    assert saved_desktop.exists()

    # 4. Copy / open / open folder / delete NEVER capture a new screenshot
    router.context.reset_conversation()
    spoken_ops, _ = _drive_session(
        router,
        ["copy the screenshot", "open the screenshot", "open the screenshots folder", "delete the screenshot", None],
    )
    assert env["grab_count"]["n"] == 1
    assert len(env["clipboard_calls"]) == 1
    assert len(env["opened_paths"]) == 2
    assert "clipboard" in spoken_ops[0].lower()

    # 5. Exact transcript: "take a screenshot and save it to my desktop" -> captures straight into Desktop
    router.context.reset_conversation()
    spoken_direct, _ = _drive_session(router, ["take a screenshot and save it to my desktop", None])
    assert env["grab_count"]["n"] == 2
    assert "Desktop" in spoken_direct[0]
    assert env["ss_mgr"].last_screenshot_path is not None
    assert env["ss_mgr"].last_screenshot_path.parent == env["desktop_dir"]


def test_phase3c_play_before_speak_order_and_single_spotify_search_cache(tmp_path: Path) -> None:
    sa = {
        "id": "sa1",
        "uri": "spotify:track:sa1",
        "name": "Self Aware",
        "artists": [{"name": "Qveen Herby"}],
        "popularity": 80,
        "album": {"name": "Self Aware", "album_type": "album"},
    }
    events: list[str] = []

    class TrackingSpotify(Stage1FakeSpotify):
        def start_playback(self, device_id=None, uris=None):
            events.append("start_playback")
            super().start_playback(device_id=device_id, uris=uris)

    # 1. Default play_before_speak=True: start_playback runs BEFORE speak
    sp1 = TrackingSpotify(default_tracks=[sa])
    env1 = _build_env(tmp_path / "pbs_true", sp1, play_before_speak=True, events=events)
    _drive_session(env1["router"], ["play self aware", None], events=events)
    assert events.index("start_playback") < next(i for i, e in enumerate(events) if e.startswith("speak:"))

    # 2. play_before_speak=False: speak runs BEFORE start_playback
    events.clear()
    sp2 = TrackingSpotify(default_tracks=[sa])
    env2 = _build_env(tmp_path / "pbs_false", sp2, play_before_speak=False, events=events)
    _drive_session(env2["router"], ["play self aware", None], events=events)
    assert next(i for i, e in enumerate(events) if e.startswith("speak:")) < events.index("start_playback")

    # 3. Single Spotify search per unique query string across comparison + playback (cached by normalized query)
    sp3 = Stage1FakeSpotify(default_tracks=[sa])
    env3 = _build_env(tmp_path / "cache", sp3)
    turbo = _make_loaded_turbo(
        env3["cfg"].song_stt,
        env3["media"],
        lambda _a, _k: ([SimpleNamespace(text="Self Aware", no_speech_prob=0.0, avg_logprob=-0.1)], None),
    )
    _drive_session(env3["router"], ["opens, Spotify and play a self-aware.", None], song_stt=turbo)
    # Normalized query search ("self-aware" / "Self Aware") executes only ONCE across compare & play_music
    exact_q_calls = [q for q in sp3.searches if q.lower().replace("-", " ") == "self aware"]
    assert len(exact_q_calls) == 1
    assert len(sp3.searches) <= 3

    # Build stamp still works cleanly
    stamp = get_build_stamp(Path(r"C:\Users\user!\Desktop\jarvice"))
    assert "v0.1.0" in stamp and "src_mtime=" in stamp
