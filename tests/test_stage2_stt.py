"""Stage 2 unit tests: CUDA DLL paths, CPU fallback on error/OOM, idle/hibernate unload, and bench helpers."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from jarvice.audio.capture import CaptureResult
from jarvice.audio.stt import (
    MAX_WHISPER_PROMPT_TOKENS,
    WhisperSTT,
    cap_whisper_prompt_and_hotwords,
    detect_cuda_runtime,
    register_cuda_dll_paths,
)
from jarvice.config import JarviceConfig, STTConfig, load_config
from jarvice.tools.music_store import MusicStore, devanagari_to_roman, normalize_hinglish_comparison
from scripts.bench_stt import (
    BenchRow,
    DEFAULT_STAGE2_MATRIX,
    V2ModelSummary,
    compute_clip_quality_metrics,
    decide_v2_winner,
    is_cuda_vram_safe,
    load_wav_16k,
    make_beep_only_buffer,
    most_common_transcript,
    parse_args,
    prompt_select_10_titles,
    recommend_winner,
    record_samples_v2,
    run_benchmark_v2,
    save_wav_16k,
    score_transcript,
    suggest_v2_titles,
)


def test_requirements_separation_and_config_defaults() -> None:
    root = Path(__file__).resolve().parent.parent
    # Phase 4.5: the CPU-only base set lives in requirements-lite.txt (requirements.txt is now the full alias).
    base_reqs = (root / "requirements-lite.txt").read_text(encoding="utf-8").lower()
    gpu_reqs = (root / "requirements-gpu.txt").read_text(encoding="utf-8").lower()
    assert "nvidia-cublas" not in base_reqs
    assert "nvidia-cudnn" not in base_reqs
    assert "nvidia-cublas-cu12==" in gpu_reqs
    assert "nvidia-cudnn-cu12==" in gpu_reqs

    cfg = load_config()
    # Running assistant must remain unchanged on CPU base.en int8 during Stage 2
    assert cfg.stt.model == "base.en"
    assert cfg.stt.device == "cpu"
    assert cfg.stt.compute_type == "int8"
    assert cfg.stt.unload_when_idle_minutes == 0.0


def test_register_cuda_dll_paths_handles_exclamation_path() -> None:
    dirs = register_cuda_dll_paths()
    assert isinstance(dirs, list)
    ok, msg = detect_cuda_runtime()
    assert isinstance(ok, bool)
    assert isinstance(msg, str) and len(msg) > 0


def test_cuda_load_error_falls_back_to_cpu_base_en_without_crashing() -> None:
    calls: list[tuple[str, str, str]] = []

    class FakeModel:
        def __init__(self, model: str, device: str, compute_type: str, cpu_threads: int = 4):
            calls.append((model, device, compute_type))
            if device == "cuda":
                raise RuntimeError("Library cublas64_12.dll is not found or CUDA out of memory")

        def transcribe(self, audio, **kwargs):
            class Seg:
                text = "save your tears"

            class Info:
                language = "en"

            return [Seg()], Info()

    stt_cfg = STTConfig(model="large-v3-turbo", device="cuda", compute_type="int8_float16")
    stt = WhisperSTT(stt_cfg, model_factory=FakeModel)

    with patch("jarvice.audio.stt.detect_cuda_runtime", return_value=(True, "ok")):
        res = stt.transcribe(np.ones(1600, dtype=np.float32) * 0.1, sample_rate=16000)

    assert res.text == "save your tears"
    assert stt.fallback_used is True
    assert stt.active_model == "base.en"
    assert stt.active_device == "cpu"
    assert stt.active_compute_type == "int8"
    assert calls == [("large-v3-turbo", "cuda", "int8_float16"), ("base.en", "cpu", "int8")]


def test_cuda_runtime_oom_during_transcribe_falls_back_cleanly() -> None:
    class OOMDuringTranscribeModel:
        def __init__(self, model: str, device: str, compute_type: str, cpu_threads: int = 4):
            self.device = device

        def transcribe(self, audio, **kwargs):
            if self.device == "cuda":
                raise RuntimeError("CUDA failed with error out of memory")

            class Seg:
                text = "blinding lights"

            class Info:
                language = "en"

            return [Seg()], Info()

    stt_cfg = STTConfig(model="medium", device="cuda", compute_type="int8")
    stt = WhisperSTT(stt_cfg, model_factory=OOMDuringTranscribeModel)

    with patch("jarvice.audio.stt.detect_cuda_runtime", return_value=(True, "ok")):
        res = stt.transcribe(np.ones(1600, dtype=np.float32) * 0.1, sample_rate=16000)

    assert res.text == "blinding lights"
    assert stt.fallback_used is True
    assert stt.active_device == "cpu"
    assert stt.active_model == "base.en"


def test_idle_unload_and_hibernate_hooks_and_yaml_override(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("stt_unload_when_idle_minutes: 10\n", encoding="utf-8")
    cfg = load_config(cfg_file)
    assert cfg.stt.unload_when_idle_minutes == 10.0

    created = []

    class DummyModel:
        def __init__(self, model: str, device: str, compute_type: str, cpu_threads: int = 4):
            created.append((model, device, compute_type))

        def transcribe(self, audio, **kwargs):
            class Info:
                language = "en"

            return [], Info()

    stt = WhisperSTT(cfg.stt, model_factory=DummyModel)
    stt.load()
    assert stt._model is not None

    # Not idle long enough -> stays loaded
    assert stt.maybe_unload_if_idle(now=stt.last_used_at + 100.0) is False
    assert stt._model is not None

    # Past 10 minutes idle -> unloads cleanly
    assert stt.maybe_unload_if_idle(now=stt.last_used_at + 601.0) is True
    assert stt._model is None

    # Reload & test Phase 7 hibernate hook
    stt.reload()
    assert stt._model is not None
    stt.on_hibernate_change(True)
    assert stt._model is None
    assert len(created) == 2


def test_bench_script_wav_roundtrip_scoring_and_recommendation(tmp_path: Path) -> None:
    wav_path = tmp_path / "beep.wav"
    buf = make_beep_only_buffer(total_s=1.0)
    save_wav_16k(wav_path, buf)
    loaded = load_wav_16k(wav_path)
    assert loaded.size == buf.size

    sc_good = score_transcript("Starboy", "Starboy")
    assert sc_good["match_score"] == 100.0
    assert sc_good["is_wrong"] is False

    sc_bad = score_transcript("unrelated phrase", "Starboy")
    assert sc_bad["is_wrong"] is True

    assert is_cuda_vram_safe(3100.0) is True
    assert is_cuda_vram_safe(3400.0) is False

    r_cpu = BenchRow(model="base.en", device="cpu", compute_type="int8", lang_label="en+hotwords", avg_match=70.0, errors_out_of_10=4, warm_latency_s=1.2)
    r_med = BenchRow(model="medium", device="cuda", compute_type="int8_float16", lang_label="en+hotwords", avg_match=85.0, errors_out_of_10=2, warm_latency_s=0.45, peak_vram_mib=1850.0)
    r_turbo = BenchRow(model="large-v3-turbo", device="cuda", compute_type="int8", lang_label="en+hotwords", avg_match=94.0, errors_out_of_10=0, warm_latency_s=0.38, peak_vram_mib=2100.0)
    winner = recommend_winner([r_cpu, r_med, r_turbo])
    assert winner is r_turbo


def test_whisper_prompt_cap_stays_within_100_tokens() -> None:
    huge_items = [f"Track Name {i}, Artist {i}" for i in range(100)]
    raw_hw = ", ".join(huge_items)
    raw_prompt = f"Songs and artists: {raw_hw}."

    capped_prompt, capped_hw, tok_total = cap_whisper_prompt_and_hotwords(
        raw_prompt, raw_hw, max_tokens=MAX_WHISPER_PROMPT_TOKENS
    )
    assert tok_total <= MAX_WHISPER_PROMPT_TOKENS
    assert capped_prompt
    assert capped_hw
    assert len(capped_hw) < len(raw_hw)


def test_whisper_stt_applies_prompt_cap_before_transcribe() -> None:
    seen_kwargs: dict = {}

    class CapturingModel:
        def __init__(self, *_args, **_kwargs):
            pass

        def transcribe(self, audio, **kwargs):
            seen_kwargs.update(kwargs)
            return [], type("Info", (), {"language": "en"})()

    long_prompt = "Songs and artists: " + ", ".join(f"Song Title {i}" for i in range(120))
    long_hw = ", ".join(f"Artist {i}" for i in range(120))
    stt = WhisperSTT(
        STTConfig(
            model="base.en",
            device="cpu",
            compute_type="int8",
            initial_prompt=long_prompt,
            hotwords=long_hw,
        ),
        model_factory=CapturingModel,
    )
    stt.transcribe(np.ones(1600, dtype=np.float32) * 0.1, sample_rate=16000)

    total_est = len((seen_kwargs.get("initial_prompt", "") + " " + seen_kwargs.get("hotwords", "")).split())
    assert seen_kwargs.get("initial_prompt")
    assert seen_kwargs.get("hotwords")
    assert total_est <= MAX_WHISPER_PROMPT_TOKENS


def test_devanagari_to_roman_and_hinglish_scoring_and_tracks_ok() -> None:
    # Hindi/Devanagari output for "Tum Hi Ho by Arijit Singh" / "Tauba Tauba by Karan Aujla"
    rom_thh = devanagari_to_roman("तुम ही हो बाय अरिजीत सिंह")
    norm_tx = normalize_hinglish_comparison(rom_thh)
    norm_gt = normalize_hinglish_comparison("Tum Hi Ho by Arijit Singh")
    assert "tum" in norm_tx and "arij" in norm_tx
    sc_hindi = score_transcript("तुम ही हो बाय अरिजीत सिंह", "Tum Hi Ho by Arijit Singh")
    assert sc_hindi["match_score"] >= 80.0

    # clip_01 ("none") with empty transcript scores 100 and track_ok=True
    sc_sil = score_transcript("", "none")
    assert sc_sil["track_ok"] is True

    # Default benchmark matrix has exactly the 3 Stage 2 re-run targets (no medium/large-v3)
    names = [m for m, _, _, _ in DEFAULT_STAGE2_MATRIX]
    assert names == ["base.en", "small", "large-v3-turbo"]


def test_v2_suggest_titles_and_selection_parser(tmp_path: Path) -> None:
    store = MusicStore(tmp_path / "music.db")
    tracks = [
        {"id": "0", "uri": "spotify:track:0", "name": "Tu", "artists": [{"name": "Talwiinder"}], "popularity": 95},
        {"id": "1", "uri": "spotify:track:1", "name": "Some Pop Song", "artists": [{"name": "Artist A"}], "popularity": 90},
        {"id": "2", "uri": "spotify:track:2", "name": "Tauba Tauba", "artists": [{"name": "Karan Aujla"}], "popularity": 50},
        {"id": "3", "uri": "spotify:track:3", "name": "Kangana Tera Ni", "artists": [{"name": "Abeer Arora"}], "popularity": 40},
        {"id": "4", "uri": "spotify:track:4", "name": "Save Your Tears", "artists": [{"name": "The Weeknd"}], "popularity": 80},
        {"id": "5", "uri": "spotify:track:5", "name": "Tum Hi Ho", "artists": [{"name": "Arijit Singh"}], "popularity": 70},
        {"id": "6", "uri": "spotify:track:6", "name": "Brown Munde", "artists": [{"name": "AP Dhillon"}], "popularity": 60},
        {"id": "7", "uri": "spotify:track:7", "name": "Kun Faya Kun", "artists": [{"name": "A.R. Rahman"}], "popularity": 65},
    ] + [
        {"id": f"e{i}", "uri": f"spotify:track:e{i}", "name": f"Track {i}", "artists": [{"name": f"Singer {i}"}], "popularity": i}
        for i in range(10, 22)
    ]
    store.upsert_library_tracks(tracks, source_tag="top")

    offered = suggest_v2_titles(store, limit=15)
    assert len(offered) == 15
    # Priority requested tracks appear first
    first6 = " | ".join(offered[:6]).lower()
    for kw in ("tauba tauba", "tum hi ho", "kangana tera ni", "brown munde", "kun faya kun", "save your tears"):
        assert kw in first6

    answers = iter(["1-8, Custom Hindi Song, Custom English Track"])
    picked = prompt_select_10_titles(offered, num_titles=10, input_fn=lambda _p="": next(answers))
    assert len(picked) == 10
    assert picked[-2:] == ["Custom Hindi Song", "Custom English Track"]


def test_v2_clip_quality_metrics_flags_all_three_conditions() -> None:
    sr = 16000
    t = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)

    # Clean clip: 0.4s quiet pre-roll + 1.6s clean 440 Hz tone at peak=0.45
    clean = np.zeros_like(t)
    clean[int(0.4 * sr) :] = 0.45 * np.sin(2.0 * np.pi * 440.0 * t[int(0.4 * sr) :])
    q_clean = compute_clip_quality_metrics(clean, sample_rate=sr)
    assert q_clean["is_low_quality"] is False
    assert q_clean["quality_flags"] == []
    assert q_clean["snr_db"] >= 15.0

    # Quiet peak < 0.1
    quiet = clean * 0.1
    q_quiet = compute_clip_quality_metrics(quiet, sample_rate=sr)
    assert q_quiet["is_low_quality"] is True
    assert "low_peak(<0.1)" in q_quiet["quality_flags"]

    # Clipping > 1%
    clipped = clean.copy()
    clipped[int(0.5 * sr) : int(1.0 * sr)] = 1.0
    q_clip = compute_clip_quality_metrics(clipped, sample_rate=sr)
    assert q_clip["is_low_quality"] is True
    assert "clipping(>1%)" in q_clip["quality_flags"]

    # Low SNR < 15 dB
    rng = np.random.default_rng(7)
    noisy = (0.12 * rng.normal(size=t.size) + 0.15 * clean).astype(np.float32)
    q_noisy = compute_clip_quality_metrics(noisy, sample_rate=sr, baseline_noise_rms=0.12)
    assert q_noisy["is_low_quality"] is True
    assert "low_snr(<15dB)" in q_noisy["quality_flags"]


def test_v2_record_samples_uses_mic_recorder_05s_pause_and_saves_raw_if_different(tmp_path: Path) -> None:
    cfg = load_config()
    cfg.data_dir = tmp_path / "data"
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    orig_max_record = cfg.audio.max_record_s

    store = MusicStore(cfg.data_dir / "music.db")
    store.upsert_library_tracks(
        [
            {"id": f"t{i}", "uri": f"spotify:track:t{i}", "name": f"Song {i}", "artists": [{"name": f"Artist {i}"}], "popularity": 50}
            for i in range(1, 16)
        ],
        source_tag="top",
    )

    events: list[str] = []
    sr = 16000
    t = np.linspace(0.0, 1.5, int(1.5 * sr), endpoint=False, dtype=np.float32)
    good_proc = np.zeros_like(t)
    good_proc[int(0.35 * sr) :] = 0.4 * np.sin(2.0 * np.pi * 330.0 * t[int(0.35 * sr) :])
    diff_raw = good_proc * 0.5  # simulate different raw signal on take 1

    take_counter = {"n": 0}
    seen_max_s: list[float] = []

    class FakeRecorder:
        def __init__(self, audio_cfg) -> None:
            seen_max_s.append(float(audio_cfg.max_record_s))

        def record_utterance(self, timeout_s=None):
            events.append("record")
            take_counter["n"] += 1
            if take_counter["n"] == 1:
                return SimpleNamespace(
                    audio=good_proc,
                    raw_audio=diff_raw,
                    sample_rate=sr,
                    duration_s=1.5,
                    peak_rms=0.25,
                    vad_stopped_at=1.5,
                    last_speech_at=1.4,
                )
            return CaptureResult(
                audio=good_proc,
                sample_rate=sr,
                duration_s=1.5,
                peak_rms=0.25,
                vad_stopped_at=1.5,
                last_speech_at=1.4,
            )

    def fake_play(_arr, _rate) -> None:
        events.append("beep")

    def fake_sleep(secs: float) -> None:
        events.append(f"sleep:{secs}")

    def fake_fixed(dur: float, _acfg) -> np.ndarray:
        events.append(f"fixed:{dur}")
        return np.ones(int(dur * sr), dtype=np.float32) * 0.002

    # First input selects 1-10; then Enter before each of 30 takes + 2 control clips (33 total inputs)
    inputs = iter([""] * 40)
    manifest = record_samples_v2(
        cfg,
        input_fn=lambda _p="": next(inputs),
        sleep_fn=fake_sleep,
        play_fn=fake_play,
        recorder_factory=FakeRecorder,
        fixed_record_fn=fake_fixed,
    )

    v2_dir = cfg.data_dir / "bench_samples_v2"
    assert (v2_dir / "manifest.json").exists()
    assert (v2_dir / "silence_5s.wav").exists()
    assert (v2_dir / "room_noise_5s.wav").exists()
    assert not (cfg.data_dir / "bench_samples").exists()  # never touches old folder
    assert cfg.audio.max_record_s == orig_max_record  # config untouched
    assert seen_max_s == [6.0]
    assert len(manifest["clips"]) == 30
    assert manifest["clips"][0]["raw_file"] == "clip_01_take_1_raw.wav"
    assert (v2_dir / "clip_01_take_1_raw.wav").exists()
    assert manifest["clips"][1]["raw_file"] is None  # raw == processed -> not duplicated
    assert events[:3] == ["beep", "sleep:0.5", "record"]
    assert "fixed:5.0" in events


def test_v2_benchmark_grid_report_exclusions_and_decision_rules(tmp_path: Path) -> None:
    cfg = load_config()
    cfg.data_dir = tmp_path / "data"
    v2_dir = cfg.data_dir / "bench_samples_v2"
    v2_dir.mkdir(parents=True, exist_ok=True)
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(f"data_dir: '{cfg.data_dir.as_posix()}'\n", encoding="utf-8")

    titles = [f"Melody {i}" for i in range(1, 11)]
    store = MusicStore(cfg.data_dir / "music.db")
    store.upsert_library_tracks(
        [
            {"id": f"id{i}", "uri": f"spotify:track:id{i}", "name": f"Melody {i}", "artists": [{"name": f"Artist {i}"}], "popularity": 80}
            for i in range(1, 11)
        ]
        + [{"id": "wrong1", "uri": "spotify:track:wrong1", "name": "Other Hit", "artists": [{"name": "Other"}], "popularity": 90}],
        source_tag="top",
    )

    sr = 16000
    good_wav = np.sin(2.0 * np.pi * 440.0 * np.linspace(0, 0.5, sr // 2, dtype=np.float32)) * 0.3
    save_wav_16k(v2_dir / "silence_5s.wav", np.zeros(sr, dtype=np.float32))
    save_wav_16k(v2_dir / "room_noise_5s.wav", np.ones(sr, dtype=np.float32) * 0.001)

    clips_meta = []
    for s_idx, title in enumerate(titles, start=1):
        for take_idx in range(1, 4):
            fname = f"clip_{s_idx:02d}_take_{take_idx}.wav"
            arr = good_wav.copy()
            save_wav_16k(v2_dir / fname, arr)
            is_bad = (s_idx == 10 and take_idx == 3)
            clips_meta.append(
                {
                    "file": fname,
                    "song_index": s_idx,
                    "take": take_idx,
                    "truth": title,
                    "peak": 0.05 if is_bad else 0.4,
                    "rms": 0.01 if is_bad else 0.15,
                    "clipped_pct": 0.0,
                    "noise_floor_rms": 0.001,
                    "snr_db": 8.0 if is_bad else 25.0,
                    "quality_flags": ["low_peak(<0.1)", "low_snr(<15dB)"] if is_bad else [],
                    "is_low_quality": is_bad,
                }
            )
    (v2_dir / "manifest.json").write_text(
        json.dumps({"version": 2, "titles": titles, "clips": clips_meta}, indent=2),
        encoding="utf-8",
    )

    observed_settings: list[tuple[str, str | None, bool | None, int | None]] = []

    class FakeV2Model:
        def __init__(self, model_name: str, device: str, compute_type: str, cpu_threads: int = 4):
            self.name = model_name
            self.call_num = 0

        def transcribe(self, audio, **kwargs):
            # Ignore silence/noise control clips
            is_ctrl = float(np.max(np.abs(audio))) < 0.05
            if is_ctrl:
                observed_settings.append((self.name, kwargs.get("language"), kwargs.get("vad_filter"), kwargs.get("beam_size")))
                txt = "Noise hallucination" if (self.name == "small" and float(np.mean(np.abs(audio))) > 0.0005) else ""
                return ([type("S", (), {"text": txt})()] if txt else []), None

            observed_settings.append((self.name, kwargs.get("language"), kwargs.get("vad_filter"), kwargs.get("beam_size")))
            self.call_num += 1
            if self.call_num == 1:
                # warmup
                return [type("S", (), {"text": "Melody 1"})()], None
            take_pos = self.call_num - 2  # 0..29
            song_num = (take_pos // 3) + 1
            # base.en gets songs 1..6 (18/30), wrong autoplay on Song 7 take 1 ("Other Hit"), misses rest
            if self.name == "base.en":
                txt = f"Melody {song_num}" if song_num <= 6 else ("Other Hit" if take_pos == 18 else "garbled words")
            elif self.name == "large-v3-turbo":
                # turbo gets songs 1..8 (24/30, +6 >= +4) with 0 wrong_autoplay!
                txt = f"Melody {song_num}" if song_num <= 8 else "garbled words"
            else:
                txt = f"Melody {song_num}" if song_num <= 6 else "garbled words"
            return [type("S", (), {"text": txt})()], None

    args = parse_args(["--bench-v2", "--samples-dir", str(v2_dir), "--offline"])
    rc = run_benchmark_v2(args, model_factory=FakeV2Model, cfg_override=cfg)
    assert rc == 0

    # All 3 models got identical settings: language="en", vad_filter=True, beam_size=1
    assert all(lang == "en" and vad is True and beam == 1 for _, lang, vad, beam in observed_settings)
    assert len({m for m, _, _, _ in observed_settings}) == 3

    report = json.loads((v2_dir / "benchmark_report_v2.json").read_text(encoding="utf-8"))
    assert len(report["flagged_clips"]) == 1
    assert "RECOMMEND large-v3-turbo" in report["decision"]
    turbo_row = next(m for m in report["models"] if m["model"] == "large-v3-turbo")
    base_row = next(m for m in report["models"] if m["model"] == "base.en")
    assert base_row["wrong_autoplay"] == 1
    assert base_row["no_match_or_ask"] == 11
    assert turbo_row["tracks_correct"] == 24
    assert report["models_excluding_flagged"][0]["total_takes"] == 29

    # Decision rule edge cases:
    # 1) +3 correct is NOT enough -> stay on base.en
    s_base = V2ModelSummary(model="base.en", device="cpu", compute_type="int8", total_takes=30, tracks_correct=20, wrong_autoplay=1)
    s_gpu_plus3 = V2ModelSummary(model="small", device="cuda", compute_type="int8_float16", total_takes=30, tracks_correct=23, wrong_autoplay=0)
    w_id, msg = decide_v2_winner([s_base, s_gpu_plus3])
    assert w_id is None and "stay on base.en" in msg

    # 2) +5 correct BUT more wrong_autoplay than base -> stay on base.en
    s_gpu_risky = V2ModelSummary(model="large-v3-turbo", device="cuda", compute_type="int8_float16", total_takes=30, tracks_correct=25, wrong_autoplay=2)
    w_id2, msg2 = decide_v2_winner([s_base, s_gpu_risky])
    assert w_id2 is None and "stay on base.en" in msg2

    # 3) +4 correct AND wrong_autoplay <= base -> recommends GPU
    s_gpu_ok = V2ModelSummary(model="large-v3-turbo", device="cuda", compute_type="int8_float16", total_takes=30, tracks_correct=24, wrong_autoplay=1)
    w_id3, msg3 = decide_v2_winner([s_base, s_gpu_ok])
    assert w_id3 == "large-v3-turbo" and "RECOMMEND large-v3-turbo" in msg3

    assert most_common_transcript(["Blinding Lights", "blinding lights", "Bleeding Lights"]) == "Blinding Lights"
