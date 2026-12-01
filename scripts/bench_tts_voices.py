"""Manual edge-tts voice latency benchmark (Sonia vs Ryan, no audio playback).

Run manually with the dev venv:
    .\\.venv\\Scripts\\python.exe scripts\\bench_tts_voices.py
"""

from __future__ import annotations

import asyncio
import statistics
import sys
import time
from pathlib import Path

import edge_tts
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jarvice.audio.tts import apply_metallic_reverb, decode_mp3_bytes
from jarvice.config import TTSConfig

VOICES: tuple[str, ...] = ("en-GB-SoniaNeural", "en-GB-RyanNeural")
PHRASES: tuple[str, ...] = (
    "Brightness is at 60 percent.",
    "Brightness is at 100 percent.",
    "Volume is at 50 percent.",
    "Sorry boss, say that again?",
    "Switched to dark theme.",
    "No problem.",
)


async def _measure_one(phrase: str, voice: str, cfg: TTSConfig, timeout_s: float = 10.0) -> dict[str, object]:
    """Stream one phrase with edge-tts (no playback) and measure first-chunk + total synthesis time."""
    t0 = time.perf_counter()
    first_chunk_s: float | None = None
    buf = bytearray()

    async def _run() -> None:
        nonlocal first_chunk_s
        comm = edge_tts.Communicate(
            text=phrase,
            voice=voice,
            rate=cfg.rate,
            pitch=cfg.pitch,
            volume=cfg.volume,
        )
        async for chunk in comm.stream():
            if chunk.get("type") == "audio":
                data = chunk.get("data") or b""
                if data:
                    if first_chunk_s is None:
                        first_chunk_s = time.perf_counter() - t0
                    buf.extend(data)
        if not buf:
            raise RuntimeError("edge-tts returned no audio bytes")

    try:
        await asyncio.wait_for(_run(), timeout=timeout_s)
        samples, sr = decode_mp3_bytes(bytes(buf), target_sample_rate=cfg.sample_rate)
        if cfg.metallic_reverb:
            _ = apply_metallic_reverb(samples, sr, mix=cfg.reverb_mix)
        total_s = time.perf_counter() - t0
        return {
            "voice": voice,
            "phrase": phrase,
            "first_chunk_s": first_chunk_s,
            "total_s": total_s,
            "timed_out": False,
            "error": "",
        }
    except asyncio.TimeoutError:
        return {
            "voice": voice,
            "phrase": phrase,
            "first_chunk_s": first_chunk_s,
            "total_s": time.perf_counter() - t0,
            "timed_out": True,
            "error": "TimeoutError",
        }
    except Exception as exc:
        return {
            "voice": voice,
            "phrase": phrase,
            "first_chunk_s": first_chunk_s,
            "total_s": time.perf_counter() - t0,
            "timed_out": False,
            "error": f"{type(exc).__name__}: {exc}",
        }


def run_benchmark(timeout_s: float = 10.0) -> list[dict[str, object]]:
    cfg = TTSConfig()
    results: list[dict[str, object]] = []
    for i, phrase in enumerate(PHRASES, 1):
        for voice in VOICES:
            row = asyncio.run(_measure_one(phrase, voice, cfg, timeout_s=timeout_s))
            fc = f"{row['first_chunk_s']:.3f}s" if isinstance(row["first_chunk_s"], float) else "-"
            tot = f"{row['total_s']:.3f}s" if isinstance(row["total_s"], float) else "-"
            err = f" err={row['error']}" if row["error"] else ""
            print(f"[{i}/6] {voice:20s} | first={fc:>7s} | total={tot:>7s} | phrase={phrase!r}{err}")
            results.append(row)
    return results


def print_summary(results: list[dict[str, object]]) -> None:
    print()
    print("| Voice | Median First-Chunk (s) | P90 First-Chunk (s) | Timeouts | Median Total (s) |")
    print("|---|---|---|---|---|")
    for voice in VOICES:
        rows = [r for r in results if r["voice"] == voice]
        timeouts = sum(1 for r in rows if r["timed_out"])
        ok_rows = [r for r in rows if not r["timed_out"] and not r["error"] and isinstance(r["first_chunk_s"], float)]
        fcs = [float(r["first_chunk_s"]) for r in ok_rows]
        tots = [float(r["total_s"]) for r in ok_rows]
        med_fc = f"{statistics.median(fcs):.3f}" if fcs else "-"
        p90_fc = f"{float(np.percentile(fcs, 90)):.3f}" if fcs else "-"
        med_tot = f"{statistics.median(tots):.3f}" if tots else "-"
        print(f"| `{voice}` | `{med_fc}s` | `{p90_fc}s` | `{timeouts}` | `{med_tot}s` |")


def main() -> int:
    print(f"edge-tts voice latency benchmark (6 interleaved phrases, 10s timeout, started {time.strftime('%Y-%m-%d %H:%M:%S')})")
    results = run_benchmark(timeout_s=10.0)
    print_summary(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
