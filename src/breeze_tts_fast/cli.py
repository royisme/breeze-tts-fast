"""Command-line interface for breeze-tts-fast."""

from __future__ import annotations

import argparse
import sys
import wave
from pathlib import Path

import mlx.core as mx
import numpy as np

from .engine import BreezeTTSEngine
from .presets import PRESETS


def main() -> int:
    p = argparse.ArgumentParser(
        prog="breeze-tts",
        description="Fast, ultra-low-memory Apple Silicon MLX inference CLI for Breeze-TTS-2 (Voice Clone, Direction & Design).",
    )
    p.add_argument("text", nargs="?", help="Text to synthesize (supports inline tags like [叹气], [笑], [laughter]).")
    p.add_argument("-o", "--output", default="output.wav", help="Output WAV path (default: output.wav).")
    p.add_argument("--ref-audio", default=None, help="Reference voice audio path (.wav/.m4a/.mp3/.flac) for Voice Clone / Direction.")
    p.add_argument("--ref-text", default=None, help="Exact transcript of --ref-audio (string or path to .txt file).")
    p.add_argument("--instruct", default=None, help="Style / emotion direction or zero-shot Voice Design description.")
    p.add_argument("--cfg-scale", type=float, default=None, help="CFG scale (defaults: 1.0 clone, 1.5 direction, 4.0 design).")
    p.add_argument(
        "--preset",
        default="q3-q4",
        help="Quantization preset (q3-q4, q4-q4, q3-q6, q4-q6, bf16; default: q3-q4).",
    )
    p.add_argument("--offload-te", action="store_true", default=None, help="Offload Text Encoder when idle (saves ~410-525 MB).")
    p.add_argument("--no-offload-te", dest="offload_te", action="store_false", help="Keep Text Encoder resident for lowest TTFA.")
    p.add_argument("--model-dir", default=None, help="Optional local Breeze-TTS-2-mlx directory override.")
    p.add_argument("--cache-dir", default=None, help="Optional cache directory (default: ~/.cache/breeze-tts-fast).")
    p.add_argument("--cache-limit-mb", type=int, default=128, help="MLX Metal cache cap in MB (default: 128).")
    p.add_argument("--temperature", type=float, default=0.85, help="Sampling temperature (default: 0.85).")
    p.add_argument("--top-k", type=int, default=50, help="Top-k sampling (default: 50).")
    p.add_argument("--repetition-penalty", type=float, default=1.1, help="Repetition penalty (default: 1.1).")
    p.add_argument("--max-tokens", type=int, default=500, help="Max 12.5 Hz codec frames (default: 500 = 40 s).")
    p.add_argument("--seed", type=int, default=None, help="Optional random seed.")
    p.add_argument("--stats", action="store_true", help="Print latency, TTFA, RTFx, and memory stats to stderr.")
    p.add_argument("--list-presets", action="store_true", help="List available quantization presets and exit.")
    args = p.parse_args()

    if args.list_presets:
        for name, preset in PRESETS.items():
            print(f"  {name:8s}  {preset.description}")
        return 0

    if not args.text:
        p.error("text is required (or pass --list-presets).")
    if not args.ref_audio and not args.instruct:
        p.error("Provide --ref-audio + --ref-text (Voice Clone/Direction) or --instruct (Voice Design).")

    ref_text = None
    if args.ref_text:
        ref_text_path = Path(args.ref_text).expanduser()
        ref_text = ref_text_path.read_text(encoding="utf-8").strip() if ref_text_path.is_file() else args.ref_text
    elif args.ref_audio:
        sidecar = Path(args.ref_audio).expanduser().with_suffix(".txt")
        if sidecar.is_file():
            ref_text = sidecar.read_text(encoding="utf-8").strip()
        else:
            p.error("--ref-text is required when --ref-audio is provided (or place a matching .txt sidecar).")

    has_ref = args.ref_audio is not None
    if args.cfg_scale is not None:
        cfg_scale = args.cfg_scale
    elif not args.instruct:
        cfg_scale = 1.0
    else:
        cfg_scale = 1.5 if has_ref else 4.0

    engine = BreezeTTSEngine(
        preset=args.preset,
        model_dir=args.model_dir,
        cache_root=args.cache_dir,
        cache_limit_mb=args.cache_limit_mb,
        offload_text_encoder=args.offload_te,
    )
    if args.seed is not None:
        mx.random.seed(args.seed)

    res = engine.synthesize(
        args.text,
        instruct=args.instruct,
        ref_audio_path=args.ref_audio,
        ref_text=ref_text,
        cfg_scale=cfg_scale,
        temperature=args.temperature,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        max_tokens=args.max_tokens,
    )

    out_path = Path(args.output).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(res.audio, -1.0, 1.0)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(res.sample_rate)
        wf.writeframes((arr * 32767.0).astype(np.int16).tobytes())

    if args.stats:
        active_gb = mx.get_active_memory() / (1024**3)
        peak_gb = mx.get_peak_memory() / (1024**3)
        print(
            f"Saved {out_path} | dur={res.duration_s:.2f}s | total={res.total_s:.2f}s ({res.rtfx:.2f}x RT) "
            f"| ttfa={res.ttfa_ms:.0f}ms | cfg={cfg_scale:.1f} | active={active_gb:.2f}GB peak={peak_gb:.2f}GB "
            f"| load={engine.load_s:.2f}s",
            file=sys.stderr,
        )
    else:
        print(out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
