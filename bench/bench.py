"""Reproducible 6-utterance benchmark for breeze-tts-fast (Clone, Direction, Design)."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import unicodedata
import wave
from pathlib import Path

import mlx.core as mx
import numpy as np

from breeze_tts_fast import PRESETS, BreezeTTSEngine

EVAL_CASES = [
    (
        "zh_clone_daily",
        "zh",
        "clone",
        None,
        1.0,
        "明天上午十点我们开个短会，把本地语音服务的延迟和内存占用再核对一遍。",
    ),
    (
        "zh_clone_long",
        "zh",
        "clone",
        None,
        1.0,
        "这次回去我打算带两件轻便的外套，早晚温差大，出门散步或者去郊区办事的时候随时可以披上，省得着凉。",
    ),
    (
        "en_clone_daily",
        "en",
        "clone",
        None,
        1.0,
        "Let me check the local server status and run a quick benchmark before we deploy the update.",
    ),
    (
        "zh_en_mix",
        "zh",
        "clone",
        None,
        1.0,
        "我已经把 Breeze TTS 部署在本地 Mac 上了，现在内存占用控制在两个 G 以内，延迟也很低。",
    ),
    (
        "zh_direction_cfg4",
        "zh",
        "direction",
        "语速稍慢，语气沉稳认真，略带关切。",
        4.0,
        "[叹气] 这件事拖了太久，今天我们必须把核心问题彻底解决掉。",
    ),
    (
        "zh_design_cfg4",
        "zh",
        "design",
        "一位声音清晰、温和自信的年轻女性，语速自然流畅。",
        4.0,
        "[笑] 欢迎回到本地实验室，今晚我们来测试极限压缩后的语音效果。",
    ),
]


def normalize_for_cer(text: str) -> str:
    cleaned = re.sub(r"\[[^\]]*\]|\([^)]*\)", "", text)
    return "".join(ch for ch in cleaned.lower() if unicodedata.category(ch).startswith(("L", "N")))


def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1))
        prev = curr
    return prev[-1]


def compute_cer(ref: str, hyp: str) -> float:
    r = normalize_for_cer(ref)
    h = normalize_for_cer(hyp)
    return 0.0 if not r else edit_distance(r, h) / len(r)


def asr_transcribe(asr_url: str, wav_path: Path, lang: str) -> str:
    try:
        out = subprocess.check_output(
            [
                "curl",
                "-fsS",
                "-m",
                "30",
                "-X",
                "POST",
                asr_url,
                "-F",
                f"file=@{wav_path}",
                "-F",
                f"language={lang}",
                "-F",
                "response_format=json",
            ],
            text=True,
        )
        return json.loads(out).get("text", "")
    except Exception as exc:
        return f"<ASR_ERR: {exc}>"


def write_wav_pcm16(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes((arr * 32767.0).astype(np.int16).tobytes())


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark breeze-tts-fast across Voice Clone, Direction, and Design.")
    p.add_argument("--preset", choices=list(PRESETS.keys()), default="q3-q4")
    p.add_argument("--ref-audio", type=Path, required=True, help="Reference voice audio path.")
    p.add_argument("--ref-text", required=True, help="Transcript of --ref-audio (string or .txt file path).")
    p.add_argument("--model-dir", type=Path, default=None)
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=Path("outputs"))
    p.add_argument("--offload-te", action="store_true", default=None)
    p.add_argument("--no-offload-te", dest="offload_te", action="store_false")
    p.add_argument("--cache-limit-mb", type=int, default=128)
    p.add_argument("--asr-url", default=None, help="Optional OpenAI-compatible ASR endpoint for CER check.")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    ref_txt_path = Path(args.ref_text).expanduser()
    ref_text = ref_txt_path.read_text(encoding="utf-8").strip() if ref_txt_path.is_file() else args.ref_text

    engine = BreezeTTSEngine(
        preset=args.preset,
        model_dir=args.model_dir,
        cache_root=args.cache_dir,
        cache_limit_mb=args.cache_limit_mb,
        offload_text_encoder=args.offload_te,
    )
    tag = f"{engine.preset.name}{'-offloadte' if engine.offload_text_encoder else ''}"

    mx.random.seed(args.seed)
    engine.synthesize("你好，预热测试。", ref_audio_path=args.ref_audio, ref_text=ref_text, cfg_scale=1.0, max_tokens=80)
    mx.random.seed(args.seed)
    engine.synthesize("你好，预热测试。", instruct="温和清晰的女性声音。", cfg_scale=4.0, max_tokens=80)
    mx.synchronize()
    mx.clear_cache()
    mx.reset_peak_memory()

    rows = []
    clone_gen_s = clone_audio_s = cfg4_gen_s = cfg4_audio_s = 0.0
    clone_ttfas = []

    for case_id, lang, mode, instruct, cfg_scale, text in EVAL_CASES:
        mx.random.seed(args.seed)
        kwargs = {
            "instruct": instruct,
            "cfg_scale": cfg_scale,
            "temperature": 0.8,
            "top_k": 50,
            "repetition_penalty": 1.1,
            "max_tokens": 350,
        }
        if mode in ("clone", "direction"):
            kwargs["ref_audio_path"] = args.ref_audio
            kwargs["ref_text"] = ref_text

        res = engine.synthesize(text, **kwargs)
        wav_path = args.out_dir / tag / f"{case_id}.wav"
        write_wav_pcm16(wav_path, res.audio, res.sample_rate)

        hyp = asr_transcribe(args.asr_url, wav_path, lang) if args.asr_url else ""
        cer = compute_cer(text, hyp) if (args.asr_url and not hyp.startswith("<ASR_ERR")) else None

        if cfg_scale == 1.0:
            clone_gen_s += res.total_s
            clone_audio_s += res.duration_s
            clone_ttfas.append(res.ttfa_ms)
        else:
            cfg4_gen_s += res.total_s
            cfg4_audio_s += res.duration_s

        rows.append(
            {
                "case_id": case_id,
                "mode": mode,
                "cfg_scale": cfg_scale,
                "audio_s": round(res.duration_s, 3),
                "gen_s": round(res.total_s, 3),
                "ttfa_ms": round(res.ttfa_ms, 1),
                "rtfx": round(res.rtfx, 3),
                "cer": round(cer, 4) if cer is not None else None,
            }
        )
        cer_str = f"{cer * 100:.2f}%" if cer is not None else "n/a"
        print(
            f"[{tag}] {case_id:18s} dur={res.duration_s:.2f}s gen={res.total_s:.2f}s "
            f"ttfa={res.ttfa_ms:.0f}ms rtfx={res.rtfx:.2f}x cer={cer_str}",
            flush=True,
        )

    valid_cers = [r["cer"] for r in rows if r["cer"] is not None]
    disk = engine.disk_footprint_bytes()
    summary = {
        "tag": tag,
        "preset": engine.preset.name,
        "offload_te": engine.offload_text_encoder,
        "disk_gb": round(disk["total_bytes"] / (1024**3), 3),
        "active_gb": round(mx.get_active_memory() / (1024**3), 3),
        "peak_gb": round(mx.get_peak_memory() / (1024**3), 3),
        "clone_ttfa_ms": round(sum(clone_ttfas) / max(len(clone_ttfas), 1), 1),
        "clone_rtfx": round(clone_audio_s / max(clone_gen_s, 1e-6), 3),
        "cfg4_rtfx": round(cfg4_audio_s / max(cfg4_gen_s, 1e-6), 3),
        "avg_cer": round(sum(valid_cers) / len(valid_cers), 4) if valid_cers else None,
        "cases": rows,
    }
    res_path = args.out_dir / f"result-{tag}.json"
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "cases"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
