"""OpenAI-compatible HTTP & streaming PCM server for breeze-tts-fast."""

from __future__ import annotations

import argparse
import asyncio
import io
import os
import queue
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Iterator, Optional

import mlx.core as mx
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

from .engine import BreezeTTSEngine
from .presets import PRESETS, default_cache_root


class SpeechRequest(BaseModel):
    model: Optional[str] = None
    input: str = Field(..., min_length=1)
    voice: Optional[str] = None
    ref_audio: Optional[str] = None
    ref_text: Optional[str] = None
    instruct: Optional[str] = None
    cfg_scale: Optional[float] = None
    temperature: float = 0.85
    top_k: int = 50
    repetition_penalty: float = 1.1
    max_tokens: int = 500
    response_format: str = "wav"
    stream: bool = False
    seed: Optional[int] = None


def encode_pcm16(audio: np.ndarray) -> bytes:
    arr = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
    return (arr * 32767.0).astype(np.int16).tobytes()


def encode_wav_pcm16(audio: np.ndarray, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(encode_pcm16(audio))
    return buf.getvalue()


def _resolve_reference(
    req: SpeechRequest,
    default_ref_wav: Path | None,
    default_ref_text: str | None,
    voices_dir: Path | None,
) -> tuple[Path | None, str | None]:
    if req.voice and req.voice.lower() == "design":
        return None, None

    if req.ref_audio:
        p = Path(req.ref_audio).expanduser()
        if not p.exists():
            raise HTTPException(status_code=400, detail=f"ref_audio not found: {p}")
        txt = req.ref_text
        if not txt:
            sidecar = p.with_suffix(".txt")
            if sidecar.exists():
                txt = sidecar.read_text(encoding="utf-8").strip()
        if not txt:
            raise HTTPException(status_code=400, detail="ref_text is required when ref_audio is provided")
        return p, txt

    if voices_dir and req.voice and req.voice not in ("default", "S0", "alloy"):
        cand_wav = voices_dir / f"{req.voice}.wav"
        cand_txt = voices_dir / f"{req.voice}.txt"
        if cand_wav.exists() and cand_txt.exists():
            return cand_wav, cand_txt.read_text(encoding="utf-8").strip()

    if default_ref_wav and default_ref_wav.exists() and default_ref_text:
        return default_ref_wav, default_ref_text
    return None, None


def create_app(
    *,
    preset: str = "q3-q4",
    model_dir: Path | None = None,
    cache_root: Path | None = None,
    cache_limit_mb: int = 128,
    offload_te: bool | None = None,
    default_ref_wav: Path | None = None,
    default_ref_text: str | None = None,
    voices_dir: Path | None = None,
) -> FastAPI:
    state: dict[str, object] = {}
    mlx_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="breeze-mlx")
    created_ts = int(time.time())

    def _init_engine() -> tuple[BreezeTTSEngine, str, float, float]:
        t0 = time.perf_counter()
        engine = BreezeTTSEngine(
            preset=preset,
            model_dir=model_dir,
            cache_root=cache_root,
            cache_limit_mb=cache_limit_mb,
            offload_text_encoder=offload_te,
        )
        mid = f"breeze-tts-2-{engine.preset.name}{'-offloadte' if engine.offload_text_encoder else ''}"
        if default_ref_wav and default_ref_wav.exists() and default_ref_text:
            engine.register_voice(default_ref_wav, default_ref_text)
            engine.synthesize(
                "Hello.",
                ref_audio_path=default_ref_wav,
                ref_text=default_ref_text,
                cfg_scale=1.0,
                max_tokens=24,
            )
            engine.synthesize(
                "Hello.",
                ref_audio_path=default_ref_wav,
                ref_text=default_ref_text,
                instruct="Calm and natural tone.",
                cfg_scale=1.5,
                max_tokens=24,
            )
        else:
            engine.synthesize("Hello.", instruct="A clear, warm voice.", cfg_scale=4.0, max_tokens=24)

        mx.clear_cache()
        mx.reset_peak_memory()
        return engine, mid, mx.get_active_memory() / (1024**3), (time.perf_counter() - t0) * 1e3

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        loop = asyncio.get_running_loop()
        engine, mid, active_gb, startup_ms = await loop.run_in_executor(mlx_executor, _init_engine)
        state["engine"] = engine
        state["model_id"] = mid
        print(
            f"[breeze-tts-fast] Ready: model={mid} cached={engine.loaded_from_cache} "
            f"active={active_gb:.2f}GB startup={startup_ms:.0f}ms",
            flush=True,
        )
        try:
            yield
        finally:
            mlx_executor.shutdown(wait=False)

    app = FastAPI(title="breeze-tts-fast OpenAI-Compatible TTS Server", lifespan=lifespan)

    @app.get("/health")
    async def health():
        engine: BreezeTTSEngine = state["engine"]  # type: ignore[assignment]
        disk = engine.disk_footprint_bytes()
        return {
            "status": "ok",
            "model": state["model_id"],
            "preset": engine.preset.name,
            "offload_te": engine.offload_text_encoder,
            "sample_rate": engine.sample_rate,
            "loaded_from_cache": engine.loaded_from_cache,
            "disk_gb": round(disk["total_bytes"] / (1024**3), 3),
            "active_gb": round(mx.get_active_memory() / (1024**3), 3),
            "peak_gb": round(mx.get_peak_memory() / (1024**3), 3),
        }

    @app.get("/v1/models")
    async def list_models():
        return {
            "object": "list",
            "data": [
                {
                    "id": state["model_id"],
                    "object": "model",
                    "created": created_ts,
                    "owned_by": "breeze-tts-fast",
                }
            ],
        }

    @app.get("/v1/voices")
    async def list_voices():
        voices = ["design"]
        if voices_dir and voices_dir.is_dir():
            for wav in sorted(voices_dir.glob("*.wav")):
                if wav.with_suffix(".txt").exists():
                    voices.append(wav.stem)
        return {"voices": voices}

    def _effective_cfg(req: SpeechRequest, has_ref: bool) -> float:
        if req.cfg_scale is not None:
            return req.cfg_scale
        if not req.instruct:
            return 1.0
        return 1.5 if has_ref else 4.0

    @app.post("/v1/audio/speech")
    async def create_speech(req: SpeechRequest):
        engine: BreezeTTSEngine = state["engine"]  # type: ignore[assignment]
        ref_wav, ref_txt = _resolve_reference(req, default_ref_wav, default_ref_text, voices_dir)
        if ref_wav is None and not req.instruct:
            raise HTTPException(
                status_code=400,
                detail="Provide ref_audio + ref_text (or startup --ref-wav/--ref-txt) for Voice Clone, or instruct for Voice Design.",
            )
        cfg_scale = _effective_cfg(req, has_ref=ref_wav is not None)

        if req.stream or req.response_format.lower() == "pcm_stream":
            q: queue.Queue[bytes | Exception | None] = queue.Queue()

            def produce() -> None:
                try:
                    if req.seed is not None:
                        mx.random.seed(req.seed)
                    for pcm, _info in engine.synthesize_stream(
                        req.input,
                        instruct=req.instruct,
                        ref_audio_path=ref_wav,
                        ref_text=ref_txt,
                        cfg_scale=cfg_scale,
                        temperature=req.temperature,
                        top_k=req.top_k,
                        repetition_penalty=req.repetition_penalty,
                        max_tokens=req.max_tokens,
                    ):
                        q.put(encode_pcm16(pcm))
                except Exception as exc:
                    q.put(exc)
                finally:
                    q.put(None)

            mlx_executor.submit(produce)

            def gen_pcm() -> Iterator[bytes]:
                while True:
                    item = q.get()
                    if item is None:
                        break
                    if isinstance(item, Exception):
                        raise item
                    yield item

            return StreamingResponse(
                gen_pcm(),
                media_type="audio/pcm",
                headers={"X-Sample-Rate": str(engine.sample_rate), "X-Channels": "1", "X-Sample-Width": "2"},
            )

        def run_sync():
            if req.seed is not None:
                mx.random.seed(req.seed)
            return engine.synthesize(
                req.input,
                instruct=req.instruct,
                ref_audio_path=ref_wav,
                ref_text=ref_txt,
                cfg_scale=cfg_scale,
                temperature=req.temperature,
                top_k=req.top_k,
                repetition_penalty=req.repetition_penalty,
                max_tokens=req.max_tokens,
            )

        try:
            loop = asyncio.get_running_loop()
            res = await loop.run_in_executor(mlx_executor, run_sync)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Synthesis failed: {exc}") from exc

        fmt = req.response_format.lower()
        headers = {
            "X-Audio-Duration": f"{res.duration_s:.3f}",
            "X-TTFA-Ms": f"{res.ttfa_ms:.1f}",
            "X-Total-Ms": f"{res.total_s * 1000.0:.1f}",
            "X-RTFx": f"{res.rtfx:.3f}",
            "X-CFG-Scale": f"{cfg_scale:.2f}",
        }
        if fmt == "pcm":
            return Response(content=encode_pcm16(res.audio), media_type="audio/pcm", headers=headers)
        return Response(content=encode_wav_pcm16(res.audio, res.sample_rate), media_type="audio/wav", headers=headers)

    return app


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="OpenAI-compatible HTTP server for breeze-tts-fast")
    p.add_argument("--host", default=os.environ.get("BREEZE_TTS_HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.environ.get("BREEZE_TTS_PORT", "18094")))
    p.add_argument("--preset", choices=list(PRESETS.keys()), default=os.environ.get("BREEZE_TTS_PRESET", "q3-q4"))
    p.add_argument("--model-dir", default=os.environ.get("BREEZE_TTS_MODEL_DIR"))
    p.add_argument("--cache-dir", default=os.environ.get("BREEZE_TTS_CACHE_DIR", str(default_cache_root())))
    p.add_argument("--cache-limit-mb", type=int, default=int(os.environ.get("BREEZE_TTS_CACHE_LIMIT_MB", "128")))
    env_offload = os.environ.get("BREEZE_TTS_OFFLOAD_TE")
    default_offload = None if env_offload is None else env_offload != "0"
    p.add_argument("--offload-te", action="store_true", default=default_offload)
    p.add_argument("--no-offload-te", dest="offload_te", action="store_false")
    p.add_argument("--ref-wav", default=os.environ.get("BREEZE_TTS_REF_WAV"))
    p.add_argument("--ref-txt", default=os.environ.get("BREEZE_TTS_REF_TXT"))
    p.add_argument("--voices-dir", default=os.environ.get("BREEZE_TTS_VOICES_DIR"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ref_wav = Path(args.ref_wav).expanduser() if args.ref_wav else None
    ref_text = None
    if args.ref_txt:
        ref_txt_path = Path(args.ref_txt).expanduser()
        ref_text = ref_txt_path.read_text(encoding="utf-8").strip() if ref_txt_path.is_file() else args.ref_txt
    elif ref_wav and ref_wav.with_suffix(".txt").is_file():
        ref_text = ref_wav.with_suffix(".txt").read_text(encoding="utf-8").strip()

    app = create_app(
        preset=args.preset,
        model_dir=Path(args.model_dir).expanduser() if args.model_dir else None,
        cache_root=Path(args.cache_dir).expanduser() if args.cache_dir else None,
        cache_limit_mb=args.cache_limit_mb,
        offload_te=args.offload_te,
        default_ref_wav=ref_wav,
        default_ref_text=ref_text,
        voices_dir=Path(args.voices_dir).expanduser() if args.voices_dir else None,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
