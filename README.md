<div align="center">

# `breeze-tts-fast`

**Fast, ultra-low-memory Apple Silicon (MLX) inference engine, CLI, and OpenAI-compatible streaming server for [Breeze-TTS-2](https://huggingface.co/BreezeBlue/Breeze-TTS-2) (Voice Clone, Voice Direction & Voice Design)**

[English](README.md) · [简体中文](README.zh-CN.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Platform: Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-MLX-000000.svg)](https://github.com/ml-explore/mlx)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://www.python.org/)

</div>

---

`breeze-tts-fast` is a companion project to [`qwen3-tts-fast`](https://github.com/royisme/qwen3-tts-fast), bringing full Roofline & memory optimization to **[BreezeBlue/Breeze-TTS-2](https://huggingface.co/BreezeBlue/Breeze-TTS-2)** (via [`mlx-community/Breeze-TTS-2-mlx`](https://huggingface.co/mlx-community/Breeze-TTS-2-mlx)) on Apple Silicon.

With dead-weight pruning, asymmetric mixed-precision quantization, a single-graph compiled 15-step Depth Decoder, polyphase streaming Vocoder rewrite, and on-demand Text Encoder offloading, `breeze-tts-fast` cuts **active memory from 5.65 GB → 1.07 GB (-81%)**, **peak unified memory from 8.17 GB → 1.71 GB (-79%)**, **disk size from 7.1 GB raw (5.65 GB pruned BF16) → 1.45 GB**, and accelerates Voice Clone from **0.98× → 2.43× real-time** (and CFG=4 Voice Direction/Design from **0.46× → 1.73× real-time**) with **222–295 ms** streaming Time-to-First-Audio (TTFA).

---

## Key Optimizations

- **Dead-Weight Pruning & Ephemeral Encoders**:
  - Drops `embed_text_tokens` (`262,158 × 2,048` = **1.07 GB BF16** completely unused in inference).
  - Loads only the Vocoder **Decoder** in BF16 (213 MB); the Vocoder Encoder is loaded ephemerally only when encoding a new reference voice and freed immediately after caching `ref_codes`.
  - Optional `--offload-te` (default on `q3-q4`) loads the quantized Text Encoder on demand and frees it right after text embedding, saving another **410–525 MB** of resident RAM.
- **Asymmetric Mixed-Precision Quantization + Atomic Split Cache**:
  - Rewrites `_TextEmbedding` (`262k × 1152`) and splits the 3D `_CodebooksHead` (`[15, H, V]`) into 15 quantizable `nn.Linear` heads.
  - Default `q3-q4` sweet spot: **Q3** Backbone & Text Encoder + **Q4** Depth Decoder (all 15 heads) + **BF16** Vocoder Decoder, atomically cached into `.core.safetensors`, `.te.safetensors`, and `.vocoder.safetensors` (~3 s warm load).
- **Single-Graph Compiled 15-Step Depth Decoder (`CompiledDepthDecoder`)**:
  - Preallocated static KV buffers + `mx.slice_update` + in-graph Gumbel-max top-k sampling inside a single `mx.compile` graph, supporting both `batch=1` (Voice Clone) and `batch=2` (CFG Voice Direction / Voice Design).
- **Polyphase Conv1d Vocoder Rewrite (`PolyphaseUpsample`) & True Streaming**:
  - Rewrites causal `ConvTranspose1d (K=2s, stride=s)` into stride-1 polyphase `conv1d`, eliminating MLX `ConvTranspose1d` zero-dilated im2col spikes (**peak unified memory drops from ~3.6–4.3 GB down to 1.71–2.41 GB** at ~115 dB SNR parity).
  - Streams 24 kHz PCM chunks (4-frame first chunk, 8-frame steady chunks) with **222–295 ms TTFA**.
- **Reference Voice Prefix KV Cache**:
  - Precomputes and caches the Backbone KV prefix (`ref_text + ref_codes + eos`) once per reference voice, cloning the snapshot for subsequent requests.

---

## `breeze-tts-fast` vs `qwen3-tts-fast` (Same Apple M2 Max, 32 GB)

Both engines were benchmarked on the exact same Apple M2 Max (32 GB) and verified with local `cohere-asr-mlx` (`2.0` `q8-q6`) back-transcription CER:

| Metric | `breeze-tts-fast` (`q3-q4` + `offload-te`) | `breeze-tts-fast` (`q4-q4`) | `qwen3-tts-fast` (`1.7b` `q4-q6`) |
| --- | ---: | ---: | ---: |
| **Voice Clone Speed** | **2.43× RT** | **2.51× RT** | **3.64× RT** |
| **Voice Direction / Design (CFG=4)** | **1.73× RT** | **1.89× RT** | *(Base model: clone only)* |
| **Streaming TTFA** | **295 ms** | **222 ms** | Batch-oriented |
| **MLX Active Memory** | **1.07 GB** | 1.77 GB | 1.72 GB |
| **MLX Peak Unified Memory** | **1.71 GB** | 2.41 GB | 5.60 GB |
| **Quantized Disk Size** | **1.45 GB** | 1.74 GB | 1.50 GB |
| **ASR Back-Transcription CER** | **2.23%** | 3.01% | 3.07% |
| **Languages** | ZH / EN / ZH-EN mix | ZH / EN / ZH-EN mix | 10 languages (ZH/EN/FR/JA/...) |
| **Expressive Controls** | Inline tags (`[叹气]`, `[笑]`) + Voice Direction + zero-shot Voice Design | Same | Reference timbre cloning |
| **Weights License** | Research & non-commercial (`BreezeBlue`) | Research & non-commercial | Apache 2.0 (`Qwen`) |

**Which one to choose?**
- Choose **`breeze-tts-fast`** when you want **ultra-low peak RAM (1.71 GB)**, **~250 ms streaming TTFA**, or **expressive Chinese/English acting** (inline paralinguistic tags, natural-language Voice Direction, and zero-shot Voice Design without a reference clip).
- Choose **`qwen3-tts-fast`** when you need **maximum raw throughput (3.64× RT)**, **broader multilingual coverage** (e.g., French/Japanese/Korean), or **Apache 2.0 commercially usable weights**.

---

## Quick Start

### Requirements

- **Hardware**: Apple Silicon Mac (M1 / M2 / M3 / M4 / M5)
- **OS**: macOS 14+ (non-WAV audio formats decoded via built-in `/usr/bin/afconvert`)
- **Python**: 3.11+

### Installation

```bash
uv tool install git+https://github.com/royisme/breeze-tts-fast
```

Or with `pip`:

```bash
pip install git+https://github.com/royisme/breeze-tts-fast
```

> On first run, weights are resolved automatically from `~/.cache/huggingface/hub` or downloaded from [`mlx-community/Breeze-TTS-2-mlx`](https://huggingface.co/mlx-community/Breeze-TTS-2-mlx) into `~/.cache/breeze-tts-fast/models/`. Override with `BREEZE_TTS_MODEL_DIR`, `BREEZE_TTS_CACHE_DIR`, `HF_ENDPOINT`, or `HF_TOKEN`.

---

## CLI Usage

```bash
# List presets
breeze-tts --list-presets

# 1. Zero-shot Voice Design (no reference audio required)
breeze-tts "[笑] 欢迎回到本地实验室，今晚我们来测试极限压缩后的语音效果。" \
  --instruct "一位声音清晰、温和自信的年轻女性，语速自然流畅。" \
  -o design.wav --stats

# 2. Voice Cloning (default q3-q4 + offload-te: 1.07 GB active, 2.43x RT)
breeze-tts "明天上午十点我们开个短会，把本地语音服务的延迟再核对一遍。" \
  --ref-audio reference.wav \
  --ref-text reference.txt \
  -o clone.wav --stats

# 3. Voice Direction (keep reference timbre + steer emotion/pacing)
breeze-tts "[叹气] 这件事拖了太久，今天我们必须把核心问题彻底解决掉。" \
  --ref-audio reference.wav \
  --ref-text reference.txt \
  --instruct "语速稍慢，语气沉稳认真，略带关切。" \
  --cfg-scale 1.5 \
  -o direction.wav --stats
```

## Python API

```python
from breeze_tts_fast import BreezeTTSEngine

engine = BreezeTTSEngine(preset="q3-q4")
res = engine.synthesize(
    "Let me check the local server status before we deploy the update.",
    ref_audio_path="reference.wav",
    ref_text="Exact transcript of the reference clip.",
)
print(f"Duration: {res.duration_s:.2f}s | Total: {res.total_s:.2f}s ({res.rtfx:.2f}x RT) | TTFA: {res.ttfa_ms:.0f}ms")

# Streaming PCM chunks
for pcm_chunk, info in engine.synthesize_stream("Streaming from Apple Silicon!", instruct="Warm, clear voice.", cfg_scale=4.0):
    ...
```

## OpenAI-Compatible HTTP & Streaming Server

```bash
breeze-tts-server --host 127.0.0.1 --port 18094 --preset q3-q4 \
  --ref-wav reference.wav --ref-txt reference.txt

# WAV response
curl -sS -X POST http://127.0.0.1:18094/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input": "Hello from local Breeze-TTS-2!"}' \
  --output hello.wav

# Raw 24 kHz mono PCM16 streaming
curl -sS -N -X POST http://127.0.0.1:18094/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input": "[笑] 流式语音测试。", "voice": "design", "instruct": "清晰自然的播音腔。", "stream": true}' \
  --output stream.pcm
```

---

## Full Benchmark Matrix (Apple M2 Max, 32 GB)

Evaluated on a frozen 6-utterance suite (ZH daily, ZH long, EN daily, ZH-EN mix, ZH Voice Direction CFG=4 with `[叹气]`, ZH Voice Design CFG=4 with `[笑]`), verified by local `cohere-asr-mlx` (`2.0` `q8-q6`):

| Preset / Config | Disk | MLX Active | MLX Peak | Clone TTFA | Clone Speed | CFG=4 Speed | Mean CER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bf16` (pruned baseline) | 5.65 GB | 5.65 GB | 8.17 GB | — | 0.98× | 0.46× | 2.96% |
| `q4-q6` (pre-polyphase) | 1.84 GB | 1.85 GB | 4.38 GB | — | 1.99× | 1.31× | 2.63% |
| `q4-q4` (`offload-te=False`, v2) | 1.74 GB | 1.77 GB | 2.41 GB | **222 ms** | **2.51×** | **1.89×** | 3.01% |
| `q4-q4` (`offload-te=True`, v2) | 1.74 GB | 1.25 GB | 1.90 GB | 296 ms | **2.51×** | 1.71× | 4.15% |
| `q3-q6` (`offload-te=True`, v2) | 1.59 GB | 1.17 GB | 1.81 GB | 299 ms | 2.06× | 1.39× | 3.75% |
| **`q3-q4` (`offload-te=True`, v2)** *(default)* | **1.45 GB** | **1.07 GB** | **1.71 GB** | **295 ms** | **2.43×** | **1.73×** | **2.23%** |
| `q2-q4` (`offload-te=True`) *(negative control)* | 1.20 GB | 0.87 GB | 3.39 GB | — | 2.34× | 1.69× | 111.7% *(broken)* |

> **Empirical floor**: Q2 Backbone (`q2-q4`) collapses intelligibility completely (`111.7%` CER). **Q3 Backbone + Q4 Depth Decoder (`q3-q4`)** is the compression sweet spot.

### Reproducing Benchmarks

```bash
python bench/bench.py --ref-audio reference.wav --ref-text reference.txt --preset q3-q4
```

---

## License

- **Code**: [MIT License](LICENSE)
- **Model Weights**: [BreezeBlue/Breeze-TTS-2](https://huggingface.co/BreezeBlue/Breeze-TTS-2) (Research and Non-Commercial License)
- **Framework**: Built on [Apple MLX](https://github.com/ml-explore/mlx) and [mlx-audio](https://github.com/Blaizzy/mlx-audio)
