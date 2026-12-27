<div align="center">

# `breeze-tts-fast`

**面向 Apple Silicon 的超低内存、流式 MLX [Breeze-TTS-2](https://huggingface.co/BreezeBlue/Breeze-TTS-2) 推理引擎、CLI 与 OpenAI 兼容服务端（支持声音克隆、情绪导演与零样本捏音色）**

[English](README.md) · [简体中文](README.zh-CN.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Platform: Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-MLX-000000.svg)](https://github.com/ml-explore/mlx)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://www.python.org/)

</div>

---

`breeze-tts-fast` 是 [`qwen3-tts-fast`](https://github.com/royisme/qwen3-tts-fast) 的姊妹项目，针对 **[BreezeBlue/Breeze-TTS-2](https://huggingface.co/BreezeBlue/Breeze-TTS-2)**（基于 [`mlx-community/Breeze-TTS-2-mlx`](https://huggingface.co/mlx-community/Breeze-TTS-2-mlx)）在 Apple Silicon 上做了全链路显存与算子优化。

通过死权重裁剪、非对称混合精度量化、单图编译 15 步 Depth Decoder、Polyphase 流式 Vocoder 重写与 Text Encoder 按需卸载，本项目将 **活跃显存从 5.65 GB 压至 1.07 GB（-81%）**、**峰值统一内存从 8.17 GB 压至 1.71 GB（-79%）**、**磁盘占用从原包 7.1 GB（裁剪后 BF16 5.65 GB）压至 1.45 GB**，Voice Clone 速度从 **0.98× 提升至 2.43× 实时**（CFG=4 情绪导演/音色设计从 **0.46× 提升至 1.73× 实时**），并支持 **222–295 ms** 首包延迟（TTFA）真流式输出。

---

## 核心优化

- **1.07 GB 死权重裁剪 + 编码器按需加载**：
  - 剔除推理中 100% 未使用的 `embed_text_tokens`（`262,158 × 2,048` = **1.07 GB BF16**）。
  - Vocoder 常驻仅加载 **Decoder**（BF16 213 MB）；Encoder 仅在首次注册新参考音色时临时加载抽取 `ref_codes`，缓存后立即释放。
  - 默认在 `q3-q4` 开启 `--offload-te`：Text Encoder 编码完文本立即释放，再省 **410–525 MB** 常驻显存。
- **三段非对称混合精度量化 + 拆分原子缓存**：
  - 重写 `_TextEmbedding`（`262k × 1152`），并将 3D `_CodebooksHead`（`[15, H, V]`）拆分为 15 个可量化 `nn.Linear` 预测头。
  - 默认甜点 `q3-q4`：**Q3** Backbone & Text Encoder + **Q4** Depth Decoder（15 头）+ **BF16** Vocoder Decoder，首次运行后原子落盘为 `.core` / `.te` / `.vocoder` 三份 `.safetensors`（后续热启动约 3 秒）。
- **单图编译 15 步 Depth Decoder（`CompiledDepthDecoder`）**：
  - 静态预分配 KV 缓冲 + `mx.slice_update` + 图内 Gumbel-max Top-K 采样，单次 `mx.compile` 同时支持 `batch=1`（Clone）与 `batch=2`（CFG Direction/Design）。
- **Polyphase Conv1d 重写因果 ConvTranspose1d（`PolyphaseUpsample`）与真流式解码**：
  - 将因果 `ConvTranspose1d (K=2s, stride=s)` 等价改写为步长为 1 的多相 `conv1d`，彻底消除 MLX `ConvTranspose1d` 的零膨胀 im2col 显存尖峰（**峰值显存从 ~3.6–4.3 GB 腰斩至 1.71–2.41 GB**，输出误差在 1–2 BF16 ULP 内，SNR ~115 dB）。
  - 24 kHz 逐块流式输出（首块 4 帧、稳态 8 帧），TTFA 低至 **222–295 ms**。
- **参考音色 Prefix KV 快照缓存**：
  - 每个参考音色仅预计算一次 `ref_text + ref_codes + eos` 的 Backbone KV 快照，后续生成直接复用。

---

## 同机对比：`breeze-tts-fast` vs `qwen3-tts-fast`（Apple M2 Max, 32 GB）

两者均在同一台 Apple M2 Max（32 GB）上实测，并用同一套本地 `cohere-asr-mlx`（`2.0` `q8-q6`）回读校验 CER：

| 对比维度 | `breeze-tts-fast` (`q3-q4` + `offload-te`) | `breeze-tts-fast` (`q4-q4`) | `qwen3-tts-fast` (`1.7b` `q4-q6`) |
| --- | ---: | ---: | ---: |
| **Voice Clone 速度** | **2.43× 实时** | **2.51× 实时** | **3.64× 实时** |
| **情绪导演 / 音色设计 (CFG=4)** | **1.73× 实时** | **1.89× 实时** | *(Base 版仅支持克隆)* |
| **流式首包延迟 (TTFA)** | **295 ms** | **222 ms** | 整句批处理为主 |
| **MLX 活跃显存** | **1.07 GB** | 1.77 GB | 1.72 GB |
| **MLX 峰值统一内存** | **1.71 GB** | 2.41 GB | 5.60 GB |
| **量化后磁盘占用** | **1.45 GB** | 1.74 GB | 1.50 GB |
| **ASR 回读平均 CER** | **2.23%** | 3.01% | 3.07% |
| **语种覆盖** | 中 / 英 / 中英混读 | 中 / 英 / 中英混读 | 10 语种（含法/日/韩等） |
| **表现力控制** | 副语言标签（`[叹气]`、`[笑]`）+ 情绪导演 + 零样本捏音色 | 同左 | 忠实复刻参考音色 |
| **模型权重协议** | 研究与非商用（`BreezeBlue`） | 研究与非商用 | Apache 2.0（`Qwen`） |

**怎么选？**
- 选 **`breeze-tts-fast`**：更看重 **极低峰值显存（1.71 GB，与本地 LLM/ASR 共存零压力）**、**250 ms 级真流式首包**，或需要 **中英文自然语言情绪导演 / 副语言气口标签 / 无参考音频直接捏音色**。
- 选 **`qwen3-tts-fast`**：更看重 **最高合成吞吐（3.64× 实时）**、**小语种多语克隆（法语/日语等）**，或需要 **Apache 2.0 可商用权重**。

---

## 快速开始

### 环境要求

- **硬件**：Apple Silicon Mac（M1 / M2 / M3 / M4 / M5）
- **系统**：macOS 14+
- **Python**：3.11+

### 安装

```bash
uv tool install git+https://github.com/royisme/breeze-tts-fast
```

或使用 `pip`：

```bash
pip install git+https://github.com/royisme/breeze-tts-fast
```

> 首次运行会自动复用 `~/.cache/huggingface/hub` 缓存，或从 [`mlx-community/Breeze-TTS-2-mlx`](https://huggingface.co/mlx-community/Breeze-TTS-2-mlx) 下载至 `~/.cache/breeze-tts-fast/models/`。可通过 `BREEZE_TTS_MODEL_DIR`、`BREEZE_TTS_CACHE_DIR`、`HF_ENDPOINT`、`HF_TOKEN` 自定义。

---

## 用法

### 命令行（CLI）

```bash
# 查看所有预设
breeze-tts --list-presets

# 1. 零样本音色设计（无需参考音频）
breeze-tts "[笑] 欢迎回到本地实验室，今晚我们来测试极限压缩后的语音效果。" \
  --instruct "一位声音清晰、温和自信的年轻女性，语速自然流畅。" \
  -o design.wav --stats

# 2. 声音克隆（默认 q3-q4 + offload-te：1.07 GB Active，2.43x 实时）
breeze-tts "明天上午十点我们开个短会，把本地语音服务的延迟再核对一遍。" \
  --ref-audio reference.wav \
  --ref-text reference.txt \
  -o clone.wav --stats

# 3. 声音导演（保留参考音色 + 自然语言调控情绪与语速）
breeze-tts "[叹气] 这件事拖了太久，今天我们必须把核心问题彻底解决掉。" \
  --ref-audio reference.wav \
  --ref-text reference.txt \
  --instruct "语速稍慢，语气沉稳认真，略带关切。" \
  --cfg-scale 1.5 \
  -o direction.wav --stats
```

### Python API

```python
from breeze_tts_fast import BreezeTTSEngine

engine = BreezeTTSEngine(preset="q3-q4")
res = engine.synthesize(
    "我已经把 Breeze TTS 部署在本地 Mac 上了，现在内存占用控制在两个 G 以内。",
    ref_audio_path="reference.wav",
    ref_text="参考音频对应的准确文本。",
)
print(f"时长: {res.duration_s:.2f}s | 耗时: {res.total_s:.2f}s ({res.rtfx:.2f}x) | 首包: {res.ttfa_ms:.0f}ms")
```

### OpenAI 兼容 HTTP 与流式服务端

```bash
breeze-tts-server --host 127.0.0.1 --port 18094 --preset q3-q4 \
  --ref-wav reference.wav --ref-txt reference.txt

# 整段 WAV
curl -sS -X POST http://127.0.0.1:18094/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input": "你好，这是本地 Breeze-TTS-2 服务。"}' \
  --output hello.wav

# 24 kHz PCM16 真流式输出
curl -sS -N -X POST http://127.0.0.1:18094/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input": "[笑] 流式语音测试。", "voice": "design", "instruct": "清晰自然的播音腔。", "stream": true}' \
  --output stream.pcm
```

---

## 全档位实测数据（Apple M2 Max / 32 GB）

在冻结的 6 句评测集（中文日常、中文长句、英文日常、中英混读、CFG=4 情绪导演 `[叹气]`、CFG=4 音色设计 `[笑]`）上测得，使用本地 `cohere-asr-mlx`（`2.0` `q8-q6`）回读校验 CER：

| 预设 / 配置 | 磁盘 | MLX Active | MLX Peak | Clone 首包 | Clone 速度 | CFG=4 速度 | 平均 CER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bf16`（裁剪后基线） | 5.65 GB | 5.65 GB | 8.17 GB | — | 0.98× | 0.46× | 2.96% |
| `q4-q6`（Polyphase 重写前） | 1.84 GB | 1.85 GB | 4.38 GB | — | 1.99× | 1.31× | 2.63% |
| `q4-q4`（`offload-te=False`, v2） | 1.74 GB | 1.77 GB | 2.41 GB | **222 ms** | **2.51×** | **1.89×** | 3.01% |
| `q4-q4`（`offload-te=True`, v2） | 1.74 GB | 1.25 GB | 1.90 GB | 296 ms | **2.51×** | 1.71× | 4.15% |
| `q3-q6`（`offload-te=True`, v2） | 1.59 GB | 1.17 GB | 1.81 GB | 299 ms | 2.06× | 1.39× | 3.75% |
| **`q3-q4`（`offload-te=True`, v2）** *(默认)* | **1.45 GB** | **1.07 GB** | **1.71 GB** | **295 ms** | **2.43×** | **1.73×** | **2.23%** |
| `q2-q4`（`offload-te=True`）*(负对照)* | 1.20 GB | 0.87 GB | 3.39 GB | — | 2.34× | 1.69× | 111.7% *(崩溃)* |

> **量化底线实证**：Backbone 压到 Q2（`q2-q4`）时语音清晰度彻底崩溃（CER `111.7%`）；**Q3 Backbone + Q4 Depth Decoder（`q3-q4`）** 是综合甜点位。

### 复现评测

```bash
python bench/bench.py --ref-audio reference.wav --ref-text reference.txt --preset q3-q4
```

---

## 开源协议

- **代码协议**：[MIT License](LICENSE)
- **模型权重**：[BreezeBlue/Breeze-TTS-2](https://huggingface.co/BreezeBlue/Breeze-TTS-2)（研究与非商用协议）
- **底层框架**：基于 [Apple MLX](https://github.com/ml-explore/mlx) 与 [mlx-audio](https://github.com/Blaizzy/mlx-audio) 构建
