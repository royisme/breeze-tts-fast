"""Optimized Apple Silicon MLX inference engine for Breeze-TTS-2."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import subprocess
import tempfile
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_map

from mlx_audio.lm.models.cache import KVCache
from mlx_audio.tts.models.breeze_tts.breeze_tts import Model as BreezeModel
from mlx_audio.tts.models.breeze_tts.config import ModelConfig
from mlx_audio.tts.models.qwen3_tts.config import (
    Qwen3TTSTokenizerConfig,
    Qwen3TTSTokenizerDecoderConfig,
    Qwen3TTSTokenizerEncoderConfig,
    filter_dict_for_dataclass,
)
from mlx_audio.tts.models.qwen3_tts.speech_tokenizer import (
    DecoderBlockUpsample,
    Qwen3TTSSpeechTokenizer,
)

from .presets import (
    DEFAULT_REPO_ID,
    PRESETS,
    QuantPreset,
    default_cache_root,
    get_preset,
    resolve_model_dir,
)


@dataclass
class SynthesisResult:
    audio: np.ndarray
    sample_rate: int
    duration_s: float
    total_s: float
    ttfa_ms: float
    frames: int
    rtf: float
    rtfx: float


def load_audio_mono_f32(path: str | Path, target_sr: int = 24000) -> mx.array:
    src = Path(path)
    if src.suffix.lower() == ".wav":
        with wave.open(str(src), "rb") as wf:
            if wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == target_sr:
                raw = wf.readframes(wf.getnframes())
                arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                return mx.array(arr)

    fd, tmp_wav = tempfile.mkstemp(prefix="breeze-tts-ref-", suffix=".wav")
    os.close(fd)
    try:
        subprocess.run(
            ["/usr/bin/afconvert", "-f", "WAVE", "-d", f"LEI16@{target_sr}", "-c", "1", str(src), tmp_wav],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        with wave.open(tmp_wav, "rb") as wf:
            raw = wf.readframes(wf.getnframes())
            arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            return mx.array(arr)
    finally:
        try:
            os.unlink(tmp_wav)
        except OSError:
            pass


class QuantizableTextEmbedding(nn.Module):
    """Replaces _TextEmbedding so nn.quantize can compress the 262k x 1152 table."""

    def __init__(self, vocab_size: int, hidden_size: int, eoi_token_index: int):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.eoi_embedding = mx.zeros((hidden_size,))
        self.eoi_token_index = eoi_token_index
        self.scale = hidden_size ** 0.5

    def __call__(self, input_ids: mx.array) -> mx.array:
        embeds = self.embed(input_ids) * self.scale
        return mx.where(
            (input_ids == self.eoi_token_index)[..., None],
            self.eoi_embedding,
            embeds,
        )


class QuantizableCodebooksHead(nn.Module):
    """Splits [15, hidden, vocab] tensor into 15 nn.Linear heads for quantization & fast matmul."""

    def __init__(self, num_heads: int, hidden_size: int, vocab_size: int):
        super().__init__()
        self.heads = [nn.Linear(hidden_size, vocab_size, bias=False) for _ in range(num_heads)]

    def project(self, head_idx: int, x: mx.array) -> mx.array:
        return self.heads[head_idx](x)


class PolyphaseUpsample(nn.Module):
    """Polyphase conv1d rewrite of causal ConvTranspose1d (K=2s, stride=s).

    Eliminates zero-dilated im2col buffers in MLX ConvTranspose1d while matching
    the original output within 1-2 bf16 ULPs (~115 dB SNR).
    """

    def __init__(self, orig: DecoderBlockUpsample):
        super().__init__()
        w = orig.conv.weight
        out_dim, kernel_size, in_dim = w.shape
        s = kernel_size // 2
        self.out_dim = out_dim
        self.upsample_rate = s

        w0 = mx.transpose(w[:, s:, :], (1, 0, 2)).reshape(s * out_dim, in_dim)
        w1 = mx.transpose(w[:, :s, :], (1, 0, 2)).reshape(s * out_dim, in_dim)
        self.w2 = mx.stack([w0, w1], axis=1)
        self.bias = orig.conv.bias if "bias" in orig.conv else None
        self._prev: mx.array | None = None

    def __call__(self, x: mx.array) -> mx.array:
        b, t, c = x.shape
        x_pad = mx.concatenate([mx.zeros((b, 1, c), dtype=x.dtype), x], axis=1)
        y = mx.conv1d(x_pad, self.w2.astype(x.dtype))
        y = y.reshape(b, t * self.upsample_rate, self.out_dim)
        if self.bias is not None:
            y = y + self.bias.astype(x.dtype)
        return y

    def step(self, x: mx.array) -> mx.array:
        b, t, c = x.shape
        prev = mx.zeros((b, 1, c), dtype=x.dtype) if self._prev is None else self._prev
        self._prev = x[:, -1:, :]
        x_pad = mx.concatenate([prev, x], axis=1)
        y = mx.conv1d(x_pad, self.w2.astype(x.dtype))
        y = y.reshape(b, t * self.upsample_rate, self.out_dim)
        if self.bias is not None:
            y = y + self.bias.astype(x.dtype)
        return y

    def reset_state(self) -> None:
        self._prev = None


def _apply_polyphase_upsample(vocoder: Qwen3TTSSpeechTokenizer) -> None:
    if vocoder.decoder is None or not hasattr(vocoder.decoder, "decoder"):
        return
    for mod in vocoder.decoder.decoder:
        if hasattr(mod, "block") and isinstance(mod.block, list):
            for idx, layer in enumerate(mod.block):
                if isinstance(layer, DecoderBlockUpsample):
                    mod.block[idx] = PolyphaseUpsample(layer)
    mx.eval(vocoder.decoder.parameters())


def _patch_model_for_compression(model: BreezeModel) -> None:
    # Drop 100% unused embed_text_tokens (262158 x 2048 = 1.07 GB BF16 dead weight).
    if hasattr(model, "embed_text_tokens"):
        del model["embed_text_tokens"]

    old_emb = model.text_encoder.embed_tokens
    vocab_size, hidden_size = old_emb.weight.shape
    model.text_encoder.embed_tokens = QuantizableTextEmbedding(
        vocab_size, hidden_size, old_emb.eoi_token_index
    )

    old_head = model.depth_decoder.codebooks_head
    num_heads, d_hidden, d_vocab = old_head.weight.shape
    model.depth_decoder.codebooks_head = QuantizableCodebooksHead(num_heads, d_hidden, d_vocab)


def _remap_raw_weights(weights: dict[str, mx.array]) -> dict[str, mx.array]:
    remapped: dict[str, mx.array] = {}
    for k, v in weights.items():
        if k.startswith("embed_text_tokens.") or k.startswith("codec_model."):
            continue
        if k == "text_encoder.embed_tokens.weight":
            remapped["text_encoder.embed_tokens.embed.weight"] = v
            continue
        if k == "depth_decoder.codebooks_head.weight":
            for i in range(v.shape[0]):
                remapped[f"depth_decoder.codebooks_head.heads.{i}.weight"] = mx.transpose(v[i], (1, 0))
            continue
        remapped[k] = v
    return remapped


def _make_class_predicate(preset: QuantPreset):
    def predicate(path: str, module: nn.Module):
        if not hasattr(module, "to_quantized"):
            return False
        weight = getattr(module, "weight", None)
        if weight is None or weight.shape[-1] % preset.group_size != 0:
            return False

        if path == "text_encoder.embed_tokens.embed":
            return {"bits": preset.te_embed_bits, "group_size": preset.group_size} if preset.te_embed_bits is not None else False
        if path.startswith("text_encoder.") or path == "text_encoder_proj":
            return {"bits": preset.te_bits, "group_size": preset.group_size} if preset.te_bits is not None else False
        if path.startswith("backbone_model.") or path == "lm_head":
            return {"bits": preset.backbone_bits, "group_size": preset.group_size} if preset.backbone_bits is not None else False
        if path.startswith("depth_decoder.codebooks_head."):
            return {"bits": preset.depth_head_bits, "group_size": preset.group_size} if preset.depth_head_bits is not None else False
        if path.startswith("depth_decoder."):
            return {"bits": preset.depth_bits, "group_size": preset.group_size} if preset.depth_bits is not None else False
        return False

    return predicate


def _build_vocoder_decoder_only(codec_path: Path, bf16: bool = True) -> Qwen3TTSSpeechTokenizer:
    config_data = json.loads((codec_path / "config.json").read_text(encoding="utf-8"))
    dec_cfg = Qwen3TTSTokenizerDecoderConfig(
        **filter_dict_for_dataclass(Qwen3TTSTokenizerDecoderConfig, config_data["decoder_config"])
    )
    st_cfg = Qwen3TTSTokenizerConfig(decoder_config=dec_cfg, encoder_config=None)
    for k, v in config_data.items():
        if k not in ("decoder_config", "encoder_config") and hasattr(st_cfg, k):
            setattr(st_cfg, k, v)
    codec = Qwen3TTSSpeechTokenizer(st_cfg)
    if bf16 and codec.decoder is not None:
        params = tree_map(
            lambda x: x.astype(mx.bfloat16) if isinstance(x, mx.array) and x.dtype == mx.float32 else x,
            codec.decoder.parameters(),
        )
        codec.decoder.update(params)
    return codec


def _load_vocoder_decoder_weights(codec_path: Path, codec: Qwen3TTSSpeechTokenizer, bf16: bool = True) -> None:
    raw = {}
    for wf in sorted(codec_path.glob("*.safetensors")):
        raw.update(mx.load(str(wf)))
    sanitized = Qwen3TTSSpeechTokenizer.sanitize(raw)
    dec_only = {k: v for k, v in sanitized.items() if k.startswith("decoder.")}
    if bf16:
        dec_only = {
            k: (v.astype(mx.bfloat16) if isinstance(v, mx.array) and v.dtype == mx.float32 else v)
            for k, v in dec_only.items()
        }
    codec.load_weights(list(dec_only.items()), strict=True)
    mx.eval(codec.parameters())
    codec.eval()


def _encode_ref_audio_ephemeral(codec_path: Path, ref_audio_path: Path, target_sr: int) -> mx.array:
    """Loads encoder weights temporarily to extract ref_codes, then immediately frees them."""
    config_data = json.loads((codec_path / "config.json").read_text(encoding="utf-8"))
    enc_cfg = Qwen3TTSTokenizerEncoderConfig(
        **filter_dict_for_dataclass(Qwen3TTSTokenizerEncoderConfig, config_data["encoder_config"])
    )
    dec_cfg = Qwen3TTSTokenizerDecoderConfig(
        **filter_dict_for_dataclass(Qwen3TTSTokenizerDecoderConfig, config_data["decoder_config"])
    )
    st_cfg = Qwen3TTSTokenizerConfig(decoder_config=dec_cfg, encoder_config=enc_cfg)
    for k, v in config_data.items():
        if k not in ("decoder_config", "encoder_config") and hasattr(st_cfg, k):
            setattr(st_cfg, k, v)
    codec = Qwen3TTSSpeechTokenizer(st_cfg)
    codec.decoder = None

    raw = {}
    for wf in sorted(codec_path.glob("*.safetensors")):
        raw.update(mx.load(str(wf)))
    sanitized = Qwen3TTSSpeechTokenizer.sanitize(raw)
    enc_only = {k: v for k, v in sanitized.items() if k.startswith("encoder_model.")}
    codec.load_weights(list(enc_only.items()), strict=False)
    quantizer = codec.encoder_model.quantizer
    for layer in quantizer.rvq_first.vq.layers + quantizer.rvq_rest.vq.layers:
        layer.codebook.update_in_place()
    mx.eval(codec.encoder_model.parameters())
    codec.eval()

    audio = load_audio_mono_f32(ref_audio_path, target_sr=target_sr)
    audio_3d = audio[None, None, :]
    codes = mx.transpose(codec.encode(audio_3d), (0, 2, 1))
    mx.eval(codes)

    del raw, sanitized, enc_only, codec, audio, audio_3d
    gc.collect()
    mx.clear_cache()
    return codes


def _load_tokenizer(model_dir: Path):
    from transformers import PreTrainedTokenizerFast

    tok_cfg = json.loads((model_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    for key in ("tokenizer_class", "model_max_length", "clean_up_tokenization_spaces", "added_tokens_decoder"):
        tok_cfg.pop(key, None)
    return PreTrainedTokenizerFast(tokenizer_file=str(model_dir / "tokenizer.json"), **tok_cfg)


def _instantiate_skeleton(model_dir: Path) -> BreezeModel:
    cfg_dict = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    cfg = ModelConfig.from_dict(cfg_dict)
    model = BreezeModel(cfg)
    _patch_model_for_compression(model)
    model.tokenizer = _load_tokenizer(model_dir)
    return model


def _cache_files(quant_dir: Path, preset: QuantPreset) -> tuple[Path, Path, Path]:
    base = quant_dir / f"breeze-tts-2-{preset.name}-{preset.fingerprint()}"
    return (
        base.with_suffix(".core.safetensors"),
        base.with_suffix(".te.safetensors"),
        quant_dir / f"breeze-tts-2-vocoder-dec-{'bf16' if preset.vocoder_bf16 else 'fp32'}.safetensors",
    )


def ensure_quantized_cache(
    model_dir: Path,
    preset: QuantPreset,
    quant_dir: Path,
) -> tuple[Path, Path, Path, bool]:
    core_file, te_file, voc_file = _cache_files(quant_dir, preset)
    if core_file.exists() and te_file.exists() and voc_file.exists():
        return core_file, te_file, voc_file, True

    quant_dir.mkdir(parents=True, exist_ok=True)
    predicate = _make_class_predicate(preset)
    needs_quant = any(
        b is not None
        for b in (preset.te_bits, preset.te_embed_bits, preset.backbone_bits, preset.depth_bits, preset.depth_head_bits)
    )

    if not (core_file.exists() and te_file.exists()):
        model = _instantiate_skeleton(model_dir)
        raw = {}
        for wf in sorted(model_dir.glob("*.safetensors")):
            raw.update(mx.load(str(wf)))
        raw = BreezeModel.sanitize(raw)
        raw = _remap_raw_weights(raw)
        model.load_weights(list(raw.items()), strict=True)
        del raw

        if needs_quant:
            nn.quantize(model, class_predicate=predicate)
        mx.eval(model.parameters())
        model.eval()

        flat = dict(tree_flatten(model.parameters()))
        te_weights = {k: v for k, v in flat.items() if k.startswith("text_encoder.") or k.startswith("text_encoder_proj.")}
        core_weights = {k: v for k, v in flat.items() if k not in te_weights}

        tmp_core = core_file.with_suffix(".tmp.safetensors")
        tmp_te = te_file.with_suffix(".tmp.safetensors")
        mx.save_safetensors(str(tmp_core), core_weights)
        mx.save_safetensors(str(tmp_te), te_weights)
        os.replace(tmp_core, core_file)
        os.replace(tmp_te, te_file)

        del model, flat, te_weights, core_weights
        gc.collect()
        mx.clear_cache()

    if not voc_file.exists():
        codec_path = model_dir / "audio_tokenizer"
        voc = _build_vocoder_decoder_only(codec_path, bf16=preset.vocoder_bf16)
        _load_vocoder_decoder_weights(codec_path, voc, bf16=preset.vocoder_bf16)
        tmp_voc = voc_file.with_suffix(".tmp.safetensors")
        mx.save_safetensors(str(tmp_voc), dict(tree_flatten(voc.parameters())))
        os.replace(tmp_voc, voc_file)
        del voc
        gc.collect()
        mx.clear_cache()

    return core_file, te_file, voc_file, False


def _clone_kv_cache(src: list[KVCache]) -> list[KVCache]:
    cloned: list[KVCache] = []
    for layer_cache in src:
        c = KVCache()
        if layer_cache.keys is not None and layer_cache.values is not None:
            c.keys = mx.array(layer_cache.keys[:, :, : layer_cache.offset, :])
            c.values = mx.array(layer_cache.values[:, :, : layer_cache.offset, :])
            c.offset = layer_cache.offset
        cloned.append(c)
    return cloned


class CompiledDepthDecoder:
    """Single-graph compiled 15-step Depth Decoder supporting batch=1 (clone) and batch=2 (CFG)."""

    def __init__(self, depth_decoder):
        self.dd = depth_decoder
        self.dm = depth_decoder.model
        self.num_layers = len(self.dm.layers)
        self.num_heads = self.dm.layers[0].self_attn.n_heads
        self.num_kv_heads = self.dm.layers[0].self_attn.n_kv_heads
        self.head_dim = self.dm.layers[0].self_attn.head_dim
        self.num_steps = self.dm.num_codebooks - 1
        self.max_seq = self.num_steps + 1
        self.vocab_size = self.dm.vocab_size

        reserved = mx.arange(self.vocab_size) >= 2048
        self.reserved_mask = mx.where(reserved, mx.array(-1e9, dtype=mx.float32), mx.array(0.0, dtype=mx.float32))
        self.causal_mask_2 = mx.array([[0.0, -1e9], [0.0, 0.0]], dtype=mx.bfloat16)

        self._compiled_b1: dict[int, object] = {}
        self._compiled_b2: dict[int, object] = {}

    def _forward_layers(
        self,
        x: mx.array,
        batch: int,
        pos_start: int,
        seq_len: int,
        k_bufs: list[mx.array],
        v_bufs: list[mx.array],
        mask: mx.array | None,
    ) -> tuple[mx.array, list[mx.array], list[mx.array]]:
        new_ks = []
        new_vs = []
        end_pos = pos_start + seq_len

        for i, layer in enumerate(self.dm.layers):
            residual = x
            h = layer.input_layernorm(x)
            attn = layer.self_attn
            q = attn.q_proj(h).reshape(batch, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
            k = attn.k_proj(h).reshape(batch, seq_len, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            v = attn.v_proj(h).reshape(batch, seq_len, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

            q = attn.rope(q, offset=pos_start)
            k = attn.rope(k, offset=pos_start)

            kb = mx.slice_update(k_bufs[i], k, mx.array([0, 0, pos_start, 0]), axes=(0, 1, 2, 3))
            vb = mx.slice_update(v_bufs[i], v, mx.array([0, 0, pos_start, 0]), axes=(0, 1, 2, 3))
            new_ks.append(kb)
            new_vs.append(vb)

            out = mx.fast.scaled_dot_product_attention(
                q, kb[:, :, :end_pos, :], vb[:, :, :end_pos, :], scale=attn.scale, mask=mask
            )
            out = out.transpose(0, 2, 1, 3).reshape(batch, seq_len, -1)
            x = residual + attn.o_proj(out)

            residual = x
            x = residual + layer.mlp(layer.post_attention_layernorm(x))

        return self.dm.norm(x), new_ks, new_vs

    def _sample_1d(self, logits_1d: mx.array, gumbel_1d: mx.array, inv_temp: mx.array, top_k: int) -> mx.array:
        scaled = (logits_1d.astype(mx.float32) + self.reserved_mask) * inv_temp
        if 0 < top_k < self.vocab_size:
            kth = mx.partition(scaled, kth=self.vocab_size - top_k)[self.vocab_size - top_k]
            scaled = mx.where(scaled < kth, mx.array(-1e9, dtype=mx.float32), scaled)
        return mx.argmax(scaled + gumbel_1d).astype(mx.int32)

    def _get_b1(self, top_k: int):
        fn = self._compiled_b1.get(top_k)
        if fn is None:
            def run_15_b1(
                cond_hidden: mx.array,
                first_token: mx.array,
                gumbel_noise: mx.array,
                inv_temp: mx.array,
            ) -> mx.array:
                dtype = cond_hidden.dtype
                k_bufs = [mx.zeros((1, self.num_kv_heads, self.max_seq, self.head_dim), dtype=dtype) for _ in range(self.num_layers)]
                v_bufs = [mx.zeros((1, self.num_kv_heads, self.max_seq, self.head_dim), dtype=dtype) for _ in range(self.num_layers)]

                bh = cond_hidden
                if self.dm.backbone_hidden_state_projector is not None:
                    bh = self.dm.backbone_hidden_state_projector(bh)
                tok0_emb = self.dm.embed_tokens(first_token.reshape(1, 1))
                x0 = self.dm.inputs_embeds_projector(mx.concatenate([bh[:, None, :], tok0_emb], axis=1))
                h, k_bufs, v_bufs = self._forward_layers(x0, 1, 0, 2, k_bufs, v_bufs, self.causal_mask_2)

                logits = self.dd.codebooks_head.project(0, h[:, -1, :])[0]
                prev = self._sample_1d(logits, gumbel_noise[0], inv_temp, top_k)
                codes = [first_token.reshape(()).astype(mx.int32), prev]

                for step in range(1, self.num_steps):
                    emb = self.dm.embed_tokens(prev.reshape(1, 1) + step * self.vocab_size)
                    x_s = self.dm.inputs_embeds_projector(emb)
                    h, k_bufs, v_bufs = self._forward_layers(x_s, 1, step + 1, 1, k_bufs, v_bufs, None)
                    logits = self.dd.codebooks_head.project(step, h[:, -1, :])[0]
                    prev = self._sample_1d(logits, gumbel_noise[step], inv_temp, top_k)
                    codes.append(prev)

                return mx.stack(codes, axis=0)

            fn = mx.compile(run_15_b1)
            self._compiled_b1[top_k] = fn
        return fn

    def _get_b2(self, top_k: int):
        fn = self._compiled_b2.get(top_k)
        if fn is None:
            def run_15_b2(
                both_hidden: mx.array,
                first_token: mx.array,
                gumbel_noise: mx.array,
                inv_temp: mx.array,
                cfg_scale: mx.array,
            ) -> mx.array:
                dtype = both_hidden.dtype
                k_bufs = [mx.zeros((2, self.num_kv_heads, self.max_seq, self.head_dim), dtype=dtype) for _ in range(self.num_layers)]
                v_bufs = [mx.zeros((2, self.num_kv_heads, self.max_seq, self.head_dim), dtype=dtype) for _ in range(self.num_layers)]

                bh = both_hidden
                if self.dm.backbone_hidden_state_projector is not None:
                    bh = self.dm.backbone_hidden_state_projector(bh)
                tok0_ids = mx.broadcast_to(first_token.reshape(1, 1), (2, 1))
                tok0_emb = self.dm.embed_tokens(tok0_ids)
                x0 = self.dm.inputs_embeds_projector(mx.concatenate([bh[:, None, :], tok0_emb], axis=1))
                h, k_bufs, v_bufs = self._forward_layers(x0, 2, 0, 2, k_bufs, v_bufs, self.causal_mask_2)

                logits2 = self.dd.codebooks_head.project(0, h[:, -1, :])
                logits = logits2[1] + cfg_scale * (logits2[0] - logits2[1])
                prev = self._sample_1d(logits, gumbel_noise[0], inv_temp, top_k)
                codes = [first_token.reshape(()).astype(mx.int32), prev]

                for step in range(1, self.num_steps):
                    ids = mx.broadcast_to(prev.reshape(1, 1) + step * self.vocab_size, (2, 1))
                    emb = self.dm.embed_tokens(ids)
                    x_s = self.dm.inputs_embeds_projector(emb)
                    h, k_bufs, v_bufs = self._forward_layers(x_s, 2, step + 1, 1, k_bufs, v_bufs, None)
                    logits2 = self.dd.codebooks_head.project(step, h[:, -1, :])
                    logits = logits2[1] + cfg_scale * (logits2[0] - logits2[1])
                    prev = self._sample_1d(logits, gumbel_noise[step], inv_temp, top_k)
                    codes.append(prev)

                return mx.stack(codes, axis=0)

            fn = mx.compile(run_15_b2)
            self._compiled_b2[top_k] = fn
        return fn

    def __call__(
        self,
        cond_hidden: mx.array,
        first_token: mx.array,
        temperature: float,
        top_k: int = 50,
        uncond_hidden: mx.array | None = None,
        cfg_scale: float = 1.0,
    ) -> mx.array:
        if temperature <= 1e-5:
            gumbel = mx.zeros((self.num_steps, self.vocab_size), dtype=mx.float32)
            inv_temp = mx.array(1.0, dtype=mx.float32)
        else:
            u = mx.random.uniform(low=1e-6, high=1.0 - 1e-6, shape=(self.num_steps, self.vocab_size))
            gumbel = -mx.log(-mx.log(u))
            inv_temp = mx.array(1.0 / temperature, dtype=mx.float32)

        if uncond_hidden is None or cfg_scale == 1.0:
            return self._get_b1(top_k)(cond_hidden, first_token, gumbel, inv_temp)
        both = mx.concatenate([cond_hidden, uncond_hidden], axis=0)
        return self._get_b2(top_k)(both, first_token, gumbel, inv_temp, mx.array(cfg_scale, dtype=mx.float32))


@dataclass
class VoiceCacheEntry:
    ref_codes: mx.array
    ref_text: str
    speaker: str
    prefix_kv: list[KVCache]


class OptimizedBreezeTTSEngine:
    def __init__(
        self,
        preset: str = "q3-q4",
        *,
        model_dir: str | Path | None = None,
        repo_id: str = DEFAULT_REPO_ID,
        cache_root: str | Path | None = None,
        cache_limit_mb: int = 128,
        offload_text_encoder: bool | None = None,
    ) -> None:
        self.preset = get_preset(preset)
        root = Path(cache_root).expanduser() if cache_root is not None else default_cache_root()
        self.cache_root = root
        self.quant_dir = root / "quantized"
        self.model_dir = resolve_model_dir(model_dir=model_dir, repo_id=repo_id, cache_root=root)
        self.offload_text_encoder = (
            self.preset.default_offload_te if offload_text_encoder is None else offload_text_encoder
        )

        mx.set_cache_limit(cache_limit_mb * 1024 * 1024)

        t0 = time.perf_counter()
        self.core_file, self.te_file, self.voc_file, self.loaded_from_cache = ensure_quantized_cache(
            self.model_dir, self.preset, self.quant_dir
        )

        self.model = _instantiate_skeleton(self.model_dir)
        predicate = _make_class_predicate(self.preset)
        needs_quant = any(
            b is not None
            for b in (
                self.preset.te_bits,
                self.preset.te_embed_bits,
                self.preset.backbone_bits,
                self.preset.depth_bits,
                self.preset.depth_head_bits,
            )
        )
        if needs_quant:
            nn.quantize(self.model, class_predicate=predicate)

        self.model.load_weights(str(self.core_file), strict=False)
        if not self.offload_text_encoder:
            self.model.load_weights(str(self.te_file), strict=False)
            mx.eval(self.model.parameters())
        else:
            del self.model["text_encoder"]
            del self.model["text_encoder_proj"]
            mx.eval(self.model.parameters())

        self.model.eval()

        codec_path = self.model_dir / "audio_tokenizer"
        self.vocoder = _build_vocoder_decoder_only(codec_path, bf16=self.preset.vocoder_bf16)
        self.vocoder.load_weights(str(self.voc_file), strict=True)
        mx.eval(self.vocoder.parameters())
        _apply_polyphase_upsample(self.vocoder)
        self.vocoder.eval()
        self.decode_upsample_rate = getattr(self.vocoder, "decode_upsample_rate", 1920)

        self.sample_rate = self.model.sample_rate
        self.compiled_depth = CompiledDepthDecoder(self.model.depth_decoder)

        v_lm = self.model.vocab_size + 1
        mask_arr = np.zeros((v_lm,), dtype=np.float32)
        mask_arr[2048 : self.model.vocab_size] = -1e9
        self._lm_reserved_mask = mx.array(mask_arr)

        self._voice_cache: dict[str, VoiceCacheEntry] = {}
        mx.clear_cache()
        self.load_s = time.perf_counter() - t0

    def disk_footprint_bytes(self) -> dict[str, int]:
        core_b = self.core_file.stat().st_size
        te_b = self.te_file.stat().st_size
        voc_b = self.voc_file.stat().st_size
        return {
            "core_bytes": core_b,
            "te_bytes": te_b,
            "vocoder_dec_bytes": voc_b,
            "total_bytes": core_b + te_b + voc_b,
        }

    def register_voice(self, ref_audio_path: str | Path, ref_text: str, voice_tag: str = "S0") -> VoiceCacheEntry:
        speaker = voice_tag if voice_tag.startswith("[") else f"[{voice_tag}]"
        p = Path(ref_audio_path).expanduser().resolve()
        st = p.stat()
        key = hashlib.sha256(f"{p}:{st.st_mtime_ns}:{st.st_size}:{speaker}:{ref_text}".encode()).hexdigest()[:16]
        entry = self._voice_cache.get(key)
        if entry is not None:
            return entry

        voice_dir = self.quant_dir / "voices"
        voice_dir.mkdir(parents=True, exist_ok=True)
        cache_npz = voice_dir / f"{key}.npz"
        if cache_npz.exists():
            arr = np.load(cache_npz)["ref_codes"]
            ref_codes = mx.array(arr, dtype=mx.int32)
        else:
            ref_codes = _encode_ref_audio_ephemeral(self.model_dir / "audio_tokenizer", p, self.sample_rate)
            np.savez(cache_npz, ref_codes=np.asarray(ref_codes, dtype=np.int32))

        ref_ids = mx.array(self.model.tokenizer(f"{speaker}{ref_text.strip()}", add_special_tokens=True)["input_ids"])
        ref_text_emb = self._encode_texts([ref_ids])[0]
        ref_audio_emb = self.model.backbone_model.embed_tokens(ref_codes)
        eos_codes = mx.full((1, 1, self.model.num_codebooks), self.model.config.codebook_eos_token_id, dtype=mx.int32)
        eos_emb = self.model.backbone_model.embed_tokens(eos_codes)
        prefix_emb = mx.concatenate([ref_text_emb, ref_audio_emb, eos_emb], axis=1)

        prefix_kv = self.model.backbone_model.make_cache()
        _ = self.model.backbone_model(input_embeddings=prefix_emb, cache=prefix_kv)
        mx.eval([c.keys for c in prefix_kv], [c.values for c in prefix_kv])
        mx.clear_cache()

        entry = VoiceCacheEntry(ref_codes=ref_codes, ref_text=ref_text.strip(), speaker=speaker, prefix_kv=prefix_kv)
        self._voice_cache[key] = entry
        return entry

    def _encode_texts(self, token_id_list: list[mx.array]) -> list[mx.array]:
        if not self.offload_text_encoder:
            out = []
            for ids in token_id_list:
                h = self.model.text_encoder(ids[None, :])
                out.append(self.model.text_encoder_proj(h))
            mx.eval(out)
            return out

        from mlx_audio.tts.models.breeze_tts.breeze_tts import _TextEncoder

        cfg = self.model.config
        text_cfg = _TextEncoder._normalize_config(cfg.text_encoder_config)
        te = _TextEncoder(text_cfg)
        old_emb = te.embed_tokens
        v_sz, h_sz = old_emb.weight.shape
        te.embed_tokens = QuantizableTextEmbedding(v_sz, h_sz, old_emb.eoi_token_index)
        proj = nn.Linear(text_cfg["hidden_size"], cfg.backbone_hidden_size, bias=False)

        class _TEWrapper(nn.Module):
            def __init__(self, enc, p):
                super().__init__()
                self.text_encoder = enc
                self.text_encoder_proj = p

        wrapper = _TEWrapper(te, proj)
        predicate = _make_class_predicate(self.preset)
        if self.preset.te_bits is not None or self.preset.te_embed_bits is not None:
            nn.quantize(wrapper, class_predicate=predicate)
        wrapper.load_weights(str(self.te_file), strict=True)
        mx.eval(wrapper.parameters())
        wrapper.eval()

        out = []
        for ids in token_id_list:
            h = wrapper.text_encoder(ids[None, :])
            out.append(wrapper.text_encoder_proj(h))
        mx.eval(out)

        del wrapper, te, proj
        gc.collect()
        mx.clear_cache()
        return out

    def _sample_first_codebook(
        self,
        logits: mx.array,
        generated_first: list[int],
        *,
        temperature: float,
        top_k: int,
        repetition_penalty: float,
    ) -> int:
        logits_f = logits.reshape(-1).astype(mx.float32)
        if repetition_penalty != 1.0 and generated_first:
            uniq = sorted(set(generated_first))
            idxs = mx.array(uniq, dtype=mx.int32)
            sel = mx.take(logits_f, idxs)
            pen = mx.where(sel < 0, sel * repetition_penalty, sel / repetition_penalty)
            logits_f = mx.put_along_axis(logits_f, idxs, pen, axis=-1)

        logits_f = logits_f + self._lm_reserved_mask
        if temperature <= 1e-5:
            return int(mx.argmax(logits_f).item())

        scaled = logits_f / temperature
        if 0 < top_k < scaled.shape[0]:
            kth = mx.partition(scaled, kth=scaled.shape[0] - top_k)[scaled.shape[0] - top_k]
            scaled = mx.where(scaled < kth, mx.array(-1e9, dtype=mx.float32), scaled)
        u = mx.random.uniform(low=1e-6, high=1.0 - 1e-6, shape=scaled.shape)
        gumbel = -mx.log(-mx.log(u))
        return int(mx.argmax(scaled + gumbel).item())

    def _streaming_decode_chunk(self, chunk_frames: list[mx.array]) -> np.ndarray:
        codes = mx.stack(chunk_frames, axis=0)
        codes_16_t = mx.transpose(codes, (1, 0))[None, :, :]
        wav = self.vocoder.decoder.streaming_step(codes_16_t)
        mx.eval(wav)
        return np.asarray(wav.reshape(-1), dtype=np.float32)

    def synthesize_stream(
        self,
        text: str,
        *,
        voice_tag: str = "S0",
        instruct: Optional[str] = None,
        ref_audio_path: Optional[str | Path] = None,
        ref_text: Optional[str] = None,
        cfg_scale: float = 1.0,
        temperature: float = 0.85,
        top_k: int = 50,
        repetition_penalty: float = 1.1,
        max_tokens: int = 500,
        first_chunk_frames: int = 4,
        chunk_frames: int = 8,
    ) -> Iterator[tuple[np.ndarray, dict]]:
        t0 = time.perf_counter()
        speaker = voice_tag if voice_tag.startswith("[") else f"[{voice_tag}]"

        voice_entry = None
        if ref_audio_path is not None:
            if not ref_text:
                raise ValueError("ref_text is required when ref_audio_path is provided.")
            voice_entry = self.register_voice(ref_audio_path, ref_text, voice_tag=voice_tag)

        use_cfg = bool(instruct) and cfg_scale != 1.0
        cond_str = f"{speaker}<ins_bos>{instruct}<ins_eos>{text}" if instruct else f"{speaker}{text}"
        text_ids_batch = [mx.array(self.model.tokenizer(cond_str, add_special_tokens=True)["input_ids"])]
        if use_cfg:
            uncond_str = f"{speaker}{text}"
            text_ids_batch.append(mx.array(self.model.tokenizer(uncond_str, add_special_tokens=True)["input_ids"]))

        encoded = self._encode_texts(text_ids_batch)
        cond_target_emb = encoded[0]
        uncond_target_emb = encoded[1] if use_cfg else None

        if voice_entry is not None:
            cond_cache = _clone_kv_cache(voice_entry.prefix_kv)
            uncond_cache = _clone_kv_cache(voice_entry.prefix_kv) if use_cfg else None
        else:
            cond_cache = self.model.backbone_model.make_cache()
            uncond_cache = self.model.backbone_model.make_cache() if use_cfg else None

        cond_hidden = self.model.backbone_model(input_embeddings=cond_target_emb, cache=cond_cache)[:, -1, :]
        uncond_hidden = None
        if use_cfg and uncond_target_emb is not None and uncond_cache is not None:
            uncond_hidden = self.model.backbone_model(input_embeddings=uncond_target_emb, cache=uncond_cache)[:, -1, :]
            mx.eval(cond_hidden, uncond_hidden)
        else:
            mx.eval(cond_hidden)

        self.vocoder.decoder.reset_streaming_state()

        pending: list[mx.array] = []
        generated_first: list[int] = []
        total_frames = 0
        next_chunk_size = first_chunk_frames
        ttfa_s: float | None = None

        for _ in range(max_tokens):
            cond_logits = self.model.lm_head(cond_hidden)
            if use_cfg and uncond_hidden is not None:
                uncond_logits = self.model.lm_head(uncond_hidden)
                logits = uncond_logits + cfg_scale * (cond_logits - uncond_logits)
            else:
                logits = cond_logits

            first = self._sample_first_codebook(
                logits,
                generated_first,
                temperature=temperature,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
            )
            if first == self.model.vocab_size:
                break
            generated_first.append(first)

            first_arr = mx.array(first, dtype=mx.int32)
            frame = self.compiled_depth(
                cond_hidden,
                first_arr,
                temperature=temperature,
                top_k=top_k,
                uncond_hidden=uncond_hidden if use_cfg else None,
                cfg_scale=cfg_scale if use_cfg else 1.0,
            )
            pending.append(frame)
            total_frames += 1

            cb_in = frame.reshape(1, 1, self.model.num_codebooks)
            cond_hidden = self.model.backbone_model(input_ids=cb_in, cache=cond_cache)[:, -1, :]
            if use_cfg and uncond_cache is not None:
                uncond_hidden = self.model.backbone_model(input_ids=cb_in, cache=uncond_cache)[:, -1, :]
                mx.async_eval(frame, cond_hidden, uncond_hidden)
            else:
                mx.async_eval(frame, cond_hidden)

            if len(pending) >= next_chunk_size:
                pcm = self._streaming_decode_chunk(pending)
                pending.clear()
                next_chunk_size = chunk_frames
                if ttfa_s is None:
                    ttfa_s = time.perf_counter() - t0
                yield pcm, {"ttfa_s": ttfa_s, "frames": total_frames, "final": False}

        if pending:
            pcm = self._streaming_decode_chunk(pending)
            pending.clear()
            if ttfa_s is None:
                ttfa_s = time.perf_counter() - t0
            yield pcm, {"ttfa_s": ttfa_s, "frames": total_frames, "final": True}

        self.vocoder.decoder.reset_streaming_state()

    def synthesize(self, text: str, **kwargs) -> SynthesisResult:
        t0 = time.perf_counter()
        chunks: list[np.ndarray] = []
        ttfa_s = 0.0
        n_frames = 0
        for pcm, info in self.synthesize_stream(text, **kwargs):
            chunks.append(pcm)
            ttfa_s = info["ttfa_s"]
            n_frames = info["frames"]
        elapsed = time.perf_counter() - t0
        audio = np.concatenate(chunks, axis=0) if chunks else np.zeros((0,), dtype=np.float32)
        dur = len(audio) / float(self.sample_rate)
        return SynthesisResult(
            audio=audio,
            sample_rate=self.sample_rate,
            duration_s=dur,
            total_s=elapsed,
            ttfa_ms=ttfa_s * 1000.0,
            frames=n_frames,
            rtf=elapsed / max(dur, 1e-6),
            rtfx=dur / max(elapsed, 1e-6),
        )


BreezeTTSEngine = OptimizedBreezeTTSEngine
