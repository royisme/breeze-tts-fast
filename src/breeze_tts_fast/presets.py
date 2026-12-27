"""Quantization presets and Hugging Face snapshot resolver for Breeze-TTS-2."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_REPO_ID = "mlx-community/Breeze-TTS-2-mlx"


@dataclass(frozen=True)
class QuantPreset:
    name: str
    description: str
    te_bits: int | None
    te_embed_bits: int | None
    backbone_bits: int | None
    depth_bits: int | None
    depth_head_bits: int | None
    group_size: int = 64
    vocoder_bf16: bool = True
    default_offload_te: bool = True
    aliases: tuple[str, ...] = ()

    def fingerprint(self) -> str:
        payload = (
            f"{self.te_bits}:{self.te_embed_bits}:{self.backbone_bits}:"
            f"{self.depth_bits}:{self.depth_head_bits}:g{self.group_size}:v{int(self.vocoder_bf16)}"
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:8]


PRESETS: dict[str, QuantPreset] = {
    "q3-q4": QuantPreset(
        name="q3-q4",
        description="Default sweet spot: Q3 Backbone/TE + Q4 Depth Decoder + BF16 Vocoder (1.45 GB disk, 1.07 GB active, 1.71 GB peak, 2.43x RT)",
        te_bits=3,
        te_embed_bits=3,
        backbone_bits=3,
        depth_bits=4,
        depth_head_bits=4,
        default_offload_te=True,
        aliases=("default", "sweetspot"),
    ),
    "q4-q4": QuantPreset(
        name="q4-q4",
        description="Fastest 4-bit: Q4 Backbone/TE + Q4 Depth Decoder + BF16 Vocoder (1.74 GB disk, 1.25-1.77 GB active, 2.51x RT, 222 ms TTFA)",
        te_bits=4,
        te_embed_bits=4,
        backbone_bits=4,
        depth_bits=4,
        depth_head_bits=4,
        default_offload_te=False,
        aliases=("fast",),
    ),
    "q3-q6": QuantPreset(
        name="q3-q6",
        description="Conservative Q3 Backbone + Q6 Depth Decoder + BF16 Vocoder (1.59 GB disk, 1.17 GB active, 2.06x RT)",
        te_bits=3,
        te_embed_bits=4,
        backbone_bits=3,
        depth_bits=6,
        depth_head_bits=6,
        default_offload_te=True,
    ),
    "q4-q6": QuantPreset(
        name="q4-q6",
        description="High-precision mixed: Q4 Backbone/TE + Q6 Depth Decoder + BF16 Vocoder (1.84 GB disk, 1.32-1.85 GB active)",
        te_bits=4,
        te_embed_bits=4,
        backbone_bits=4,
        depth_bits=6,
        depth_head_bits=6,
        default_offload_te=False,
        aliases=("hq",),
    ),
    "bf16": QuantPreset(
        name="bf16",
        description="Lossless BF16 reference (5.65 GB active, 8.17 GB peak, 0.98x RT)",
        te_bits=None,
        te_embed_bits=None,
        backbone_bits=None,
        depth_bits=None,
        depth_head_bits=None,
        default_offload_te=False,
    ),
}

_ALIAS_MAP: dict[str, str] = {}
for _k, _p in PRESETS.items():
    _ALIAS_MAP[_k.lower()] = _k
    for _a in _p.aliases:
        _ALIAS_MAP[_a.lower()] = _k


def default_cache_root() -> Path:
    env_dir = os.environ.get("BREEZE_TTS_CACHE_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / ".cache" / "breeze-tts-fast"


def get_preset(name: str) -> QuantPreset:
    key = _ALIAS_MAP.get(name.strip().lower())
    if key is None:
        valid = ", ".join(PRESETS.keys())
        raise ValueError(f"Unknown preset {name!r}. Valid presets: {valid}")
    return PRESETS[key]


def _has_model_files(directory: Path) -> bool:
    return (
        directory.is_dir()
        and (directory / "config.json").exists()
        and (directory / "audio_tokenizer" / "config.json").exists()
    )


def resolve_model_dir(
    model_dir: str | Path | None = None,
    repo_id: str = DEFAULT_REPO_ID,
    cache_root: Path | None = None,
) -> Path:
    """Resolve an explicit model directory, local HF snapshot, or download from Hugging Face."""
    if model_dir is not None:
        p = Path(model_dir).expanduser().resolve()
        if not _has_model_files(p):
            raise FileNotFoundError(f"Invalid Breeze-TTS-2 model directory: {p}")
        return p

    env_model = os.environ.get("BREEZE_TTS_MODEL_DIR")
    if env_model:
        p = Path(env_model).expanduser().resolve()
        if _has_model_files(p):
            return p

    hf_hub = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub"))
    snap_root = hf_hub / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    if snap_root.is_dir():
        for snap in sorted(snap_root.iterdir(), reverse=True):
            if _has_model_files(snap):
                return snap

    root = cache_root or default_cache_root()
    local_dir = root / "models" / repo_id.replace("/", "--")
    if _has_model_files(local_dir):
        return local_dir

    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id, local_dir=str(local_dir)))
