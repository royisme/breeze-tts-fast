"""Fast, ultra-low-memory Apple Silicon MLX inference engine for Breeze-TTS-2."""

from .engine import BreezeTTSEngine, OptimizedBreezeTTSEngine, SynthesisResult
from .presets import DEFAULT_REPO_ID, PRESETS, QuantPreset, get_preset, resolve_model_dir

__all__ = [
    "BreezeTTSEngine",
    "OptimizedBreezeTTSEngine",
    "SynthesisResult",
    "DEFAULT_REPO_ID",
    "PRESETS",
    "QuantPreset",
    "get_preset",
    "resolve_model_dir",
]
