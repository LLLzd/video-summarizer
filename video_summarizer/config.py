from __future__ import annotations

import os
from pathlib import Path

# faster-whisper 默认从 HuggingFace 拉权重；国内直连易超时。
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
OUTPUT_DIR = DATA_DIR / "outputs"
MODEL_DIR = DATA_DIR / "models"

# ModelScope model id — Qwen2.5-3B-Instruct fits M1 16GB in float16/MPS.
DEFAULT_QWEN_MODEL = "Qwen/Qwen2.5-3B-Instruct"
DEFAULT_WHISPER_MODEL = "small"

# Keep whisper small/medium; large models compete with Qwen on 16GB.
WHISPER_CHOICES = ("tiny", "base", "small", "medium")


def ensure_dirs() -> None:
    for path in (DATA_DIR, CACHE_DIR, OUTPUT_DIR, MODEL_DIR):
        path.mkdir(parents=True, exist_ok=True)
