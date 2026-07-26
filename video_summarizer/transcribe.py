from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .config import DEFAULT_WHISPER_MODEL, MODEL_DIR, ensure_dirs

ProgressCallback = Callable[[str], None]


@dataclass
class TranscriptResult:
    text: str
    language: str | None
    segments: list[dict]


def _pick_device() -> str:
    # faster-whisper/CTranslate2: CPU is the reliable path on Apple Silicon.
    return "cpu"


def transcribe_audio(
    audio_path: Path,
    *,
    model_size: str = DEFAULT_WHISPER_MODEL,
    language: str | None = "zh",
    on_progress: ProgressCallback | None = None,
) -> TranscriptResult:
    """Transcribe with local faster-whisper, then free the model from memory."""
    ensure_dirs()
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError("请先安装依赖: pip install -r requirements.txt") from exc

    if on_progress:
        on_progress(f"加载 Whisper ({model_size})…")

    model = WhisperModel(
        model_size,
        device=_pick_device(),
        compute_type="int8",
        download_root=str(MODEL_DIR / "whisper"),
    )

    if on_progress:
        on_progress("正在语音转文字…")

    segments_iter, info = model.transcribe(
        str(audio_path),
        language=language,
        vad_filter=True,
        beam_size=5,
    )

    parts: list[str] = []
    segments: list[dict] = []
    for seg in segments_iter:
        text = seg.text.strip()
        if not text:
            continue
        parts.append(text)
        segments.append(
            {
                "start": round(seg.start, 2),
                "end": round(seg.end, 2),
                "text": text,
            }
        )
        if on_progress and len(segments) % 10 == 0:
            on_progress(f"转录中… 已处理 {len(segments)} 段")

    full_text = "\n".join(parts).strip()

    # Free VRAM/RAM before loading Qwen on 16GB machines.
    del model
    gc.collect()

    if not full_text:
        raise RuntimeError("未检测到有效语音，可能是纯 BGM / 无旁白视频。")

    if on_progress:
        on_progress(f"转录完成，共 {len(segments)} 段")

    return TranscriptResult(
        text=full_text,
        language=getattr(info, "language", language),
        segments=segments,
    )
