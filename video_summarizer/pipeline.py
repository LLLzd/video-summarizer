from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Callable

from .config import (
    DEFAULT_QWEN_MODEL,
    DEFAULT_WHISPER_MODEL,
    OUTPUT_DIR,
    ensure_dirs,
)
from .download import download_audio
from .summarize import summarize_transcript
from .transcribe import TranscriptResult, transcribe_audio

ProgressCallback = Callable[[str], None]


@dataclass
class PipelineResult:
    url: str
    audio_path: str
    transcript: str
    summary: str
    language: str | None
    segments: list[dict]
    output_dir: str


def run_pipeline(
    url: str,
    *,
    whisper_model: str = DEFAULT_WHISPER_MODEL,
    qwen_model: str = DEFAULT_QWEN_MODEL,
    language: str | None = "zh",
    cookies_from_browser: str | None = None,
    cookiefile: str | None = None,
    keep_audio: bool = False,
    on_progress: ProgressCallback | None = None,
) -> PipelineResult:
    ensure_dirs()

    audio_path = download_audio(
        url,
        cookies_from_browser=cookies_from_browser,
        cookiefile=cookiefile,
        on_progress=on_progress,
    )

    transcript: TranscriptResult = transcribe_audio(
        audio_path,
        model_size=whisper_model,
        language=language,
        on_progress=on_progress,
    )

    summary = summarize_transcript(
        transcript.text,
        model_id=qwen_model,
        on_progress=on_progress,
    )

    # Create output dir only after a successful run, to avoid empty leftover folders.
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = OUTPUT_DIR / stamp
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "transcript.txt").write_text(transcript.text + "\n", encoding="utf-8")
    (out_dir / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    (out_dir / "segments.json").write_text(
        json.dumps(transcript.segments, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    meta = {
        "url": url,
        "audio_path": str(audio_path),
        "whisper_model": whisper_model,
        "qwen_model": qwen_model,
        "language": transcript.language,
        "created_at": stamp,
    }
    (out_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if not keep_audio and audio_path.exists():
        try:
            audio_path.unlink()
        except OSError:
            pass

    if on_progress:
        on_progress(f"结果已保存到 {out_dir}")

    return PipelineResult(
        url=url,
        audio_path=str(audio_path),
        transcript=transcript.text,
        summary=summary,
        language=transcript.language,
        segments=transcript.segments,
        output_dir=str(out_dir),
    )


def result_to_dict(result: PipelineResult) -> dict:
    return asdict(result)
