from __future__ import annotations

import re
from pathlib import Path
from typing import Callable

from .config import CACHE_DIR, ensure_dirs

ProgressCallback = Callable[[str], None]


def _slug(url: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", url.strip())[:80].strip("_")
    return cleaned or "video"


def download_audio(
    url: str,
    *,
    cookies_from_browser: str | None = None,
    cookiefile: str | None = None,
    on_progress: ProgressCallback | None = None,
) -> Path:
    """Download best audio track with yt-dlp and return local path."""
    ensure_dirs()
    try:
        from yt_dlp import YoutubeDL
    except ImportError as exc:
        raise RuntimeError("请先安装依赖: pip install -r requirements.txt") from exc

    outtmpl = str(CACHE_DIR / f"{_slug(url)}.%(ext)s")
    opts: dict = {
        "format": "bestaudio/best",
        "outtmpl": outtmpl,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "192",
            }
        ],
        "postprocessor_args": ["-ar", "16000", "-ac", "1"],
    }
    if cookies_from_browser:
        opts["cookiesfrombrowser"] = (cookies_from_browser,)
    if cookiefile:
        opts["cookiefile"] = cookiefile

    def hook(status: dict) -> None:
        if not on_progress:
            return
        if status.get("status") == "downloading":
            percent = status.get("_percent_str") or ""
            on_progress(f"下载中 {percent}".strip())
        elif status.get("status") == "finished":
            on_progress("下载完成，正在提取音频…")

    opts["progress_hooks"] = [hook]
    if on_progress:
        on_progress("开始下载音视频…")

    with YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        if info is None:
            raise RuntimeError("无法解析该链接，请检查 URL 或平台限制。")
        requested = Path(ydl.prepare_filename(info)).with_suffix(".wav")

    if not requested.exists():
        # Fallback: find newest wav in cache matching slug prefix.
        candidates = sorted(
            CACHE_DIR.glob(f"{_slug(url)}*.wav"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not candidates:
            raise RuntimeError(
                "音频提取失败。请确认已安装 ffmpeg：brew install ffmpeg"
            )
        requested = candidates[0]

    if on_progress:
        on_progress(f"音频已就绪: {requested.name}")
    return requested
