from __future__ import annotations

import sys

import click
from rich.console import Console
from rich.panel import Panel

from .config import DEFAULT_QWEN_MODEL, DEFAULT_WHISPER_MODEL, WHISPER_CHOICES
from .pipeline import run_pipeline

console = Console()


@click.command()
@click.argument("url")
@click.option(
    "--whisper-model",
    type=click.Choice(WHISPER_CHOICES, case_sensitive=False),
    default=DEFAULT_WHISPER_MODEL,
    show_default=True,
    help="faster-whisper 模型大小",
)
@click.option(
    "--qwen-model",
    default=DEFAULT_QWEN_MODEL,
    show_default=True,
    help="ModelScope 上的 Qwen 模型 ID",
)
@click.option(
    "--language",
    default="zh",
    show_default=True,
    help="语音语言代码；自动检测可传 none",
)
@click.option(
    "--cookies-from-browser",
    default=None,
    help="从浏览器读取 cookie，如 chrome / safari / edge（抖音常需要）",
)
@click.option(
    "--cookiefile",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="Netscape 格式 cookie 文件路径",
)
@click.option("--keep-audio", is_flag=True, help="保留下载的音频缓存")
def main(
    url: str,
    whisper_model: str,
    qwen_model: str,
    language: str,
    cookies_from_browser: str | None,
    cookiefile: str | None,
    keep_audio: bool,
) -> None:
    """输入视频链接，本地转录并用 Qwen 生成文字汇总。"""
    lang = None if language.lower() in {"none", "auto", ""} else language

    def on_progress(msg: str) -> None:
        console.print(f"[cyan]•[/cyan] {msg}")

    console.print(Panel.fit("Video Summarizer — 本地 Whisper + Qwen", style="bold"))
    try:
        result = run_pipeline(
            url,
            whisper_model=whisper_model,
            qwen_model=qwen_model,
            language=lang,
            cookies_from_browser=cookies_from_browser,
            cookiefile=cookiefile,
            keep_audio=keep_audio,
            on_progress=on_progress,
        )
    except Exception as exc:
        console.print(f"[red]失败:[/red] {exc}")
        sys.exit(1)

    console.print()
    console.print(Panel(result.summary, title="汇总", border_style="green"))
    console.print(Panel(result.transcript, title="转录全文", border_style="blue"))
    console.print(f"[dim]已保存: {result.output_dir}[/dim]")


if __name__ == "__main__":
    main()
