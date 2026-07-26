from __future__ import annotations

import click


@click.group()
def app() -> None:
    """Video Summarizer — 本地 Whisper 转录 + ModelScope Qwen 汇总。

    示例:
      python -m video_summarizer summarize "https://..."
      python -m video_summarizer web
    """


@app.command("summarize")
@click.argument("url")
@click.option("--whisper-model", default="small", show_default=True)
@click.option("--qwen-model", default="Qwen/Qwen2.5-3B-Instruct", show_default=True)
@click.option("--language", default="zh", show_default=True)
@click.option("--cookies-from-browser", default=None)
@click.option("--cookiefile", type=click.Path(exists=True, dir_okay=False), default=None)
@click.option("--keep-audio", is_flag=True)
@click.pass_context
def summarize_cmd(ctx: click.Context, **kwargs) -> None:
    """命令行处理一条视频链接。"""
    from . import cli as cli_mod

    # Forward to the dedicated CLI command.
    ctx.forward(cli_mod.main)


@app.command("web")
def web_cmd() -> None:
    """启动本地 Gradio 网页。"""
    from .web import main as web_main

    web_main()


if __name__ == "__main__":
    app(prog_name="video-summarizer")
