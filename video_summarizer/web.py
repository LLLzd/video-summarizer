from __future__ import annotations

import gradio as gr

from .config import DEFAULT_QWEN_MODEL, DEFAULT_WHISPER_MODEL, WHISPER_CHOICES
from .pipeline import run_pipeline


def _run(
    url: str,
    whisper_model: str,
    qwen_model: str,
    language: str,
    cookies_from_browser: str,
    cookiefile: str | None,
    keep_audio: bool,
    progress: gr.Progress = gr.Progress(),
) -> tuple[str, str, str]:
    if not url or not url.strip():
        raise gr.Error("请输入视频链接")

    logs: list[str] = []

    def on_progress(msg: str) -> None:
        logs.append(msg)
        # Rough stage mapping for Gradio progress bar.
        stage = min(0.95, 0.1 + 0.1 * len(logs))
        progress(stage, desc=msg)

    lang = None if language in {"自动检测", "none", "auto", ""} else language
    browser = cookies_from_browser if cookies_from_browser != "不使用" else None
    cookie_path = (cookiefile or "").strip() or None

    try:
        result = run_pipeline(
            url.strip(),
            whisper_model=whisper_model,
            qwen_model=(qwen_model or "").strip() or DEFAULT_QWEN_MODEL,
            language=lang,
            cookies_from_browser=browser,
            cookiefile=cookie_path,
            keep_audio=keep_audio,
            on_progress=on_progress,
        )
    except Exception as exc:
        raise gr.Error(str(exc)) from exc

    progress(1.0, desc="完成")
    status = "\n".join(logs + [f"结果目录: {result.output_dir}"])
    return result.summary, result.transcript, status


def build_app() -> gr.Blocks:
    with gr.Blocks(title="Video Summarizer") as demo:
        gr.Markdown(
            "## Video Summarizer\n"
            "粘贴抖音 / B 站等视频链接 → 本地 faster-whisper 转录 → ModelScope Qwen 汇总"
        )
        with gr.Row():
            url = gr.Textbox(
                label="视频链接",
                placeholder="https://www.bilibili.com/video/...",
                lines=1,
                scale=4,
            )
            run_btn = gr.Button("开始处理", variant="primary", scale=1)

        with gr.Accordion("高级选项", open=False):
            whisper_model = gr.Dropdown(
                choices=list(WHISPER_CHOICES),
                value=DEFAULT_WHISPER_MODEL,
                label="Whisper 模型",
            )
            qwen_model = gr.Textbox(
                value=DEFAULT_QWEN_MODEL,
                label="Qwen ModelScope ID",
            )
            language = gr.Dropdown(
                choices=["zh", "en", "自动检测"],
                value="zh",
                label="语音语言",
            )
            cookies_from_browser = gr.Dropdown(
                choices=["不使用", "chrome", "safari", "edge", "firefox"],
                value="不使用",
                label="从浏览器读取 Cookie（抖音建议）",
            )
            cookiefile = gr.Textbox(
                label="Cookie 文件路径（可选）",
                placeholder="/path/to/cookies.txt",
            )
            keep_audio = gr.Checkbox(label="保留音频缓存", value=False)

        summary = gr.Textbox(label="汇总", lines=14)
        transcript = gr.Textbox(label="转录全文", lines=18)
        status = gr.Textbox(label="进度日志", lines=8)

        run_btn.click(
            fn=_run,
            inputs=[
                url,
                whisper_model,
                qwen_model,
                language,
                cookies_from_browser,
                cookiefile,
                keep_audio,
            ],
            outputs=[summary, transcript, status],
        )
    return demo


def main() -> None:
    demo = build_app()
    demo.queue().launch(server_name="127.0.0.1", server_port=7860)


if __name__ == "__main__":
    main()
