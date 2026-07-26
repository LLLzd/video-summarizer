# Video Summarizer

输入抖音 / B 站等视频链接 → 本地 **faster-whisper** 转录 → **ModelScope Qwen2.5-3B-Instruct** 汇总。

面向 Mac M1（16GB）优化：先转录并释放 Whisper，再加载 Qwen；推理优先走 Apple **MPS**。

## 依赖

系统工具：

```bash
brew install ffmpeg
```

Python 环境（建议 3.10+）：

```bash
cd video-summarizer
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

首次运行会从 ModelScope 下载 Qwen（约数 GB），并下载 Whisper 权重到 `data/models/`。

## 使用

### CLI

```bash
python -m video_summarizer summarize "https://www.bilibili.com/video/BVxxxx"

# 抖音若失败，可尝试读取浏览器 Cookie
python -m video_summarizer summarize "https://www.douyin.com/video/xxxx" \
  --cookies-from-browser chrome
```

也可用：

```bash
python -m video_summarizer.cli "https://..."
```

### 本地网页（Gradio）

```bash
python -m video_summarizer web
# 浏览器打开 http://127.0.0.1:7860
```

## 输出

每次运行会在 `data/outputs/<时间戳>/` 写入：

- `summary.txt` — 结构化汇总
- `transcript.txt` — 完整转录
- `segments.json` — 带时间戳分段
- `meta.json` — 元信息

## 常用参数

| 参数 | 默认 | 说明 |
|------|------|------|
| `--whisper-model` | `small` | `tiny/base/small/medium`，越大越准、越慢 |
| `--qwen-model` | `Qwen/Qwen2.5-3B-Instruct` | ModelScope 模型 ID |
| `--language` | `zh` | 传 `none` 可自动检测 |
| `--cookies-from-browser` | 无 | `chrome` / `safari` / `edge` / `firefox` |

## 内存说明（M1 16GB）

- Whisper `small` + Qwen `3B` float16 可共存于峰值附近，但流水线会**串行释放** Whisper 再加载 Qwen，更稳妥。
- 若仍吃紧：把 Whisper 改为 `base`，并关掉其它占内存应用。
- 需要系统已装 `ffmpeg`，否则音频提取会失败。

## 项目结构

```text
video_summarizer/
  download.py     # yt-dlp 下载音频
  transcribe.py   # faster-whisper
  summarize.py    # ModelScope + transformers Qwen
  pipeline.py     # 串联流程
  cli.py / web.py # 入口
```
