from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

from .config import DEFAULT_QWEN_MODEL, MODEL_DIR, ensure_dirs

ProgressCallback = Callable[[str], None]

_SYSTEM_PROMPT = (
    "你是一名擅长中文短视频/长视频内容整理的助手。"
    "请基于语音转录文本做忠实汇总，不要编造转录中没有的信息。"
)

_USER_TEMPLATE = """请根据下面的视频语音转录，输出结构化中文汇总。

要求：
1. 一句话总结（不超过50字）
2. 核心要点（3-8条）
3. 详细摘要（200-400字，视内容长短调整）
4. 如信息不足，明确说明不确定之处

转录文本：
---
{transcript}
---
"""


@dataclass
class Summarizer:
    model_id: str = DEFAULT_QWEN_MODEL
    _tokenizer: object | None = None
    _model: object | None = None
    _device: str | None = None

    def _resolve_device(self) -> str:
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def load(self, on_progress: ProgressCallback | None = None) -> None:
        if self._model is not None:
            return

        ensure_dirs()
        try:
            from modelscope import snapshot_download
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("请先安装依赖: pip install -r requirements.txt") from exc

        model_path = Path(self.model_id).expanduser()
        if model_path.exists():
            local_dir = str(model_path)
            if on_progress:
                on_progress(f"使用本地模型: {local_dir}")
        else:
            if on_progress:
                on_progress(f"从 ModelScope 准备模型: {self.model_id}")
            local_dir = snapshot_download(
                self.model_id,
                cache_dir=str(MODEL_DIR / "modelscope"),
            )

        device = self._resolve_device()
        dtype = torch.float16 if device == "mps" else torch.float32

        if on_progress:
            on_progress(f"加载 Qwen 到 {device} ({dtype})…")

        tokenizer = AutoTokenizer.from_pretrained(local_dir, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            local_dir,
            torch_dtype=dtype,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        )
        model.to(device)
        model.eval()

        self._tokenizer = tokenizer
        self._model = model
        self._device = device

        if on_progress:
            on_progress("Qwen 已就绪")

    def unload(self) -> None:
        self._model = None
        self._tokenizer = None
        self._device = None
        gc.collect()
        if torch.backends.mps.is_available():
            try:
                torch.mps.empty_cache()
            except Exception:
                pass

    def summarize(
        self,
        transcript: str,
        *,
        max_new_tokens: int = 768,
        on_progress: ProgressCallback | None = None,
    ) -> str:
        self.load(on_progress=on_progress)
        assert self._model is not None and self._tokenizer is not None
        assert self._device is not None

        # Keep a safety margin for 3B + 16GB; truncate overly long transcripts.
        max_chars = 12000
        text = transcript.strip()
        if len(text) > max_chars:
            text = text[:max_chars] + "\n…(后续内容已截断)"

        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": _USER_TEMPLATE.format(transcript=text)},
        ]
        prompt = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self._tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(self._device) for k, v in inputs.items()}

        if on_progress:
            on_progress("正在生成汇总…")

        pad_token_id = self._tokenizer.pad_token_id or self._tokenizer.eos_token_id
        with torch.inference_mode():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_token_id,
            )

        generated = output_ids[0, inputs["input_ids"].shape[-1] :]
        summary = self._tokenizer.decode(generated, skip_special_tokens=True).strip()
        if on_progress:
            on_progress("汇总完成")
        return summary


def summarize_transcript(
    transcript: str,
    *,
    model_id: str = DEFAULT_QWEN_MODEL,
    unload_after: bool = True,
    on_progress: ProgressCallback | None = None,
) -> str:
    summarizer = Summarizer(model_id=model_id)
    try:
        return summarizer.summarize(transcript, on_progress=on_progress)
    finally:
        if unload_after:
            summarizer.unload()
