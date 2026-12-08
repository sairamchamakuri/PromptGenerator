"""Local inference engine for the fine-tuned Qwen2.5-1.5B prompt generator (zero external APIs)."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    StoppingCriteria,
    StoppingCriteriaList,
    TextIteratorStreamer,
)

from src.common.prompts import build_chat_messages

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_ADAPTER_DIR = PROJECT_ROOT / "models" / "qwen2.5-1.5b-prompt-lora-v4" / "best"


class _EventStoppingCriteria(StoppingCriteria):
    """Stop HuggingFace generation immediately when an external threading.Event is set."""

    def __init__(self, stop_event: threading.Event) -> None:
        self.stop_event = stop_event

    def __call__(self, input_ids: torch.LongTensor, scores: Any, **kwargs: Any) -> bool:
        return self.stop_event.is_set()


class PromptGeneratorEngine:
    """Thread-safe local inference engine supporting merged FP16 or 4-bit NF4 execution."""

    def __init__(
        self,
        base_model: str = DEFAULT_BASE_MODEL,
        adapter_dir: Path = DEFAULT_ADAPTER_DIR,
        precision: str = "auto",
    ) -> None:
        self.base_model = base_model
        self.adapter_dir = Path(adapter_dir)
        if not self.adapter_dir.exists():
            raise FileNotFoundError(
                f"Trained LoRA adapter not found at {self.adapter_dir}. "
                "Train the model first or pass --adapter-dir."
            )

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.precision = self._resolve_precision(precision)
        self._lock = threading.Lock()
        self.tokenizer, self.model = self._load_model()
        self.load_vram_mb = (
            round(torch.cuda.max_memory_allocated() / (1024**2), 1)
            if self.device == "cuda"
            else 0.0
        )

    def _resolve_precision(self, requested: str) -> str:
        req = requested.lower().strip()
        if self.device != "cuda":
            return "cpu_fp32"
        if req in {"fp16", "4bit"}:
            return req
        free_bytes, _ = torch.cuda.mem_get_info(0)
        free_mb = free_bytes / (1024**2)
        # Merged FP16 uses ~3.13 GB VRAM and runs ~5x faster than 4-bit dequantization.
        return "fp16" if free_mb >= 3400 else "4bit"

    def _load_model(self) -> tuple[Any, Any]:
        tokenizer = AutoTokenizer.from_pretrained(self.base_model)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()

        if self.precision == "fp16":
            base = AutoModelForCausalLM.from_pretrained(
                self.base_model,
                dtype=torch.float16,
                device_map={"": 0},
            )
            model = PeftModel.from_pretrained(base, str(self.adapter_dir))
            model = model.merge_and_unload()
        elif self.precision == "4bit":
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            base = AutoModelForCausalLM.from_pretrained(
                self.base_model,
                quantization_config=bnb_config,
                device_map={"": 0},
                dtype=torch.bfloat16,
            )
            model = PeftModel.from_pretrained(base, str(self.adapter_dir))
        else:
            base = AutoModelForCausalLM.from_pretrained(self.base_model, dtype=torch.float32)
            model = PeftModel.from_pretrained(base, str(self.adapter_dir))
            model = model.merge_and_unload()

        model.eval()
        return tokenizer, model

    def get_status(self) -> dict[str, Any]:
        """Return runtime status metadata for health checks and UI display."""
        gpu_name = torch.cuda.get_device_name(0) if self.device == "cuda" else "CPU"
        return {
            "offline_local": True,
            "base_model": self.base_model,
            "adapter_dir": str(self.adapter_dir),
            "precision": self.precision,
            "device": gpu_name,
            "vram_mb": self.load_vram_mb,
        }

    def stream_prompt(
        self,
        user_input: str,
        temperature: float = 0.4,
        max_new_tokens: int = 340,
        top_p: float = 0.9,
        stop_event: threading.Event | None = None,
    ) -> Iterator[str]:
        """Stream generated prompt tokens sequentially under an exclusive inference lock."""
        cleaned = user_input.strip()
        if not cleaned:
            raise ValueError("Input cannot be empty.")

        prompt_text = self.tokenizer.apply_chat_template(
            build_chat_messages(cleaned), tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.device)
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)

        gen_kwargs: dict[str, Any] = {
            **inputs,
            "max_new_tokens": int(max_new_tokens),
            "do_sample": temperature > 0.0,
            "repetition_penalty": 1.08,
            "eos_token_id": self.tokenizer.eos_token_id,
            "pad_token_id": self.tokenizer.pad_token_id,
            "streamer": streamer,
        }
        if stop_event is not None:
            gen_kwargs["stopping_criteria"] = StoppingCriteriaList([_EventStoppingCriteria(stop_event)])
        if temperature > 0.0:
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_p"] = float(top_p)

        with self._lock:
            thread = threading.Thread(target=self.model.generate, kwargs=gen_kwargs, daemon=True)
            thread.start()
            try:
                for chunk in streamer:
                    if stop_event is not None and stop_event.is_set():
                        break
                    if chunk:
                        yield chunk
            finally:
                if stop_event is not None:
                    stop_event.set()
                thread.join()

    def generate_prompt(
        self,
        user_input: str,
        temperature: float = 0.4,
        max_new_tokens: int = 340,
        top_p: float = 0.9,
    ) -> dict[str, Any]:
        """Generate a complete prompt synchronously and return text plus latency metadata."""
        t0 = time.monotonic()
        chunks = list(
            self.stream_prompt(
                user_input=user_input,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                top_p=top_p,
            )
        )
        elapsed = round(time.monotonic() - t0, 2)
        text = "".join(chunks).strip()
        return {
            "prompt": text,
            "latency_sec": elapsed,
            "word_count": len(text.split()),
        }
