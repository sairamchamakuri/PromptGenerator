"""Local inference engine for the fine-tuned Qwen2.5-1.5B prompt generator (zero external APIs)."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.common.prompts import build_chat_messages

if TYPE_CHECKING:
    import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_ADAPTER_DIR = PROJECT_ROOT / "models" / "qwen2.5-1.5b-prompt-lora-v4" / "best"


def _load_local_first(loader_fn: Callable[..., Any], pretrained_id: str, **kwargs: Any) -> Any:
    """Load cached Hugging Face artifacts locally first, falling back to network download."""
    try:
        return loader_fn(pretrained_id, **kwargs, local_files_only=True)
    except (OSError, ValueError):
        return loader_fn(pretrained_id, **kwargs, local_files_only=False)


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

        import torch

        self._torch = torch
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
        free_bytes, _ = self._torch.cuda.mem_get_info(0)
        free_mb = free_bytes / (1024**2)
        # Merged FP16 uses ~3.13 GB VRAM and runs ~5x faster than 4-bit dequantization.
        return "fp16" if free_mb >= 3400 else "4bit"

    def _load_model(self) -> tuple[Any, Any]:
        torch = self._torch
        from peft import PeftModel
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            StoppingCriteria,
            StoppingCriteriaList,
            TextIteratorStreamer,
        )

        self._StoppingCriteria = StoppingCriteria
        self._StoppingCriteriaList = StoppingCriteriaList
        self._TextIteratorStreamer = TextIteratorStreamer

        tokenizer = _load_local_first(AutoTokenizer.from_pretrained, self.base_model)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()

        if self.precision == "fp16":
            base = _load_local_first(
                AutoModelForCausalLM.from_pretrained,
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
            base = _load_local_first(
                AutoModelForCausalLM.from_pretrained,
                self.base_model,
                quantization_config=bnb_config,
                device_map={"": 0},
                dtype=torch.bfloat16,
            )
            model = PeftModel.from_pretrained(base, str(self.adapter_dir))
        else:
            base = _load_local_first(
                AutoModelForCausalLM.from_pretrained,
                self.base_model,
                dtype=torch.float32,
            )
            model = PeftModel.from_pretrained(base, str(self.adapter_dir))
            model = model.merge_and_unload()

        model.eval()
        return tokenizer, model

    def get_status(self) -> dict[str, Any]:
        """Return runtime status metadata for health checks and UI display."""
        gpu_name = self._torch.cuda.get_device_name(0) if self.device == "cuda" else "CPU"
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
        streamer = self._TextIteratorStreamer(
            self.tokenizer, skip_prompt=True, skip_special_tokens=True
        )
        internal_abort = threading.Event()
        watch_events = [ev for ev in (stop_event, internal_abort) if ev is not None]

        class _MultiEventStoppingCriteria(self._StoppingCriteria):
            def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
                return any(ev.is_set() for ev in watch_events)

        gen_kwargs: dict[str, Any] = {
            **inputs,
            "max_new_tokens": int(max_new_tokens),
            "do_sample": temperature > 0.0,
            "repetition_penalty": 1.08,
            "eos_token_id": self.tokenizer.eos_token_id,
            "pad_token_id": self.tokenizer.pad_token_id,
            "streamer": streamer,
            "stopping_criteria": self._StoppingCriteriaList([_MultiEventStoppingCriteria()]),
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_p"] = float(top_p)

        gen_error: list[BaseException] = []

        def _run_generate() -> None:
            try:
                self.model.generate(**gen_kwargs)
            except BaseException as exc:  # noqa: BLE001
                gen_error.append(exc)
                streamer.end()

        with self._lock:
            thread = threading.Thread(target=_run_generate, daemon=True)
            thread.start()
            try:
                for chunk in streamer:
                    if stop_event is not None and stop_event.is_set():
                        break
                    if chunk:
                        yield chunk
            except BaseException:
                # Signal internal abort on consumer drop/exception without mutating caller stop_event.
                internal_abort.set()
                raise
            finally:
                # Only stop worker if consumer stopped reading early; never set caller's stop_event.
                if thread.is_alive() and (stop_event is None or not stop_event.is_set()):
                    internal_abort.set()
                thread.join()

        if gen_error:
            raise gen_error[0]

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
