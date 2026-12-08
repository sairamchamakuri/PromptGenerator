"""Interactive CLI tool to test and validate the fine-tuned local prompt generator."""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TextIteratorStreamer

from src.common.prompts import build_chat_messages

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_ADAPTER_DIR = PROJECT_ROOT / "models" / "qwen2.5-1.5b-prompt-lora-v4" / "best"


def load_local_model(base_model: str, adapter_dir: Path) -> tuple[Any, Any]:
    """Load 4-bit Qwen2.5-1.5B-Instruct with our fine-tuned LoRA adapter."""
    if not adapter_dir.exists():
        raise FileNotFoundError(f"Adapter directory not found: {adapter_dir}")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map={"": 0},
        dtype=torch.bfloat16,
    )
    model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()
    return model, tokenizer


def stream_generate(
    model: Any,
    tokenizer: Any,
    user_input: str,
    max_new_tokens: int = 360,
    temperature: float = 0.4,
    top_p: float = 0.9,
) -> tuple[str, float]:
    """Stream tokens live to stdout and return full generated text + elapsed seconds."""
    prompt_text = tokenizer.apply_chat_template(
        build_chat_messages(user_input), tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt_text, return_tensors="pt").to("cuda")
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

    gen_kwargs: dict[str, Any] = {
        **inputs,
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0,
        "repetition_penalty": 1.08,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
        "streamer": streamer,
    }
    if temperature > 0:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p

    t0 = time.monotonic()
    thread = threading.Thread(target=model.generate, kwargs=gen_kwargs)
    thread.start()

    chunks: list[str] = []
    for chunk in streamer:
        print(chunk, end="", flush=True)
        chunks.append(chunk)
    thread.join()
    elapsed = time.monotonic() - t0
    print()
    return "".join(chunks).strip(), elapsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate the fine-tuned prompt generator interactively.")
    parser.add_argument("--prompt", type=str, default=None, help="Single minimal input to test and exit.")
    parser.add_argument("--compare-base", action="store_true", help="Also generate with base model (adapter disabled).")
    parser.add_argument("--stats", action="store_true", help="Show generation time and word count after output.")
    parser.add_argument("--temperature", type=float, default=0.4)
    parser.add_argument("--max-new-tokens", type=int, default=360)
    parser.add_argument("--adapter-dir", type=Path, default=DEFAULT_ADAPTER_DIR)
    return parser.parse_args()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    args = parse_args()
    print(f"Loading local fine-tuned model from {args.adapter_dir}...")
    model, tokenizer = load_local_model(DEFAULT_BASE_MODEL, args.adapter_dir)
    vram_mb = torch.cuda.max_memory_allocated() / (1024**2)
    print(f"Model ready! (VRAM: {vram_mb:.0f} MB)\n")

    def run_once(text: str) -> None:
        if args.compare_base:
            print("=== [BASE Qwen2.5-1.5B-Instruct] ===")
            with model.disable_adapter():
                _, base_sec = stream_generate(
                    model, tokenizer, text, args.max_new_tokens, args.temperature
                )
            print(f"({base_sec:.2f}s)\n")

        print("=== [FINE-TUNED Prompt Generator] ===")
        out, ft_sec = stream_generate(
            model, tokenizer, text, args.max_new_tokens, args.temperature
        )
        if args.stats:
            print(f"({ft_sec:.2f}s | {len(out.split())} words)")
        print()

    if args.prompt:
        run_once(args.prompt)
        return 0

    print("Interactive validation mode. Type any brief prompt (or 'exit' to quit).\n")
    while True:
        try:
            user_text = input("Minimal input > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_text:
            continue
        if user_text.lower() in {"exit", "quit", "q"}:
            break
        print()
        run_once(user_text)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
