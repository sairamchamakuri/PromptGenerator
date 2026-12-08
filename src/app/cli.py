"""Command-line interface for the local fine-tuned Professional Prompt Generator."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.app.engine import DEFAULT_ADAPTER_DIR, DEFAULT_BASE_MODEL, PromptGeneratorEngine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the local prompt generator in CLI mode.")
    parser.add_argument("prompt", nargs="?", default=None, help="Optional single brief user input.")
    parser.add_argument("--precision", type=str, default="auto", choices=["auto", "fp16", "4bit"])
    parser.add_argument("--temperature", type=float, default=0.4)
    parser.add_argument("--max-new-tokens", type=int, default=340)
    parser.add_argument("--adapter-dir", type=Path, default=DEFAULT_ADAPTER_DIR)
    return parser.parse_args()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    args = parse_args()
    engine = PromptGeneratorEngine(
        base_model=DEFAULT_BASE_MODEL,
        adapter_dir=args.adapter_dir,
        precision=args.precision,
    )
    status = engine.get_status()
    print(
        f"Loaded local model ({status['precision']} on {status['device']}, "
        f"{status['vram_mb']} MB VRAM)\n"
    )

    if args.prompt:
        for chunk in engine.stream_prompt(
            args.prompt,
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
        ):
            print(chunk, end="", flush=True)
        print()
        return 0

    print("Interactive mode ready. Type a brief request (or 'exit' to quit).\n")
    while True:
        try:
            text = input("Input > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text.lower() in {"exit", "quit", "q"}:
            break
        print()
        for chunk in engine.stream_prompt(
            text,
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
        ):
            print(chunk, end="", flush=True)
        print("\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
