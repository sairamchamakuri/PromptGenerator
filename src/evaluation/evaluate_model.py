"""Evaluate base vs fine-tuned local model on unseen held-out test inputs and novel queries."""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.common.prompts import build_chat_messages

PROJECT_ROOT = Path(__file__).resolve().parents[2]
HOLDOUT_PATH = PROJECT_ROOT / "data" / "cleaned" / "splits" / "test_holdout.jsonl"
DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_ADAPTER_DIR = PROJECT_ROOT / "models" / "qwen2.5-1.5b-prompt-lora-v4" / "best"
REPORT_PATH = PROJECT_ROOT / "outputs" / "model_evaluation_report.json"

NOVEL_UNSEEN_PROMPTS = [
    "fix slow python script",
    "youtube script hook retention",
    "help me say no to extra work nicely",
    "design dark mode fintech dashboard",
    "write ambient synthwave track",
    "prepare for system design interview",
    "make a sourdough focaccia schedule",
    "audit rag hallucination pipeline",
]


def load_jsonl(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@torch.no_grad()
def compute_holdout_loss(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, str]],
    max_length: int = 400,
) -> dict[str, float]:
    """Compute per-token NLL and perplexity on held-out assistant prompt tokens."""
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    is_peft = isinstance(model, PeftModel)
    base_transformer = model.base_model.model.model if is_peft else model.model
    lm_head = model.base_model.model.lm_head if is_peft else model.lm_head

    for r in rows:
        p_txt = tokenizer.apply_chat_template(
            build_chat_messages(r["user_input"]), tokenize=False, add_generation_prompt=True
        )
        f_txt = tokenizer.apply_chat_template(
            build_chat_messages(r["user_input"], r["professional_prompt"]),
            tokenize=False,
            add_generation_prompt=False,
        )
        p_ids = tokenizer(p_txt, add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(f_txt, add_special_tokens=False, truncation=True, max_length=max_length)[
            "input_ids"
        ]
        eos_id = tokenizer.eos_token_id
        if eos_id is not None and (not f_ids or f_ids[-1] != eos_id) and len(f_ids) < max_length:
            f_ids.append(eos_id)
        prefix_len = min(len(p_ids), len(f_ids))
        labels = [-100] * prefix_len + f_ids[prefix_len:]

        input_ids = torch.tensor([f_ids], dtype=torch.long, device="cuda")
        label_t = torch.tensor([labels], dtype=torch.long, device="cuda")
        out = base_transformer(input_ids=input_ids, use_cache=False)
        shift_h = out.last_hidden_state[:, :-1, :].contiguous().view(-1, out.last_hidden_state.size(-1))
        shift_y = label_t[:, 1:].contiguous().view(-1)
        valid = int((shift_y != -100).sum().item())
        if valid == 0:
            continue
        for i in range(0, shift_h.size(0), 64):
            h_c = shift_h[i : i + 64]
            y_c = shift_y[i : i + 64]
            if (y_c != -100).any():
                logits = lm_head(h_c).float()
                total_nll += float(
                    F.cross_entropy(logits, y_c, ignore_index=-100, reduction="sum").item()
                )
        total_tokens += valid

    avg_loss = total_nll / max(total_tokens, 1)
    return {
        "eval_examples": len(rows),
        "eval_tokens": total_tokens,
        "loss": round(avg_loss, 4),
        "perplexity": round(math.exp(avg_loss), 2),
    }


@torch.no_grad()
def generate_prompt(
    model: Any,
    tokenizer: Any,
    user_input: str,
    max_new_tokens: int = 360,
    temperature: float = 0.4,
    top_p: float = 0.9,
) -> tuple[str, float]:
    """Generate an expanded professional prompt for a minimal user input."""
    model.eval()
    prompt_text = tokenizer.apply_chat_template(
        build_chat_messages(user_input), tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt_text, return_tensors="pt").to("cuda")
    t0 = time.monotonic()
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=temperature > 0,
        temperature=temperature if temperature > 0 else None,
        top_p=top_p if temperature > 0 else None,
        repetition_penalty=1.08,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    elapsed = time.monotonic() - t0
    gen_ids = outputs[0][inputs["input_ids"].shape[1] :]
    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return text, elapsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned local model on unseen test inputs.")
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--adapter-dir", type=Path, default=DEFAULT_ADAPTER_DIR)
    parser.add_argument("--holdout-path", type=Path, default=HOLDOUT_PATH)
    parser.add_argument("--report-path", type=Path, default=REPORT_PATH)
    parser.add_argument("--sample-count", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.adapter_dir.exists():
        raise FileNotFoundError(f"Adapter directory not found: {args.adapter_dir}")

    holdout_rows = load_jsonl(args.holdout_path)
    rng = random.Random(args.seed)
    sampled_holdout = rng.sample(holdout_rows, min(args.sample_count, len(holdout_rows)))

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading base model {args.base_model} for baseline evaluation...")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        device_map={"": 0},
        dtype=torch.bfloat16,
    )
    base_metrics = compute_holdout_loss(base_model, tokenizer, holdout_rows)
    print("Base model holdout metrics:", json.dumps(base_metrics))

    print(f"Loading fine-tuned LoRA adapter from {args.adapter_dir}...")
    ft_model = PeftModel.from_pretrained(base_model, str(args.adapter_dir))
    torch.cuda.reset_peak_memory_stats()
    ft_metrics = compute_holdout_loss(ft_model, tokenizer, holdout_rows)
    print("Fine-tuned model holdout metrics:", json.dumps(ft_metrics))

    holdout_generations: list[dict[str, Any]] = []
    latencies: list[float] = []
    word_counts: list[int] = []

    print(f"\nGenerating on {len(sampled_holdout)} unseen holdout examples...")
    for row in sampled_holdout:
        gen_text, sec = generate_prompt(ft_model, tokenizer, row["user_input"])
        latencies.append(sec)
        word_counts.append(len(gen_text.split()))
        holdout_generations.append(
            {
                "user_input": row["user_input"],
                "reference_prompt": row["professional_prompt"],
                "generated_prompt": gen_text,
                "latency_sec": round(sec, 2),
                "word_count": len(gen_text.split()),
            }
        )

    novel_generations: list[dict[str, Any]] = []
    print(f"Generating on {len(NOVEL_UNSEEN_PROMPTS)} fresh real-world inputs...")
    for ui in NOVEL_UNSEEN_PROMPTS:
        gen_text, sec = generate_prompt(ft_model, tokenizer, ui)
        latencies.append(sec)
        word_counts.append(len(gen_text.split()))
        novel_generations.append(
            {
                "user_input": ui,
                "generated_prompt": gen_text,
                "latency_sec": round(sec, 2),
                "word_count": len(gen_text.split()),
            }
        )

    peak_infer_vram_mb = torch.cuda.max_memory_allocated() / (1024**2)

    report = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "base_model": args.base_model,
        "adapter_dir": str(args.adapter_dir),
        "holdout_metrics": {
            "base": base_metrics,
            "fine_tuned": ft_metrics,
        },
        "inference_stats": {
            "median_latency_sec": round(statistics.median(latencies), 2),
            "median_generated_words": statistics.median(word_counts),
            "min_generated_words": min(word_counts),
            "max_generated_words": max(word_counts),
            "peak_inference_vram_mb": round(peak_infer_vram_mb, 1),
        },
        "holdout_samples": holdout_generations,
        "novel_samples": novel_generations,
    }
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    with args.report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n=== Inference Stats ===")
    print(json.dumps(report["inference_stats"], indent=2))
    print("\n=== Novel Unseen Samples ===")
    for item in novel_generations:
        print(f"\nINPUT: {item['user_input']} ({item['latency_sec']}s, {item['word_count']} words)")
        print(item["generated_prompt"])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
