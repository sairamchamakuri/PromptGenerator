"""Memory-optimized 4-bit QLoRA fine-tuning script for NVIDIA RTX 2050 (4 GB VRAM)."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import bitsandbytes as bnb
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup

from src.common.prompts import build_chat_messages

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLITS_DIR = PROJECT_ROOT / "data" / "cleaned" / "splits"
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "models" / "qwen2.5-1.5b-prompt-lora"
METRICS_PATH = PROJECT_ROOT / "outputs" / "training_metrics.json"


def load_jsonl(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def tokenize_example(
    tokenizer: Any,
    user_input: str,
    professional_prompt: str,
    max_length: int,
) -> dict[str, torch.Tensor]:
    """Tokenize a single example with loss masked (-100) on system/user prompt tokens."""
    prompt_msgs = build_chat_messages(user_input)
    full_msgs = build_chat_messages(user_input, professional_prompt)

    prompt_text = tokenizer.apply_chat_template(
        prompt_msgs, tokenize=False, add_generation_prompt=True
    )
    full_text = tokenizer.apply_chat_template(
        full_msgs, tokenize=False, add_generation_prompt=False
    )

    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_text, add_special_tokens=False, truncation=True, max_length=max_length)[
        "input_ids"
    ]

    eos_id = tokenizer.eos_token_id
    if eos_id is not None and (not full_ids or full_ids[-1] != eos_id) and len(full_ids) < max_length:
        full_ids.append(eos_id)

    prefix_len = min(len(prompt_ids), len(full_ids))
    labels = [-100] * prefix_len + full_ids[prefix_len:]

    return {
        "input_ids": torch.tensor(full_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def chunked_causal_lm_loss(
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
    lm_head: torch.nn.Module,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Compute cross-entropy in token chunks so 151k-vocab logits never spike 4 GB VRAM."""
    shift_h = hidden_states[:, :-1, :].contiguous().view(-1, hidden_states.size(-1))
    shift_y = labels[:, 1:].contiguous().view(-1)
    valid_tokens = (shift_y != -100).sum()
    if valid_tokens.item() == 0:
        return shift_h.sum() * 0.0

    losses = []
    for i in range(0, shift_h.size(0), chunk_size):
        h_chunk = shift_h[i : i + chunk_size]
        y_chunk = shift_y[i : i + chunk_size]
        if not (y_chunk != -100).any():
            continue

        def _chunk_loss(hc: torch.Tensor, yc: torch.Tensor = y_chunk) -> torch.Tensor:
            logits = lm_head(hc).float()
            return F.cross_entropy(logits, yc, ignore_index=-100, reduction="sum")

        losses.append(torch.utils.checkpoint.checkpoint(_chunk_loss, h_chunk, use_reentrant=False))

    return torch.stack(losses).sum() / valid_tokens


@torch.no_grad()
def evaluate_validation(
    model: Any,
    val_examples: list[dict[str, torch.Tensor]],
    chunk_size: int = 64,
) -> float:
    """Compute average per-token validation loss across val_examples."""
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    base_transformer = model.base_model.model.model
    lm_head = model.base_model.model.lm_head

    for ex in val_examples:
        input_ids = ex["input_ids"].unsqueeze(0).to("cuda")
        labels = ex["labels"].unsqueeze(0).to("cuda")
        out = base_transformer(input_ids=input_ids, use_cache=False)
        shift_h = out.last_hidden_state[:, :-1, :].contiguous().view(-1, out.last_hidden_state.size(-1))
        shift_y = labels[:, 1:].contiguous().view(-1)
        valid = int((shift_y != -100).sum().item())
        if valid == 0:
            continue
        for i in range(0, shift_h.size(0), chunk_size):
            h_c = shift_h[i : i + chunk_size]
            y_c = shift_y[i : i + chunk_size]
            if (y_c != -100).any():
                logits = lm_head(h_c).float()
                total_nll += float(
                    F.cross_entropy(logits, y_c, ignore_index=-100, reduction="sum").item()
                )
        total_tokens += valid

    model.train()
    return total_nll / max(total_tokens, 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune Qwen2.5-1.5B-Instruct with 4-bit QLoRA.")
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--splits-dir", type=Path, default=SPLITS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=400)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--eval-every-steps", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=0, help="If >0, stop after N optimizer steps.")
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint & resume_meta.json.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def save_resume_meta(
    path: Path,
    completed_opt_step: int,
    total_opt_steps: int,
    best_val_loss: float,
    args: argparse.Namespace,
    latest_dir: Path,
) -> None:
    payload = {
        "completed_opt_step": completed_opt_step,
        "total_opt_steps": total_opt_steps,
        "best_val_loss": round(best_val_loss, 4),
        "epochs": args.epochs,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "seed": args.seed,
        "adapter_dir": str(latest_dir),
    }
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for QLoRA fine-tuning.")

    train_raw = load_jsonl(args.splits_dir / "train.jsonl")
    val_raw = load_jsonl(args.splits_dir / "val.jsonl")

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Tokenizing train ({len(train_raw)}) and val ({len(val_raw)}) splits...")
    train_data = [
        tokenize_example(tokenizer, r["user_input"], r["professional_prompt"], args.max_length)
        for r in train_raw
    ]
    val_data = [
        tokenize_example(tokenizer, r["user_input"], r["professional_prompt"], args.max_length)
        for r in val_raw
    ]

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    print(f"Loading base model {args.model_id} in 4-bit NF4 (compute=bfloat16)...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        quantization_config=bnb_config,
        device_map={"": 0},
        dtype=torch.bfloat16,
    )
    model.config.use_cache = False
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_dir = args.output_dir / "best"
    latest_dir = args.output_dir / "latest"
    resume_meta_path = args.output_dir / "resume_meta.json"
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)

    start_opt_step = 0
    best_val_loss = float("inf")

    if args.resume and resume_meta_path.exists() and latest_dir.exists():
        with resume_meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        start_opt_step = int(meta["completed_opt_step"])
        best_val_loss = float(meta["best_val_loss"])
        print(f"Resuming LoRA weights from {latest_dir} at step {start_opt_step} (best_val={best_val_loss:.4f})...")
        model = PeftModel.from_pretrained(model, str(latest_dir), is_trainable=True)
    else:
        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lora_config)

    trainable_params, total_params = model.get_nb_trainable_parameters()
    print(
        f"Trainable params: {trainable_params:,} / {total_params:,} "
        f"({100.0 * trainable_params / total_params:.2f}%)"
    )

    optimizer = bnb.optim.PagedAdamW8bit(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )

    micro_steps_total = int(math.ceil(len(train_data) * args.epochs))
    total_opt_steps = max(1, math.ceil(micro_steps_total / args.grad_accum))
    if args.max_steps > 0:
        total_opt_steps = min(total_opt_steps, args.max_steps)

    warmup_steps = max(1, int(total_opt_steps * 0.05))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)
    for _ in range(start_opt_step):
        scheduler.step()

    torch.cuda.reset_peak_memory_stats()
    init_val_loss = evaluate_validation(model, val_data)
    print(
        f"[step {start_opt_step:04d}] val_loss={init_val_loss:.4f} (ppl={math.exp(init_val_loss):.2f})"
    )
    if start_opt_step == 0:
        best_val_loss = init_val_loss

    history: list[dict[str, Any]] = [{"step": start_opt_step, "val_loss": round(init_val_loss, 4)}]
    global_opt_step = 0
    accum_loss = 0.0
    accum_count = 0
    log_loss_sum = 0.0
    log_loss_steps = 0
    t_start = time.monotonic()

    base_transformer = model.base_model.model.model
    lm_head = model.base_model.model.lm_head
    model.train()

    epoch_idx = 0
    stop_training = False
    rng = random.Random(args.seed)
    skip_micro_steps = start_opt_step * args.grad_accum
    seen_micro_steps = 0

    while not stop_training:
        epoch_idx += 1
        indices = list(range(len(train_data)))
        rng.shuffle(indices)

        for idx in indices:
            seen_micro_steps += 1
            if seen_micro_steps <= skip_micro_steps:
                if seen_micro_steps % args.grad_accum == 0:
                    global_opt_step += 1
                continue

            ex = train_data[idx]
            input_ids = ex["input_ids"].unsqueeze(0).to("cuda")
            labels = ex["labels"].unsqueeze(0).to("cuda")

            out = base_transformer(input_ids=input_ids, use_cache=False)
            loss = chunked_causal_lm_loss(out.last_hidden_state, labels, lm_head, chunk_size=64)
            (loss / args.grad_accum).backward()

            accum_loss += float(loss.item())
            accum_count += 1

            if accum_count == args.grad_accum:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], max_norm=1.0
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                global_opt_step += 1
                step_loss = accum_loss / accum_count
                log_loss_sum += step_loss
                log_loss_steps += 1
                accum_loss = 0.0
                accum_count = 0

                if global_opt_step % 10 == 0 or global_opt_step == total_opt_steps:
                    elapsed = time.monotonic() - t_start
                    done_this_run = max(1, global_opt_step - start_opt_step)
                    avg_loss = log_loss_sum / max(log_loss_steps, 1)
                    peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
                    lr_now = scheduler.get_last_lr()[0]
                    eta_min = (elapsed / done_this_run) * (total_opt_steps - global_opt_step) / 60.0
                    print(
                        f"[step {global_opt_step:04d}/{total_opt_steps:04d} | ep {epoch_idx}] "
                        f"train_loss={avg_loss:.4f} | lr={lr_now:.2e} | peak_vram={peak_mb:.0f}MB | "
                        f"elapsed={elapsed/60:.1f}m | eta={eta_min:.1f}m"
                    )
                    history.append({"step": global_opt_step, "train_loss": round(avg_loss, 4)})
                    log_loss_sum = 0.0
                    log_loss_steps = 0

                if (
                    global_opt_step % args.eval_every_steps == 0
                    or global_opt_step == total_opt_steps
                ):
                    val_loss = evaluate_validation(model, val_data)
                    print(
                        f"  --> [eval step {global_opt_step:04d}] val_loss={val_loss:.4f} "
                        f"(ppl={math.exp(val_loss):.2f}, best={best_val_loss:.4f})"
                    )
                    history.append({"step": global_opt_step, "val_loss": round(val_loss, 4)})

                    model.save_pretrained(latest_dir)
                    tokenizer.save_pretrained(latest_dir)
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        model.save_pretrained(best_dir)
                        tokenizer.save_pretrained(best_dir)
                        print(f"  --> Saved new best adapter to {best_dir}")
                    save_resume_meta(
                        resume_meta_path, global_opt_step, total_opt_steps, best_val_loss, args, latest_dir
                    )

                if global_opt_step >= total_opt_steps:
                    stop_training = True
                    break

    total_time_min = (time.monotonic() - t_start) / 60.0
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024**2)
    summary = {
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "model_id": args.model_id,
        "train_examples": len(train_data),
        "val_examples": len(val_data),
        "epochs": args.epochs,
        "grad_accum": args.grad_accum,
        "resumed_from_step": start_opt_step,
        "optimizer_steps": global_opt_step,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "best_val_loss": round(best_val_loss, 4),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "session_minutes": round(total_time_min, 2),
        "best_adapter_dir": str(best_dir),
        "history": history,
    }
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"\nTraining complete in {total_time_min:.1f} min | "
        f"best_val={best_val_loss:.4f} | peak_vram={peak_vram_mb:.0f} MB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
