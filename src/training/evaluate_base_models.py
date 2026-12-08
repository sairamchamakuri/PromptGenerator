"""Verify Qwen2.5-1.5B-Instruct compatibility and VRAM footprint on local RTX 2050 hardware."""

from __future__ import annotations

import gc
import json
import platform
import sys
from pathlib import Path
from typing import Any

import bitsandbytes as bnb
import peft
import torch
import transformers
from huggingface_hub import HfApi
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = PROJECT_ROOT / "outputs" / "hardware_evaluation.json"

CANDIDATES = [
    "Qwen/Qwen2.5-1.5B-Instruct",
]


def inspect_system() -> dict[str, Any]:
    info: dict[str, Any] = {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "bitsandbytes": bnb.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        info["vram_total_mb"] = round(props.total_memory / (1024**2), 1)
        info["compute_capability"] = f"{props.major}.{props.minor}"
    return info


def inspect_hf_repo(model_id: str) -> dict[str, Any]:
    """Inspect model repository size, gating, and config without downloading full weights."""
    api = HfApi()
    result: dict[str, Any] = {"model_id": model_id}
    try:
        info = api.model_info(model_id, files_metadata=True)
        result["gated"] = bool(getattr(info, "gated", False))
        safetensor_bytes = sum(
            s.size or 0 for s in (info.siblings or []) if s.rfilename.endswith(".safetensors")
        )
        result["weights_disk_gb"] = round(safetensor_bytes / (1024**3), 2)
        result["pipeline_tag"] = getattr(info, "pipeline_tag", None)
    except Exception as exc:  # noqa: BLE001
        result["repo_error"] = str(exc)

    try:
        cfg = AutoConfig.from_pretrained(model_id)
        result["model_type"] = getattr(cfg, "model_type", None)
        result["architectures"] = getattr(cfg, "architectures", None)
        result["config_supported"] = True
    except Exception as exc:  # noqa: BLE001
        result["config_supported"] = False
        result["config_error"] = str(exc)
    return result


def benchmark_4bit_qlora_fit(model_id: str, seq_len: int = 384) -> dict[str, Any]:
    """Attempt 4-bit NF4 load + 1 LoRA forward/backward pass and measure peak VRAM."""
    res: dict[str, Any] = {"model_id": model_id, "seq_len": seq_len}
    if not torch.cuda.is_available():
        res["status"] = "skipped_no_cuda"
        return res

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    try:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map={"": 0},
            dtype=torch.float16,
        )
        load_vram_mb = torch.cuda.max_memory_allocated() / (1024**2)

        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lora_cfg)
        trainable, total = model.get_nb_trainable_parameters()

        # Run one real forward + backward step at target sequence length.
        input_ids = torch.randint(10, 500, (1, seq_len), device="cuda")
        outputs = model(input_ids=input_ids, labels=input_ids)
        loss = outputs.loss
        loss.backward()
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024**2)

        res.update(
            {
                "status": "compatible_ok",
                "load_vram_mb": round(load_vram_mb, 1),
                "peak_train_vram_mb": round(peak_vram_mb, 1),
                "trainable_params": trainable,
                "total_params": total,
            }
        )
        del model, outputs, loss, input_ids, tokenizer
    except Exception as exc:  # noqa: BLE001
        res["status"] = "failed"
        res["error"] = str(exc)
        res["peak_vram_before_fail_mb"] = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return res


def main() -> int:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    system = inspect_system()
    print("=== System & Framework ===")
    print(json.dumps(system, indent=2))

    repo_checks = []
    fit_checks = []
    for model_id in CANDIDATES:
        print(f"\n=== Inspecting HF Repo: {model_id} ===")
        repo_info = inspect_hf_repo(model_id)
        print(json.dumps(repo_info, indent=2))
        repo_checks.append(repo_info)

        # Only attempt full weight download + GPU fit if weights <= 6 GB (fits 4GB VRAM in 4-bit)
        # and config is supported by installed transformers.
        disk_gb = repo_info.get("weights_disk_gb") or 99.0
        if not repo_info.get("config_supported"):
            fit_checks.append(
                {
                    "model_id": model_id,
                    "status": "incompatible_transformers_or_gated",
                    "reason": repo_info.get("config_error", "unsupported config"),
                }
            )
        elif disk_gb > 6.0:
            fit_checks.append(
                {
                    "model_id": model_id,
                    "status": "exceeds_4gb_vram_footprint",
                    "weights_disk_gb": disk_gb,
                    "reason": (
                        f"Full safetensors footprint is {disk_gb} GB; 4-bit weights + activations/PLE "
                        "exceed 4 GB VRAM on RTX 2050 without heavy CPU offloading."
                    ),
                }
            )
        else:
            print(f"Running 4-bit QLoRA fit smoke test on {model_id}...")
            fit_res = benchmark_4bit_qlora_fit(model_id)
            print(json.dumps(fit_res, indent=2))
            fit_checks.append(fit_res)

    report = {
        "system": system,
        "repo_checks": repo_checks,
        "fit_checks": fit_checks,
    }
    with REPORT_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved hardware compatibility report to {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
