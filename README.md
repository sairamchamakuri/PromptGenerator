# Prompt Generator

An end-to-end AI/ML engineering project that fine-tunes **Qwen2.5-1.5B-Instruct** using 4-bit QLoRA and integrates the trained adapter into a FastAPI web application and CLI for converting brief user instructions into structured, copy-paste-ready AI prompts.

---

## 1. Project Overview

Short user queries (such as `"Explain OOP in Python"` or `"Write mail to manager for leave"`) usually omit role framing, structure, constraints, and placeholders. **Prompt Generator** solves this by functioning as a dedicated prompt-engineering model rather than executing tasks directly.

From a brief input, the fine-tuned model generates a copy-paste-ready prompt containing an expert role, structured requirements, tone constraints, non-hallucination rules, and `[placeholders]` for missing context. Using a locally fine-tuned 1.5B model provides consistent formatting without meta-wrappers and zero external LLM API calls at runtime (`4 GB` VRAM).

---

## 2. Project Architecture

The project separates **offline model development** from **local runtime serving**:

- **Model development workflow:** Dataset generation → Data cleaning and preprocessing → Dataset preparation → Model fine-tuning → Model evaluation → Final `v4` adapter.
- **Application workflow:** User input → Frontend → FastAPI backend → Inference engine → Fine-tuned Qwen model → Generated prompt.

```mermaid
flowchart TB
    subgraph DEV["Offline Model Development Workflow"]
        D1[Gemini Dataset Generation] --> D2[Validation, Dedup & Direct Conversion]
        D2 --> D3[Leak-Free Train / Val / Holdout Splits]
        D3 --> D4[4-Bit QLoRA Fine-Tuning]
        D4 --> D5[Holdout Evaluation]
        D5 --> D6[(Final Adapter: v4/best)]
    end

    subgraph APP["Runtime Application Workflow"]
        A1[User Input] --> A2[HTML/CSS/JS UI + Firebase Auth]
        A2 -->|REST + SSE + JWT| A3[FastAPI Backend + SQLite]
        A3 --> A4[PromptGeneratorEngine]
        D6 -.->|Loaded at Startup| A4
        A4 --> A5[Qwen2.5-1.5B-Instruct + v4 LoRA]
        A5 -->|Streamed Tokens| A4
        A4 -->|SSE Deltas| A3
        A3 --> A2
        A2 --> A6[Generated Prompt]
    end
```

---

## 3. Dataset Collection and Preparation

Training pairs were synthesized **offline** via the Google Gemini API (`google-genai`) using Pydantic schemas (`user_input`, `professional_prompt`).

- **Raw Generated Data (`data/raw*/`):** Initial batches (`data/raw/`: `540` files, `7,010` pairs), alignment batches (`raw_aligned/`, `raw_aligned_rich/`), and the structured batch (`data/raw_structured/`: `167` files, **`2,405` pairs**).
- **Cleaning & Deduplication (`validate_dataset.py`):** Filters refusal boilerplate, enforces length bounds (`>= 65` words, `>= 400` chars), removes exact duplicates, and applies Jaccard deduplication (`0.60` unigram input threshold; `0.50` 4-gram prompt threshold). On `raw_structured/`, **`1,318` pairs (`54.8%`)** passed (`1,076` near-duplicate inputs, `10` length outliers, and `1` short prompt rejected per `quality_report_structured.json`).
- **Conversion & Final Dataset (`convert_to_direct_prompts.py`):** `cleaned_structured.jsonl` (`1,317` rows) mixed direct prompts with meta-wrapped `"The prompt should instruct..."` / `"Expected output:"` entries. Conversion stripped `"Expected output:"`, rewrote meta-wrapped entries into direct imperative prompts via Gemini (`temperature=0.2`), and dropped forbidden phrases or entries `< 45` words—producing **`data/cleaned/cleaned_direct_structured.jsonl` (`1,270` examples)**.
- **Leakage-Free Splits (`prepare_splits.py`):** Shuffled (`seed=42`) into **`splits_direct_structured/`** with **`1,070` train**, **`100` validation**, and **`100` test** (`1,270` total), asserting zero normalized `user_input` overlap across splits.

---

## 4. Base Model Selection

Hardware profiling (`outputs/hardware_evaluation.json`) on an **NVIDIA GeForce RTX 2050 (`4,095.6 MB` VRAM, compute `8.6`)** selected **`Qwen/Qwen2.5-1.5B-Instruct`** (`1.56B` parameters, `2.88 GB` weights), consuming `1,125.1 MB` VRAM in 4-bit NF4 (`1,423.0 MB` benchmark training peak). The base model remains frozen and was not trained from scratch; fine-tuning produces an independent `70.49 MB` LoRA adapter (`models/qwen2.5-1.5b-prompt-lora-v4/best/`).

---

## 5. Model Fine-Tuning and Training

Fine-tuning (`src/training/train_lora.py`) applied **4-bit NF4 QLoRA** (`bfloat16` compute, double quantization) within a `4 GB` VRAM budget:

- **Formatting & Loss Masking:** `tokenize_example()` applies `build_chat_messages()` (`SYSTEM_PROMPT` in `src/common/prompts.py`) and `apply_chat_template()`, masking system/user prefix tokens with `-100` so cross-entropy loss optimizes only assistant tokens.
- **VRAM Efficiency:** Uses non-reentrant gradient checkpointing (`use_cache=False`) and **chunked cross-entropy loss (`chunk_size=64` with checkpointing)** across the `151k`-token vocabulary head.
- **LoRA & `v4` Hyperparameters:** `r=16`, `lora_alpha=32`, `lora_dropout=0.05` across all 7 linear projections (`18,464,768` trainable params, `1.18%` of total); `PagedAdamW8bit` (`lr=2e-4`, `weight_decay=0.01`, grad clip `1.0`), cosine schedule (`5%` warmup), batch size `1`, `grad_accum=16`, **`2.5` epochs (`168` optimizer steps)**, `max_length=420` (`74.86 min`, `1,424.7 MB` peak VRAM per `training_metrics.json`).
- **Checkpointing & Selection:** Saves `latest/` + `resume_meta.json` each evaluation cycle for `--resume` and updates `best/` only when validation loss strictly decreases. Across `v1`–`v4`, `v4` (`best_val_loss=1.4302` at step `160`) was selected for eliminating meta-wrappers while converging cleanly.

---

## 6. Model Evaluation and Performance Analysis

Evaluation (`src/evaluation/evaluate_model.py`) measures masked assistant-token cross-entropy loss and perplexity (`exp(loss)`) on `test_holdout.jsonl` for base vs `PeftModel` weights, single-sample generation latency (`time.monotonic()`), word counts, and peak VRAM across holdout and `8` novel unseen prompts.

| Version | Evaluation Dataset | Base Loss / PPL | Fine-Tuned Loss / PPL | Median Latency / Peak VRAM |
| :--- | :--- | :--- | :--- | :--- |
| **`v1`** (`model_evaluation_report.json`) | `splits/test_holdout.jsonl` (`250`) | `3.3648` / `28.93` | `2.2484` / `9.47` | `21.70 s` / `1,273.8 MB` |
| **`v2`** (`model_evaluation_report_v2.json`) | `splits_faithful/test_holdout.jsonl` (`150`) | `2.5563` / `12.89` | `1.3640` / `3.91` | `15.21 s` / `1,273.8 MB` |
| **`v3`** (`model_evaluation_report_v3.json`) | `splits_structured/test_holdout.jsonl` (`110`) | `2.3830` / `10.84` | `1.2909` / `3.64` | `14.67 s` / `1,274.6 MB` |
| **`v4`** (`training_metrics.json`) | `splits_direct_structured/val.jsonl` (`100`) | `2.5274` / `12.52` *(step 0)* | `1.4302` / `4.18` *(step 160)* | `1,424.7 MB` *(train peak)* |

**Findings & Limitations:** Fine-tuning lowered perplexity consistently against the base model while keeping 4-bit inference within `~1.27 GB` VRAM. However, `v1`–`v3` reports use each iteration's own split rather than one cross-version benchmark, no standalone `v4` holdout evaluation JSON exists in `outputs/`, and automated semantic rubric metrics are not implemented beyond perplexity and manual inspection (`test_interactive.py`).

---

## 7. Application Development and Model Integration

- **Inference Engine (`src/app/engine.py`):** Loads `Qwen/Qwen2.5-1.5B-Instruct` with `v4/best`. Under `--precision auto`, selects `fp16` (`merge_and_unload()`) when `>= 3,400 MB` VRAM is free, else 4-bit NF4 (or `cpu_fp32`), streaming via `TextIteratorStreamer` with `_EventStoppingCriteria` abort support.
- **Backend & Storage (`server.py`, `auth_store.py`):** FastAPI loads the engine in `lifespan()`, serves SSE (`/api/generate/stream`, `/api/generate/stop`), verifies Firebase JWTs via `google-auth`, and stores user profiles, `temperature`, `max_new_tokens`, and history in SQLite (`data/app_users.db`).
- **Frontend & CLI (`index.html`, `cli.py`):** Single-page web UI using Firebase JS SDK `11.1.0` (SSE streaming, Stop button, prompt copy/edit-to-regenerate, history management, settings) plus a standalone local CLI.

---

## 8. Technology Stack

| Category | Technologies Verified in Code |
| :--- | :--- |
| **Programming Language** | Python `3.10.11`, HTML5, CSS3, ES6 JavaScript |
| **Base Model** | `Qwen/Qwen2.5-1.5B-Instruct` |
| **Fine-Tuning** | `peft` (`0.21.3`), 4-bit NF4 QLoRA (`bitsandbytes` `0.50.2`), chunked CE loss |
| **ML Frameworks** | PyTorch (`2.6.0+cu124`), `transformers` (`5.20.2`), `accelerate`, `safetensors`, `trl`, `huggingface-hub` |
| **Data Processing** | `google-genai`, `datasets`, `pydantic`, custom Jaccard deduplication |
| **Backend** | FastAPI, Uvicorn (SSE), `python-dotenv` |
| **Frontend** | Vanilla HTML/CSS/JS, Firebase JS SDK (`11.1.0`) |
| **Auth & Storage** | Firebase Authentication (`google-auth` JWT verification), SQLite (`sqlite3`) |

---

## 9. Project Structure

```text
Prompt/
├── .env.example          # Template for Firebase Auth and offline Gemini keys
├── .gitignore            # Excludes secrets, .venv/, datasets, DB, outputs & model weights
├── README.md             # Project technical documentation
├── requirements.txt      # ML training, evaluation & runtime dependencies
├── requirements-data.txt # Minimal offline dataset-pipeline dependencies
├── run_app.bat           # Windows launcher for the Web UI
├── data/                 # Offline raw/cleaned JSONL datasets, splits & runtime SQLite DB
├── models/               # Saved QLoRA adapters across v1–v4 (runtime uses v4/best)
├── outputs/              # Hardware, training metrics & evaluation JSON reports
└── src/
    ├── app/              # FastAPI server, inference engine, SQLite store, CLI & Web UI
    ├── common/           # Shared system prompt and chat message template builder
    ├── data_pipeline/    # Offline Gemini generation, validation/dedup & conversion scripts
    ├── training/         # Hardware compatibility check, split builder & QLoRA trainer
    └── evaluation/       # Holdout benchmark evaluator and interactive comparison CLI
```
