"""Structured prompt-engineering dataset generator matching meta-prompt and expert-prompt patterns."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_STRUCTURED_DIR = PROJECT_ROOT / "data" / "raw_structured"
DEFAULT_MODEL = "gemini-3.5-flash-lite"


class PromptPair(BaseModel):
    """Single training pair mapping a minimal input to a structured engineered prompt."""

    user_input: str = Field(
        description="Realistic minimal user request (3-18 words across everyday, coding, learning, data, career, and project tasks)."
    )
    professional_prompt: str = Field(
        description="Complete, structured, multi-part professional prompt with task-specific bullets and Expected output."
    )


class BatchResponse(BaseModel):
    """Structured batch returned by Gemini."""

    examples: list[PromptPair]


SYSTEM_INSTRUCTION = """You curate gold-standard training pairs for an AI Prompt Generator that turns minimal user inputs into complete, professionally engineered, structured AI prompts.

CRITICAL RULES:
1. NEVER execute the task directly, and NEVER output short 1-paragraph rewrites (2-4 sentence paraphrases are strictly rejected).
2. Preserve exact intent — NEVER invent unstated facts or assumptions:
   - Do NOT invent personal reasons, ages, job titles, company names, durations, dates, dataset figures, or unstated facts.
   - Do NOT assume unstated actions (e.g., for a leave request, do NOT assume pending work is already completed/covered unless the user said so; instead instruct to use placeholders or keep it polite without inventing reasons).
   - Use natural `[placeholders]` for missing information (dates, names, input code, dataset, target field, etc.).
3. Required multi-part structure (alternate naturally between these two gold-standard patterns):

   PATTERN A — Prompt-Engineering Meta-Prompt (~50% of batch; ideal for emails, workplace communication, writing, resumes, planning, business, analysis):
   Act as an expert professional prompt engineer. Generate a detailed and effective prompt for the following request:

   "<Polished preservation of the user's original request>"

   The prompt should instruct the AI to:

   - Adopt the role of <appropriate expert/assistant role>.
   - <6 to 9 specific, actionable, task-tailored instructions covering objective, tone, placeholders for missing info, what NOT to invent, formatting, and closing/structure.>

   Expected output: <Clear description of the final deliverable with editable placeholders where applicable.>

   PATTERN B — Structured Direct Expert Prompt (~50% of batch; ideal for coding, OOP/technical tutorials, explanations, debugging, data analysis, system/project design):
   Act as an expert <domain specialist/instructor/engineer>. <Clear, structured framing of the objective and audience/depth.>

   The <explanation / implementation / analysis / guide> should cover:

   - <6 to 9 specific, task-tailored technical, pedagogical, or analytical requirements.>

   <1-2 concise sentences on progression, avoiding unsupported assumptions, or coding/quality standards.>

   Expected output: <Clear description of the final deliverable.>

4. Task-specific instructions & clean language:
   - Tailor bullets strictly to the task (emails need communication/tone/subject/placeholder bullets; coding needs input/output/edge-case/error-handling bullets; explanations need progressive concepts/code-or-real-world-example bullets; data analysis needs trends/comparisons/methodology bullets).
   - NEVER use exaggerated fluff ("emotionally resonant", "deeply meaningful", "unconditional", "masterclass", "ruthless objectivity").
   - Output only the prompt itself (zero preamble)."""

TASK_DOMAINS = (
    "workplace emails (leave extension, meeting requests, follow-ups, apologies, polite declines, status updates)",
    "personal messages and everyday writing (birthday wishes, thank-you notes, invitations, speeches, announcements)",
    "programming fundamentals and utilities (Python, JavaScript, SQL, Bash, algorithms, file/data scripts)",
    "object-oriented programming, design patterns, debugging, unit testing, and code refactoring",
    "educational explanations and tutorials (programming concepts, ML/AI basics, math, science, finance, history)",
    "data analysis, sales trend reports, spreadsheet modeling, KPI interpretation, and survey analysis",
    "resumes for freshers or career switchers, cover letters, and interview preparation",
    "software/web project development plans, REST API design, database schemas, and system architecture",
    "marketing copy, product descriptions, blog outlines, social media plans, and creative writing briefs",
    "personal productivity, travel itineraries, study plans, fitness routines, and practical checklists",
)


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.lower())).strip()


def load_env_config(cli_model: str | None) -> tuple[str, str]:
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise RuntimeError("GEMINI_API_KEY is missing or unset in .env.")
    model = (cli_model or DEFAULT_MODEL).strip()
    return api_key, model


def load_manifest(out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    mpath = out_dir / "manifest.json"
    if mpath.exists():
        with mpath.open("r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "batches": [],
        "total_raw_examples": 0,
    }


def save_manifest(out_dir: Path, manifest: dict[str, Any]) -> None:
    manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
    manifest["total_raw_examples"] = sum(b["count"] for b in manifest["batches"])
    mpath = out_dir / "manifest.json"
    tmp_path = mpath.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    tmp_path.replace(mpath)


def _read_jsonl(path: Path) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_existing_examples(out_dir: Path, manifest: dict[str, Any]) -> tuple[list[dict[str, str]], int]:
    existing: list[dict[str, str]] = []
    disk_files = sorted(out_dir.glob("batch_*.jsonl"))
    disk_names = {p.name for p in disk_files}
    manifest["batches"] = [b for b in manifest["batches"] if b["file"] in disk_names]
    seen_files = {b["file"] for b in manifest["batches"]}

    for path in disk_files:
        rel_name = path.name
        batch_records = _read_jsonl(path)
        existing.extend(batch_records)
        if rel_name not in seen_files:
            match = re.search(r"batch_(\d+)\.jsonl$", rel_name)
            batch_id = int(match.group(1)) if match else len(manifest["batches"]) + 1
            manifest["batches"].append(
                {
                    "batch_id": batch_id,
                    "file": rel_name,
                    "count": len(batch_records),
                    "model": "recovered",
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }
            )
            seen_files.add(rel_name)

    next_batch_id = max((b["batch_id"] for b in manifest["batches"]), default=0) + 1
    return existing, next_batch_id


def build_batch_prompt(batch_size: int, call_seq: int, base_seed: int) -> str:
    call_rng = random.Random(base_seed * 10007 + call_seq * 7919)
    domains = call_rng.sample(TASK_DOMAINS, 4)
    nonce = call_rng.randint(100000, 999999)

    return (
        f"Batch #{call_seq} (seed {nonce}): Generate {batch_size} diverse, high-craft user_input -> professional_prompt pairs.\n"
        f"- Cover varied tasks across: {domains[0]}; {domains[1]}; {domains[2]}; and {domains[3]}.\n"
        "- Use Pattern A (Prompt-Engineering Meta-Prompt) for roughly half the examples and Pattern B (Structured Direct Expert Prompt) for the other half.\n"
        "- Every example MUST include 6-9 genuinely task-specific bullet points (separated by \\n) and end with an 'Expected output:' line.\n"
        "- STRICT FIDELITY: Keep the preserved objective faithful to user_input. NEVER invent unstated timeframes (like 'two weeks ago'), "
        "unstated handover/pending-work status, personal reasons, or job titles; use [placeholders] for missing info."
    )


def generate_batch_with_retry(
    client: genai.Client,
    model: str,
    prompt: str,
    temperature: float,
    max_retries: int,
) -> list[dict[str, str]]:
    delay = 2.0
    for attempt in range(1, max_retries + 1):
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=temperature,
                    response_mime_type="application/json",
                    response_schema=BatchResponse,
                ),
            )
            parsed = response.parsed
            if parsed is None:
                data = json.loads(response.text)
                parsed = BatchResponse.model_validate(data)
            return [
                {
                    "user_input": item.user_input.strip(),
                    "professional_prompt": item.professional_prompt.strip(),
                }
                for item in parsed.examples
                if item.user_input.strip() and item.professional_prompt.strip()
            ]
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)
            if any(
                code in msg
                for code in (
                    "400 INVALID_ARGUMENT",
                    "401 ",
                    "403 ",
                    "404 NOT_FOUND",
                    "GenerateRequestsPerDay",
                )
            ):
                raise
            if attempt == max_retries:
                raise
            wait_s = min(delay + random.uniform(0.0, 1.5), 60.0)
            print(f"  [warn] Attempt {attempt}/{max_retries} failed ({exc}). Retrying in {wait_s:.1f}s...", file=sys.stderr)
            time.sleep(wait_s)
            delay *= 2.0
    return []


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate structured prompt-engineering training pairs.")
    parser.add_argument("--out-dir", type=Path, default=RAW_STRUCTURED_DIR)
    parser.add_argument("--target-count", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=15)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--sleep", type=float, default=1.5)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--timeout-sec", type=int, default=120)
    parser.add_argument("--seed", type=int, default=777)
    return parser.parse_args()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True)

    args = parse_args()
    out_dir = args.out_dir
    manifest = load_manifest(out_dir)
    existing_examples, next_batch_id = load_existing_examples(out_dir, manifest)
    save_manifest(out_dir, manifest)

    api_key, model = load_env_config(args.model)
    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=args.timeout_sec * 1000))

    seen_inputs = {normalize_text(ex["user_input"]) for ex in existing_examples}
    current_count = len(existing_examples)
    print(
        f"Starting structured generation | model={model} | existing={current_count} | "
        f"target={args.target_count} | batch_size={args.batch_size} | workers={args.workers}"
    )

    if current_count >= args.target_count:
        print("Target already reached.")
        return 0

    state_lock = threading.Lock()
    workers = max(1, args.workers)
    call_counter = next_batch_id

    def run_one_call(req_size: int, prompt_text: str) -> tuple[list[dict[str, str]], float]:
        t0 = time.monotonic()
        pairs = generate_batch_with_retry(
            client=client,
            model=model,
            prompt=prompt_text,
            temperature=args.temperature,
            max_retries=args.max_retries,
        )
        return pairs, time.monotonic() - t0

    with ThreadPoolExecutor(max_workers=workers) as executor:
        in_flight: set[Any] = set()

        def maybe_submit() -> bool:
            nonlocal call_counter
            with state_lock:
                projected = current_count + len(in_flight) * args.batch_size
                if current_count >= args.target_count or projected >= args.target_count + args.batch_size:
                    return False
                remaining = max(1, args.target_count - current_count)
                req_size = min(args.batch_size, remaining)
                seq = call_counter
                call_counter += 1
            prompt_text = build_batch_prompt(req_size, seq, args.seed)
            in_flight.add(executor.submit(run_one_call, req_size, prompt_text))
            return True

        for _ in range(workers):
            if not maybe_submit():
                break

        while in_flight:
            done, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
            for fut in done:
                try:
                    raw_pairs, elapsed = fut.result()
                except Exception as exc:  # noqa: BLE001
                    print(f"  [error] Worker batch failed permanently: {exc}", file=sys.stderr)
                    continue

                with state_lock:
                    if current_count >= args.target_count:
                        continue
                    accepted: list[dict[str, str]] = []
                    skipped_dups = 0
                    for pair in raw_pairs:
                        norm_in = normalize_text(pair["user_input"])
                        if not norm_in or norm_in in seen_inputs:
                            skipped_dups += 1
                            continue
                        seen_inputs.add(norm_in)
                        accepted.append(pair)

                    if not accepted:
                        print(f"  [warn] Call yielded 0 novel pairs (skipped {skipped_dups} dups, {elapsed:.1f}s)")
                    else:
                        batch_id = next_batch_id
                        next_batch_id += 1
                        batch_filename = f"batch_{batch_id:04d}.jsonl"
                        with (out_dir / batch_filename).open("w", encoding="utf-8") as f:
                            for item in accepted:
                                f.write(json.dumps(item, ensure_ascii=False) + "\n")
                        manifest["batches"].append(
                            {
                                "batch_id": batch_id,
                                "file": batch_filename,
                                "count": len(accepted),
                                "model": model,
                                "created_at": datetime.now(timezone.utc).isoformat(),
                            }
                        )
                        save_manifest(out_dir, manifest)
                        existing_examples.extend(accepted)
                        current_count = len(existing_examples)
                        print(
                            f"  [batch {batch_id:04d}] saved {len(accepted)} examples "
                            f"(skipped_dups={skipped_dups}, {elapsed:.1f}s) | total={current_count}/{args.target_count}"
                        )

            if args.sleep > 0:
                time.sleep(args.sleep)
            while len(in_flight) < workers:
                if not maybe_submit():
                    break

    print(f"Completed! Structured raw dataset now contains {current_count} examples in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
