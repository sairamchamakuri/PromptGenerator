"""Faithful, non-hallucinating Gemini dataset generator for minimal-input -> professional-prompt pairs."""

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
RAW_ALIGNED_DIR = PROJECT_ROOT / "data" / "raw_aligned"
MANIFEST_PATH = RAW_ALIGNED_DIR / "manifest.json"
DEFAULT_MODEL = "gemini-3.1-flash-lite"


class PromptPair(BaseModel):
    """Single training pair mapping a minimal user input to a faithful professional prompt."""

    user_input: str = Field(
        description="Realistic minimal user request (2-18 words across everyday, coding, writing, data, business, and creative tasks)."
    )
    professional_prompt: str = Field(
        description="Clear, task-oriented AI prompt faithful to user_input, using [placeholders] for missing details and zero invented facts."
    )


class BatchResponse(BaseModel):
    """Structured batch returned by Gemini."""

    examples: list[PromptPair]


SYSTEM_INSTRUCTION = """You curate high-craft training pairs for an AI Prompt Generator that turns brief user inputs into clear, effective, ready-to-use AI prompts.

CRITICAL RULES (STRICTLY ENFORCED):
1. Preserve exact intent — NEVER invent unstated facts:
   - Do NOT invent personal history, ages, job titles, company names, team sizes, leave durations, specific dates, numeric metrics, or fictional scenarios unless the user input stated them.
   - Whenever the user has not specified dates, names, target audience, dataset schema, code, or company details, represent them cleanly with natural `[placeholders]` (e.g., `[Start Date]`, `[End Date]`, `[Your Name]`, `[Insert Data]`).
   - Do NOT spam robotic `[Feature 1]`, `[Category 2]` placeholders everywhere.
2. Add genuine prompt-engineering value (NEVER output shallow 30-word paraphrases):
   - Include an appropriate AI role ONLY when it improves the output; vary openings naturally instead of starting every prompt with "Act as a...".
   - Specify clear, actionable instructions, tone, edge-case or input/output handling, what to avoid (e.g., unnecessary jargon or overly complicated explanations), and expected output format.
3. Match length & structure strictly to task complexity:
   - Simple everyday requests (emails, wishes, short messages, basic utilities): crisp, complete **50–85 word** prompts without padding or exaggerated language.
   - Medium requests (resumes, educational explanations, data trend analysis, marketing copy): well-structured **80–135 word** prompts covering key sections, clarity/progression, methodology, and placeholders.
   - Complex technical or project requests (application development, system architecture, multi-step debugging, analytical workflows): thorough **110–185 word** prompts covering requirements, constraints, implementation details, and deliverables.
4. Structural variety (NO rigid single template):
   - Mix three natural styles across each batch:
     (a) Direct task instructions with clear constraints and output format (no "Act as..." opener).
     (b) Role-framed prose prompts ("Act as..." / "As a...").
     (c) Structured prompt briefs with clean newline-formatted bullet points (`\\n- ...`) and an `Expected output:` line.
   - NEVER use bloated buzzwords like "emotionally resonant", "deeply meaningful", "unconditional", "masterclass", "hyper-specific", or "ruthless objectivity".
   - Output only the prompt itself (zero meta-preamble)."""

TASK_MIX_LENSES = (
    "everyday workplace emails, leave requests, apologies, invitations, and personal messages",
    "Python, JavaScript, SQL, Bash, and utility programming tasks with clear input/output specs",
    "data analysis, monthly/sales trend evaluation, KPI reporting, and spreadsheet modeling",
    "resumes for freshers or experienced roles, cover letters, and interview preparation",
    "clear progressive explanations of technical, scientific, or academic concepts for learners",
    "marketing copy, product writing, blog outlines, and structured business communications",
    "full project development specs, API design, database schemas, testing, and debugging",
    "creative writing, speeches, travel itineraries, study plans, and practical checklists",
)

STYLE_NOTES = (
    "mix direct imperative instructions, role-framed prose, and structured bulleted prompt briefs with newline bullets",
    "ensure at most 30% of prompts open with 'Act as' and use clean newline bullets on multi-requirement prompts",
    "keep simple requests crisp (50-80 words) while giving technical, resume, data, or project tasks structured deliverables",
    "vary openings naturally across direct instructions, context-first framing, and structured requirement checklists",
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


def load_manifest() -> dict[str, Any]:
    RAW_ALIGNED_DIR.mkdir(parents=True, exist_ok=True)
    if MANIFEST_PATH.exists():
        with MANIFEST_PATH.open("r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "batches": [],
        "total_raw_examples": 0,
    }


def save_manifest(manifest: dict[str, Any]) -> None:
    manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
    manifest["total_raw_examples"] = sum(b["count"] for b in manifest["batches"])
    tmp_path = MANIFEST_PATH.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    tmp_path.replace(MANIFEST_PATH)


def _read_jsonl(path: Path) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_existing_examples(manifest: dict[str, Any]) -> tuple[list[dict[str, str]], int]:
    existing: list[dict[str, str]] = []
    disk_files = sorted(RAW_ALIGNED_DIR.glob("batch_*.jsonl"))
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
    lenses = call_rng.sample(TASK_MIX_LENSES, 3)
    style = call_rng.choice(STYLE_NOTES)
    nonce = call_rng.randint(100000, 999999)

    return (
        f"Batch #{call_seq} (seed {nonce}): Generate {batch_size} diverse, realistic user_input -> professional_prompt pairs.\n"
        f"- Draw widely across {lenses[0]}; {lenses[1]}; and {lenses[2]} (plus any other practical real-world requests).\n"
        f"- Stylistically, {style}.\n"
        "- Include both simple everyday requests (crisp 55-85 word prompts with role/tone/[placeholders]) "
        "and medium/complex tasks (85-180 word prompts, many using clean \\n bullet lists and clear deliverables).\n"
        "- STRICT CHECK: Never output thin 30-word paraphrases, and NEVER invent unstated job roles, ages, durations, dates, dataset contents, or exaggerated adjectives."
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
    parser = argparse.ArgumentParser(description="Generate faithful, non-hallucinating prompt pairs.")
    parser.add_argument("--out-dir", type=Path, default=RAW_ALIGNED_DIR)
    parser.add_argument("--target-count", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=15)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--sleep", type=float, default=1.5)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--timeout-sec", type=int, default=120)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True)

    args = parse_args()
    global RAW_ALIGNED_DIR, MANIFEST_PATH
    RAW_ALIGNED_DIR = args.out_dir
    MANIFEST_PATH = RAW_ALIGNED_DIR / "manifest.json"
    manifest = load_manifest()
    existing_examples, next_batch_id = load_existing_examples(manifest)
    save_manifest(manifest)

    api_key, model = load_env_config(args.model)
    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=args.timeout_sec * 1000))

    seen_inputs = {normalize_text(ex["user_input"]) for ex in existing_examples}
    current_count = len(existing_examples)
    print(
        f"Starting faithful generation | model={model} | existing={current_count} | "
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
                        with (RAW_ALIGNED_DIR / batch_filename).open("w", encoding="utf-8") as f:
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
                        save_manifest(manifest)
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

    print(f"Completed! Aligned raw dataset now contains {current_count} examples in {RAW_ALIGNED_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
