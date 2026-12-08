"""Resumable Gemini API dataset generator for minimal-input -> professional-prompt pairs."""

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
RAW_DIR = PROJECT_ROOT / "data" / "raw"
MANIFEST_PATH = RAW_DIR / "manifest.json"
DEFAULT_MODEL = "gemini-3.5-flash-lite"


class PromptPair(BaseModel):
    """Single training pair mapping a minimal user input to a professional prompt."""

    user_input: str = Field(
        description="Realistic minimal user input (2-18 words: ultra-short fragment, shorthand, casual phrase, or brief question)."
    )
    professional_prompt: str = Field(
        description="Advanced, practitioner-grade prompt tailored organically to that specific user_input."
    )


class BatchResponse(BaseModel):
    """Structured batch returned by Gemini."""

    examples: list[PromptPair]


SYSTEM_INSTRUCTION = """You curate elite training pairs for an AI model that turns minimal user inputs into advanced, practitioner-grade prompts.

Core principles:
1. Realistic minimal user inputs (natural length & style mix):
   - Mix ultra-short 2-5 word fragments and domain shorthand with 6-16 word casual requests, half-formed ideas, and brief practical questions.
   - Reflect real people across everyday life, workplace roles, software/AI engineering, creative arts, sciences, trades, business, education, and niche hobbies.
2. Extraordinary prompt quality & substance:
   - Infer the user's true underlying goal, audience, practical context, subtle edge cases, and professional quality bar.
   - Supply concrete methodology, domain-accurate criteria, failure modes to avoid, relevant constraints, and clear output expectations.
   - Aim for thorough, substantive prompts (typically 95-240 words when depth helps, or crisp 70-110 words for tight focused tasks)—never shallow generic summaries.
   - Write each prompt so it can be pasted straight into an AI system as-is (zero meta-commentary like "Here is your prompt:").
3. Radical structural and stylistic diversity (CRITICAL):
   - NEVER reuse a fixed template or identical headings across examples.
   - Do NOT start most prompts with "[Verb] a ..." or "Act as an expert...". Vary openings organically: context-first framing, conditional setup, diagnostic criteria, editorial brief, technical contract, direct imperative, or practitioner perspective.
   - Vary formatting naturally across each batch: combine multi-paragraph prose (using \\n\\n), crisp numbered specs, concise bulleted criteria, and tight single-paragraph directives—never repeat the same layout consecutively.
   - Only include bracketed placeholders when the downstream task genuinely requires user-provided material.
4. Broad, unscripted originality:
   - Ensure every example in a batch tackles a completely distinct real-world task, setting, and problem."""


# Open-ended lateral sparks (no quotas; combined randomly per call so concurrent workers diverge).
CONTEXT_SCALES = (
    "an individual solving a personal or household challenge",
    "a freelancer or solo creator working on client deliverables",
    "a software engineer, data practitioner, or AI builder debugging or architecting",
    "a small business owner, marketer, or operations manager",
    "a teacher, student, or independent researcher",
    "a filmmaker, musician, writer, or visual designer",
    "a skilled tradesperson, technician, clinician, or field specialist",
    "an analyst, strategist, or product builder making high-stakes decisions",
)

FORMAT_EMPHASES = (
    "favor multi-paragraph prose briefs separated by blank lines alongside crisp technical specifications",
    "blend compact surgical directives with structured checklists or numbered evaluation criteria",
    "emphasize context-first and conditional framing rather than imperative verb openings",
    "mix creative/sensory production briefs with analytical rubrics and edge-case diagnostic workflows",
)

EXPLORATION_ANGLES = (
    "debugging, troubleshooting, or rescuing something that went wrong",
    "planning, designing, or creating something original from scratch",
    "analyzing data, auditing quality, or comparing complex trade-offs",
    "persuading, communicating, negotiating, or teaching clearly",
    "optimizing performance, automating workflows, or reducing cost and friction",
    "preparing for an unfamiliar high-stakes event, interview, launch, or decision",
)

LATERAL_SPARKS = (
    "podcast editing", "hydroponic gardening", "CNC machining", "wedding photography",
    "SaaS onboarding", "screenplay pacing", "home espresso dialing", "GraphQL caching",
    "tax audit prep", "orchestral brass arranging", "retail inventory shrinkage", "marathon tapering",
    "embedded firmware", "ceramic glaze chemistry", "grant proposal writing", "board game mechanics",
    "real estate staging", "CI/CD pipeline security", "parenting toddler sleep", "sailing weather routing",
    "documentary storytelling", "bakery costing", "Kubernetes networking", "watercolor wash control",
    "freelance pricing", "speech therapy drills", "solar microgrid sizing", "film color grading",
    "newsletter growth", "dog separation anxiety", "medical billing disputes", "woodworking joinery",
    "shader programming", "language immersion", "event crisis logistics", "sports biomechanics",
    "supply chain resilience", "voice acting direction", "resume ATS optimization", "soil composting",
    "indie game marketing", "contract redlining", "acoustic room treatment", "study flashcard design",
    "travel itinerary pacing", "data privacy compliance", "synthesizer patch design", "restaurant menu engineering",
    "public speaking anxiety", "bicycle wheel truing", "API rate limiting", "fiction worldbuilding",
    "nonprofit fundraising", "home energy auditing", "3D printing tolerances", "ux usability testing",
    "financial modeling", "emergency preparedness", "podcast guest outreach", "leathercraft stitching",
    "LLM evaluation", "classroom differentiation", "ecommerce conversion", "portrait lighting",
    "retirement withdrawal", "docker container hardening", "short film budgeting", "meal prep macros",
    "vinyl mastering", "technical documentation", "negotiating medical bills", "urban sketching",
    "telemetry alerting", "habit formation", "typography pairing", "aquarium nitrogen cycle",
    "sales objection handling", "memory optimization", "poetry meter", "drone mapping",
    "customer churn analysis", "career transition", "vintage watch repair", "accessibility auditing",
    "chess endgame study", "packaging structural design", "live stream production", "conflict mediation",
    "warehouse slotting", "song lyric revision", "cloud cost attribution", "first aid readiness",
)


def normalize_text(text: str) -> str:
    """Normalize text for exact/near-exact duplicate checking."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.lower())).strip()


def load_env_config(cli_model: str | None) -> tuple[str, str]:
    """Load API key and model name from .env without hardcoding secrets."""
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise RuntimeError(
            "GEMINI_API_KEY is missing or unset. Copy .env.example to .env and add your real Gemini API key."
        )
    model = (cli_model or os.getenv("GEMINI_MODEL") or DEFAULT_MODEL).strip()
    return api_key, model


def load_manifest() -> dict[str, Any]:
    """Load or initialize the batch tracking manifest."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if MANIFEST_PATH.exists():
        with MANIFEST_PATH.open("r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "batches": [],
        "total_raw_examples": 0,
    }


def save_manifest(manifest: dict[str, Any]) -> None:
    """Persist batch tracking manifest atomically."""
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
    """Read all previously saved raw batches referenced by manifest or disk."""
    existing: list[dict[str, str]] = []
    disk_files = sorted(RAW_DIR.glob("batch_*.jsonl"))
    disk_names = {p.name for p in disk_files}

    # Prune stale manifest entries if a batch file was manually cleaned up.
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
    """Construct a uniquely seeded batch prompt so concurrent workers never collide."""
    call_rng = random.Random(base_seed * 10007 + call_seq * 7919)
    scales = call_rng.sample(CONTEXT_SCALES, 3)
    angles = call_rng.sample(EXPLORATION_ANGLES, 2)
    sparks = call_rng.sample(LATERAL_SPARKS, 6)
    format_note = call_rng.choice(FORMAT_EMPHASES)
    nonce = call_rng.randint(100000, 999999)

    return (
        f"Batch #{call_seq} (exploration seed {nonce}): Generate {batch_size} fresh, completely distinct "
        "input-to-professional-prompt pairs.\n"
        f"- Draw from varied real-world situations across {scales[0]}; {scales[1]}; and {scales[2]} "
        f"(plus any other unexpected everyday or specialized contexts that come to mind).\n"
        f"- Blend problems involving {angles[0]} and {angles[1]}.\n"
        f"- Use these lateral starting inspirations to venture into fresh territory (invent new variations/adjacent fields rather than repeating literally): {', '.join(sparks)}.\n"
        f"- Stylistically, {format_note}.\n"
        "- Include at least 4 ultra-short 2-5 word user inputs alongside 6-16 word inputs, "
        "and ensure no two examples in this batch share a topic, domain, or opening phrasing."
    )


def generate_batch_with_retry(
    client: genai.Client,
    model: str,
    prompt: str,
    temperature: float,
    max_retries: int,
    thinking_budget: int | None,
) -> list[dict[str, str]]:
    """Call Gemini API with exponential backoff and return parsed prompt pairs."""
    delay = 2.0
    config_kwargs: dict[str, Any] = {
        "system_instruction": SYSTEM_INSTRUCTION,
        "temperature": temperature,
        "response_mime_type": "application/json",
        "response_schema": BatchResponse,
    }
    if thinking_budget is not None:
        config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=thinking_budget)

    for attempt in range(1, max_retries + 1):
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(**config_kwargs),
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
        except Exception as exc:  # noqa: BLE001 - retry transient API/network failures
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
            jitter = random.uniform(0.0, 1.5)
            wait_s = min(delay + jitter, 60.0)
            print(
                f"  [warn] Attempt {attempt}/{max_retries} failed ({exc}). Retrying in {wait_s:.1f}s...",
                file=sys.stderr,
            )
            time.sleep(wait_s)
            delay *= 2.0
    return []


def list_available_models(client: genai.Client) -> None:
    """Print available Gemini models that support content generation."""
    print("Available Gemini models:")
    for model in client.models.list():
        actions = getattr(model, "supported_actions", None) or []
        if not actions or "generateContent" in actions:
            print(f"  - {model.name}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate training pairs via Gemini API in tracked, resumable batches."
    )
    parser.add_argument(
        "--target-count",
        type=int,
        default=100,
        help="Total cumulative raw examples to reach (e.g. 100 for pilot, 5400 for full dataset).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=15,
        help="Number of examples to request per Gemini API call (default: 15).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of concurrent batch generation workers (default: 4).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override GEMINI_MODEL from .env (default: gemini-3.5-flash-lite).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature for generation diversity (default: 1.0).",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.2,
        help="Seconds to pause between worker dispatch cycles (default: 0.2).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=5,
        help="Maximum retries per failed batch call (default: 5).",
    )
    parser.add_argument(
        "--thinking-budget",
        type=int,
        default=-1,
        help="Thinking token budget for Gemini models (use -1 to omit thinking_config; default: -1).",
    )
    parser.add_argument(
        "--timeout-sec",
        type=int,
        default=120,
        help="HTTP request timeout in seconds per API call (default: 120).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed for exploration angles.",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List Gemini models available to your API key and exit.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the next batch prompt and exit without calling the Gemini API.",
    )
    return parser.parse_args()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True)

    args = parse_args()

    manifest = load_manifest()
    existing_examples, next_batch_id = load_existing_examples(manifest)
    save_manifest(manifest)

    if args.dry_run:
        prompt = build_batch_prompt(args.batch_size, next_batch_id, args.seed)
        print(f"[dry-run] Existing raw examples: {len(existing_examples)}")
        print(f"[dry-run] Next batch ID: {next_batch_id}")
        print(f"[dry-run] Prompt preview:\n{prompt}")
        return 0

    try:
        api_key, model = load_env_config(args.model)
    except RuntimeError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=args.timeout_sec * 1000),
    )

    if args.list_models:
        list_available_models(client)
        return 0

    seen_inputs = {normalize_text(ex["user_input"]) for ex in existing_examples}
    current_count = len(existing_examples)

    print(
        f"Starting generation | model={model} | existing={current_count} | "
        f"target={args.target_count} | batch_size={args.batch_size} | workers={args.workers}"
    )

    if current_count >= args.target_count:
        print("Target count already reached. Nothing new to generate.")
        return 0

    thinking_budget = None if args.thinking_budget < 0 else args.thinking_budget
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
            thinking_budget=thinking_budget,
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
            fut = executor.submit(run_one_call, req_size, prompt_text)
            in_flight.add(fut)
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
                        print(
                            f"  [warn] Call yielded 0 novel pairs (skipped {skipped_dups} duplicates, {elapsed:.1f}s)"
                        )
                    else:
                        batch_id = next_batch_id
                        next_batch_id += 1
                        batch_filename = f"batch_{batch_id:04d}.jsonl"
                        batch_path = RAW_DIR / batch_filename
                        with batch_path.open("w", encoding="utf-8") as f:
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

    print(f"Completed! Raw dataset now contains {current_count} examples in {RAW_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
