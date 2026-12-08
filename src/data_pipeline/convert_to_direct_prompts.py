"""Convert cleaned_structured.jsonl into direct copy-paste structured prompts (no meta-wrappers or Expected output)."""

from __future__ import annotations

import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_PATH = PROJECT_ROOT / "data" / "cleaned" / "cleaned_structured.jsonl"
DST_PATH = PROJECT_ROOT / "data" / "cleaned" / "cleaned_direct_structured.jsonl"
CACHE_PATH = PROJECT_ROOT / "data" / "cleaned" / "converted_pattern_a_cache.jsonl"

FORBIDDEN_PHRASES = (
    "act as an expert professional prompt engineer",
    "generate a detailed and effective prompt",
    "generate a detailed effective prompt",
    "the prompt should instruct",
    "expected output:",
)


class ConvertedItem(BaseModel):
    idx: int
    direct_prompt: str


class ConvertedBatch(BaseModel):
    items: list[ConvertedItem]


REWRITE_SYSTEM = """Convert each meta-prompt into a direct, copy-paste-ready structured AI prompt.

Rules:
1. Remove meta-prompt framing completely:
   - Remove "Act as an expert professional prompt engineer. Generate a detailed and effective prompt for the following request:"
   - Remove "The prompt should instruct the AI to:"
   - Remove "Expected output: ..." at the end.
2. Convert directly into an actionable prompt addressed to the AI:
   - Start with the domain role from the first bullet (e.g., "Act as a professional workplace communication assistant.") followed by the clear preserved objective (e.g., "Write an email to my manager...").
   - Follow with a clean header like "Requirements:" or "Instructions:" or "The response should cover:" and the bullet list rewritten in direct imperative form (e.g., "Adopt the role..." removed; "Instruct the AI not to invent..." -> "Do not invent..."; "Ensure the email..." -> "Ensure the email...").
3. Preserve ALL `[placeholders]`, fidelity constraints, and task-specific detail. Do NOT invent any new facts or shorten the substantive instructions."""


def strip_expected_output(text: str) -> str:
    """Remove trailing Expected output line/paragraph cleanly."""
    cleaned = re.sub(r"\n+Expected output:[\s\S]*$", "", text.strip(), flags=re.IGNORECASE).strip()
    return cleaned


def convert_batch(client: genai.Client, batch: list[tuple[int, str, str]]) -> dict[int, str]:
    payload = [
        {"idx": idx, "user_input": ui, "meta_prompt": pr}
        for idx, ui, pr in batch
    ]
    prompt = (
        "Convert each item in this JSON array into a direct, copy-paste-ready structured prompt "
        "following the system rules:\n\n" + json.dumps(payload, ensure_ascii=False)
    )
    delay = 2.0
    for attempt in range(1, 7):
        model_name = "gemini-3.1-flash-lite" if attempt % 2 == 1 else "gemini-3.5-flash-lite"
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=REWRITE_SYSTEM,
                    temperature=0.2,
                    response_mime_type="application/json",
                    response_schema=ConvertedBatch,
                ),
            )
            parsed = resp.parsed or ConvertedBatch.model_validate(json.loads(resp.text))
            return {it.idx: strip_expected_output(it.direct_prompt) for it in parsed.items}
        except Exception as exc:  # noqa: BLE001
            if attempt == 6:
                raise
            print(f"  [warn] retry {attempt}/6 ({model_name}): {exc}", file=sys.stderr)
            time.sleep(delay)
            delay = min(delay * 1.8, 30.0)
    return {}


def has_forbidden(text: str) -> bool:
    low = text.lower()
    return any(p in low for p in FORBIDDEN_PHRASES)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=90_000))

    rows = [json.loads(l) for l in SRC_PATH.open("r", encoding="utf-8") if l.strip()]

    # Load any already-converted cache
    cached: dict[int, str] = {}
    if CACHE_PATH.exists():
        for line in CACHE_PATH.open("r", encoding="utf-8"):
            if line.strip():
                rec = json.loads(line)
                cached[int(rec["idx"])] = rec["direct_prompt"]

    pattern_a_todo: list[tuple[int, str, str]] = []
    direct_results: dict[int, str] = {}

    for idx, r in enumerate(rows):
        pr = r["professional_prompt"].strip()
        if "the prompt should instruct" in pr.lower() or "generate a detailed and effective prompt" in pr.lower():
            if idx in cached and not has_forbidden(cached[idx]):
                direct_results[idx] = cached[idx]
            else:
                pattern_a_todo.append((idx, r["user_input"], pr))
        else:
            cleaned_b = strip_expected_output(pr)
            if not has_forbidden(cleaned_b):
                direct_results[idx] = cleaned_b

    print(f"Total={len(rows)} | Pattern B clean={len(direct_results)} | Pattern A to convert={len(pattern_a_todo)}")

    batches = [pattern_a_todo[i : i + 20] for i in range(0, len(pattern_a_todo), 20)]
    for done_i, b in enumerate(batches, 1):
        try:
            res = convert_batch(client, b)
            with CACHE_PATH.open("a", encoding="utf-8") as cf:
                for k, v in res.items():
                    if not has_forbidden(v) and len(v.split()) >= 45:
                        direct_results[k] = v
                        cf.write(json.dumps({"idx": k, "direct_prompt": v}, ensure_ascii=False) + "\n")
            print(f"  Converted batch {done_i}/{len(batches)} | clean total={len(direct_results)}")
        except Exception as exc:  # noqa: BLE001
            print(f"  [error] batch {done_i} skipped: {exc}", file=sys.stderr)
        time.sleep(4.2)

    final_rows = []
    for idx, r in enumerate(rows):
        dp = direct_results.get(idx, "")
        if dp and not has_forbidden(dp) and len(dp.split()) >= 45:
            final_rows.append({"user_input": r["user_input"], "professional_prompt": dp})

    with DST_PATH.open("w", encoding="utf-8") as f:
        for r in final_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Saved {len(final_rows)} direct structured examples to {DST_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
