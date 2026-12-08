"""Quality validation, deduplication, and diversity inspection for generated prompt datasets."""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
CLEANED_DIR = PROJECT_ROOT / "data" / "cleaned"

META_PREFIX_PATTERNS = (
    r"^here(?:'s| is)\s+(?:an?|the|your)\s+(?:advanced|professional|detailed|improved|expanded)?\s*prompt",
    r"^sure[,!.]?\s+here(?:'s| is)",
    r"^certainly[,!.]?\s+here(?:'s| is)",
    r"^below is\s+(?:an?|the)\s+prompt",
)

REFUSAL_PATTERNS = (
    r"\bas an ai(?:\s+language\s+model)?\b",
    r"\bi cannot fulfill\b",
    r"\bi am unable to\b",
)

STOP_WORDS = frozenset(
    {
        "a", "an", "the", "for", "to", "of", "in", "on", "at", "by", "with",
        "from", "and", "or", "my", "your", "this", "that", "how", "what",
        "why", "when", "is", "are", "be", "do", "make", "create", "write",
        "help", "me", "i", "need", "want", "without", "into", "about",
    }
)


def normalize_text(text: str) -> str:
    """Lowercase alphanumeric normalization for exact duplicate detection."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.lower())).strip()


def tokenize(text: str) -> list[str]:
    """Extract lowercase word tokens."""
    return re.findall(r"[a-z0-9']+", text.lower())


def make_shingles(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    """Build n-gram token shingles; fall back to unigrams if text is shorter than n."""
    if len(tokens) < n:
        return {(t,) for t in tokens}
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def jaccard(a: set[Any], b: set[Any]) -> float:
    """Compute Jaccard similarity between two sets."""
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class ShingleDeduplicator:
    """Fast inverted-index shingle filter for near-duplicate removal."""

    def __init__(self, shingle_size: int, threshold: float, drop_stopwords: bool = False) -> None:
        self.shingle_size = shingle_size
        self.threshold = threshold
        self.drop_stopwords = drop_stopwords
        self.records: list[set[tuple[str, ...]]] = []
        self.index: dict[tuple[str, ...], list[int]] = defaultdict(list)

    def is_near_duplicate(self, text: str) -> bool:
        tokens = tokenize(text)
        if self.drop_stopwords:
            filtered = [t for t in tokens if t not in STOP_WORDS]
            if filtered:
                tokens = filtered
        shingles = make_shingles(tokens, self.shingle_size)
        if not shingles:
            return True

        candidate_hits: Counter[int] = Counter()
        for sh in shingles:
            for doc_id in self.index.get(sh, ()):
                candidate_hits[doc_id] += 1

        # A document can only reach `threshold` Jaccard if it shares enough shingles.
        min_overlap = max(1, int(self.threshold * len(shingles) * 0.5))
        for doc_id, hits in candidate_hits.items():
            if hits < min_overlap:
                continue
            if jaccard(shingles, self.records[doc_id]) >= self.threshold:
                return True

        doc_id = len(self.records)
        self.records.append(shingles)
        for sh in shingles:
            self.index[sh].append(doc_id)
        return False


def validate_single_record(
    record: dict[str, Any],
    min_words: int = 45,
    min_chars: int = 280,
) -> tuple[bool, str | None]:
    """Check structural and quality requirements on one prompt pair."""
    user_input = str(record.get("user_input", "")).strip()
    prompt = str(record.get("professional_prompt", "")).strip()

    if not user_input or not prompt:
        return False, "empty_field"

    in_words = tokenize(user_input)
    out_words = tokenize(prompt)

    if len(in_words) < 2 or len(in_words) > 30 or len(user_input) > 240:
        return False, "input_length_out_of_bounds"

    if len(out_words) < min_words or len(prompt) < min_chars:
        return False, "prompt_too_short"

    if len(prompt) < len(user_input) * 2.2:
        return False, "insufficient_expansion"

    lowered_prompt = prompt.lower()
    for pattern in META_PREFIX_PATTERNS:
        if re.search(pattern, lowered_prompt):
            return False, "meta_commentary_prefix"

    for pattern in REFUSAL_PATTERNS:
        if re.search(pattern, lowered_prompt):
            return False, "refusal_boilerplate"

    return True, None


def load_raw_batches(raw_dir: Path = RAW_DIR) -> tuple[list[dict[str, str]], int]:
    """Load all raw JSONL batches from raw_dir without modifying them."""
    batch_files = sorted(raw_dir.glob("batch_*.jsonl"))
    records: list[dict[str, str]] = []
    for path in batch_files:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    return records, len(batch_files)


def compute_diversity_metrics(records: list[dict[str, str]]) -> dict[str, Any]:
    """Measure structural, opening, and length diversity across cleaned examples."""
    if not records:
        return {}

    in_word_counts = [len(tokenize(r["user_input"])) for r in records]
    out_word_counts = [len(tokenize(r["professional_prompt"])) for r in records]

    opening_bigrams: Counter[str] = Counter()
    has_markdown_headers = 0
    has_bullets_or_numbers = 0
    pure_prose = 0

    for r in records:
        prompt = r["professional_prompt"]
        tokens = tokenize(prompt)
        if len(tokens) >= 2:
            opening_bigrams[" ".join(tokens[:2])] += 1

        uses_headers = bool(re.search(r"(?m)^#{1,4}\s+", prompt))
        uses_lists = bool(re.search(r"(?m)^(?:\s*[-*]|\s*\d+\.)\s+", prompt))
        if uses_headers:
            has_markdown_headers += 1
        if uses_lists:
            has_bullets_or_numbers += 1
        if not uses_headers and not uses_lists:
            pure_prose += 1

    n = len(records)
    return {
        "input_words": {
            "min": min(in_word_counts),
            "median": statistics.median(in_word_counts),
            "max": max(in_word_counts),
        },
        "prompt_words": {
            "min": min(out_word_counts),
            "median": statistics.median(out_word_counts),
            "mean": round(statistics.mean(out_word_counts), 1),
            "max": max(out_word_counts),
        },
        "formatting_mix": {
            "with_markdown_headers_pct": round(100.0 * has_markdown_headers / n, 1),
            "with_lists_pct": round(100.0 * has_bullets_or_numbers / n, 1),
            "pure_prose_pct": round(100.0 * pure_prose / n, 1),
        },
        "top_opening_bigrams": [
            {"phrase": k, "count": v, "pct": round(100.0 * v / n, 1)}
            for k, v in opening_bigrams.most_common(10)
        ],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate, deduplicate, and inspect raw Gemini-generated prompt pairs."
    )
    parser.add_argument(
        "--sample-count",
        type=int,
        default=10,
        help="Number of random cleaned examples to print for qualitative inspection.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sample inspection.",
    )
    parser.add_argument(
        "--input-sim-threshold",
        type=float,
        default=0.60,
        help="Content-word Jaccard threshold for removing near-duplicate user inputs (default: 0.60).",
    )
    parser.add_argument(
        "--prompt-sim-threshold",
        type=float,
        default=0.50,
        help="4-gram Jaccard threshold for removing near-duplicate prompts (default: 0.50).",
    )
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--cleaned-dir", type=Path, default=CLEANED_DIR)
    parser.add_argument("--cleaned-filename", type=str, default="cleaned_dataset.jsonl")
    parser.add_argument("--report-filename", type=str, default="quality_report.json")
    parser.add_argument("--min-words", type=int, default=45)
    parser.add_argument("--min-chars", type=int, default=280)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.cleaned_dir.mkdir(parents=True, exist_ok=True)

    raw_records, batch_count = load_raw_batches(args.raw_dir)
    if not raw_records:
        print(f"No raw batch files found in {args.raw_dir}. Run generate_dataset.py first.")
        return 1

    rejection_counts: Counter[str] = Counter()
    seen_exact_inputs: set[str] = set()
    seen_exact_prompts: set[str] = set()
    input_dedup = ShingleDeduplicator(
        shingle_size=1, threshold=args.input_sim_threshold, drop_stopwords=True
    )
    prompt_dedup = ShingleDeduplicator(shingle_size=4, threshold=args.prompt_sim_threshold)

    cleaned: list[dict[str, str]] = []
    for rec in raw_records:
        ok, reason = validate_single_record(rec, min_words=args.min_words, min_chars=args.min_chars)
        if not ok:
            rejection_counts[reason or "invalid"] += 1
            continue

        user_input = rec["user_input"].strip()
        prompt = rec["professional_prompt"].strip()
        norm_in = normalize_text(user_input)
        norm_out = normalize_text(prompt)

        if norm_in in seen_exact_inputs or norm_out in seen_exact_prompts:
            rejection_counts["exact_duplicate"] += 1
            continue

        if input_dedup.is_near_duplicate(user_input):
            rejection_counts["near_duplicate_input"] += 1
            continue

        if prompt_dedup.is_near_duplicate(prompt):
            rejection_counts["near_duplicate_prompt"] += 1
            continue

        seen_exact_inputs.add(norm_in)
        seen_exact_prompts.add(norm_out)
        cleaned.append(
            {
                "user_input": user_input,
                "professional_prompt": prompt,
            }
        )

    cleaned_path = args.cleaned_dir / args.cleaned_filename
    with cleaned_path.open("w", encoding="utf-8") as f:
        for item in cleaned:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    diversity = compute_diversity_metrics(cleaned)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "raw_batch_files": batch_count,
        "raw_total": len(raw_records),
        "cleaned_total": len(cleaned),
        "retained_pct": round(100.0 * len(cleaned) / len(raw_records), 2),
        "rejections": dict(rejection_counts),
        "diversity_metrics": diversity,
    }

    report_path = args.cleaned_dir / args.report_filename
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("=== Dataset Quality Report ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))

    if args.sample_count > 0 and cleaned:
        rng = random.Random(args.seed)
        samples = rng.sample(cleaned, min(args.sample_count, len(cleaned)))
        print(f"\n=== Sample Inspection ({len(samples)} examples) ===")
        for idx, ex in enumerate(samples, start=1):
            print(f"\n--- Sample {idx} ---")
            print(f"USER INPUT: {ex['user_input']}")
            print(f"PROFESSIONAL PROMPT:\n{ex['professional_prompt']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
