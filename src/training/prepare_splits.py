"""Create reproducible train / validation / held-out test splits from cleaned_dataset.jsonl."""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLEANED_PATH = PROJECT_ROOT / "data" / "cleaned" / "cleaned_dataset.jsonl"
SPLITS_DIR = PROJECT_ROOT / "data" / "cleaned" / "splits"


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.lower())).strip()


def write_jsonl(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split cleaned dataset into train/val/test_holdout.")
    parser.add_argument("--input-path", type=Path, default=CLEANED_PATH)
    parser.add_argument("--splits-dir", type=Path, default=SPLITS_DIR)
    parser.add_argument("--val-count", type=int, default=250, help="Validation split size (default: 250).")
    parser.add_argument("--test-count", type=int, default=250, help="Held-out test split size (default: 250).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for shuffling (default: 42).")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.input_path.exists():
        raise FileNotFoundError(f"Missing cleaned dataset: {args.input_path}")

    with args.input_path.open("r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    rng = random.Random(args.seed)
    rng.shuffle(records)

    total = len(records)
    if args.val_count + args.test_count >= total:
        raise ValueError("val_count + test_count must be smaller than total dataset size.")

    test_rows = records[: args.test_count]
    val_rows = records[args.test_count : args.test_count + args.val_count]
    train_rows = records[args.test_count + args.val_count :]

    # Verify zero normalized input leakage across splits.
    train_norm = {normalize_text(r["user_input"]) for r in train_rows}
    val_norm = {normalize_text(r["user_input"]) for r in val_rows}
    test_norm = {normalize_text(r["user_input"]) for r in test_rows}
    assert not (train_norm & val_norm), "Overlap between train and val!"
    assert not (train_norm & test_norm), "Overlap between train and test_holdout!"
    assert not (val_norm & test_norm), "Overlap between val and test_holdout!"

    args.splits_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.splits_dir / "train.jsonl", train_rows)
    write_jsonl(args.splits_dir / "val.jsonl", val_rows)
    write_jsonl(args.splits_dir / "test_holdout.jsonl", test_rows)

    summary = {
        "total": total,
        "train": len(train_rows),
        "val": len(val_rows),
        "test_holdout": len(test_rows),
        "seed": args.seed,
    }
    with (args.splits_dir / "split_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Created leak-free dataset splits:", json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
