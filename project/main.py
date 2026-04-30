"""Run the QA-guided dialogue summarization experiment on SAMSum."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

from context_builder import build_context
from qa_decomposition import generate_structured_info
from saliency import extract_salient_sentences
from summarizer import summarize_baseline, summarize_with_context
from utils import clean_text


DEFAULT_DATASET_NAME = "knkarthick/samsum"
DEFAULT_OUTPUT_FILE = Path("outputs/samsum_results.jsonl")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run QA-style preprocessing + PEGASUS over SAMSum")
    parser.add_argument("--dataset-name", default=DEFAULT_DATASET_NAME, help="HuggingFace dataset name")
    parser.add_argument("--split", default="test", help="Dataset split to run: train, validation/val, or test")
    parser.add_argument("--limit", type=int, default=None, help="Optional maximum number of examples to process")
    parser.add_argument("--sample-index", type=int, default=0, help="Start index in the selected split")
    parser.add_argument("--output-file", type=Path, default=DEFAULT_OUTPUT_FILE, help="JSONL output path")
    parser.add_argument("--saliency-method", default="lexrank", choices=["lexrank", "tfidf"], help="Saliency method")
    parser.add_argument("--progress-every", type=int, default=50, help="Print status every N samples")
    parser.add_argument(
        "--skip-summarization",
        action="store_true",
        help="Run preprocessing and logging only, without loading PEGASUS",
    )
    args = parser.parse_args()

    dataset = _load_dataset_split(args.dataset_name, args.split)
    examples = _slice_dataset(dataset, start=args.sample_index, limit=args.limit)
    total = len(examples)
    if total == 0:
        raise RuntimeError("No examples selected. Check --split, --sample-index, and --limit.")

    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    print(f"Running {total} SAMSum examples from split '{args.split}'.")
    print(f"Writing JSONL results to {args.output_file}")

    processed = 0
    with args.output_file.open("w", encoding="utf-8") as file:
        for processed, example in enumerate(_progress(examples, total=total), start=1):
            result = run_pipeline(
                example=example,
                saliency_method=args.saliency_method,
                skip_summarization=args.skip_summarization,
            )
            file.write(json.dumps(result, ensure_ascii=False) + "\n")
            file.flush()

            if args.progress_every > 0 and processed % args.progress_every == 0:
                print(f"Processed {processed}/{total} examples")

    print(f"Completed {processed}/{total} examples.")


def run_pipeline(example: dict[str, Any], saliency_method: str, skip_summarization: bool = False) -> dict[str, Any]:
    """Run the full preprocessing and summarization pipeline for one example."""
    dialogue = clean_text(str(example.get("dialogue", "")))
    reference = clean_text(str(example.get("summary", "")))

    salient_sentences = extract_salient_sentences(dialogue, method=saliency_method)
    qa_info = generate_structured_info(dialogue)
    structured_context = build_context(salient_sentences, qa_info)

    result: dict[str, Any] = {
        "id": example.get("id", ""),
        "dialogue": dialogue,
        "reference_summary": reference,
        "salient_sentences": salient_sentences,
        "qa_context": qa_info,
        "structured_context": structured_context,
        "baseline_summary": "",
        "guided_summary": "",
    }

    if skip_summarization:
        result["baseline_summary"] = "Skipped by --skip-summarization"
        result["guided_summary"] = "Skipped by --skip-summarization"
        return result

    try:
        result["baseline_summary"] = summarize_baseline(dialogue)
        result["guided_summary"] = summarize_with_context(dialogue, structured_context)
    except RuntimeError as exc:
        result["summarization_error"] = str(exc)
        result["baseline_summary"] = ""
        result["guided_summary"] = ""

    return result


def _load_dataset_split(dataset_name: str, split: str):
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "The SAMSum dataset runner requires the 'datasets' package. "
            "Install dependencies with: python -m pip install -r requirements.txt"
        ) from exc

    split_aliases = [split]
    if split == "validation":
        split_aliases.append("val")
    elif split == "val":
        split_aliases.append("validation")

    dataset = load_dataset(dataset_name)
    for split_name in split_aliases:
        if split_name in dataset:
            return dataset[split_name]
    raise RuntimeError(f"Dataset '{dataset_name}' does not contain split '{split}'. Available: {list(dataset)}")


def _slice_dataset(dataset: Any, start: int, limit: int | None):
    if start < 0:
        raise ValueError("--sample-index must be >= 0")
    if limit is not None and limit <= 0:
        raise ValueError("--limit must be >= 1 when provided")
    if start >= len(dataset):
        raise IndexError(f"--sample-index {start} is outside the split with {len(dataset)} rows")

    end = len(dataset) if limit is None else min(start + limit, len(dataset))
    return dataset.select(range(start, end))


def _progress(examples: Iterable[dict[str, Any]], total: int):
    try:
        from tqdm import tqdm
    except ImportError as exc:
        raise RuntimeError(
            "Progress tracking requires the 'tqdm' package. "
            "Install dependencies with: python -m pip install -r requirements.txt"
        ) from exc

    return tqdm(examples, total=total, desc="SAMSum", unit="sample")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, IndexError) as exc:
        raise SystemExit(f"Error: {exc}") from exc
