"""Basic analysis utilities for SAMSum QA-guided summarization outputs."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from statistics import mean
from typing import Any

from utils import clean_text


DEFAULT_RESULTS_FILE = Path("outputs/samsum_results.jsonl")
NOT_DETECTED = {"", "not detected", "none", "n/a", "unknown"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze baseline vs QA-guided SAMSum results")
    parser.add_argument("--input-file", type=Path, default=DEFAULT_RESULTS_FILE, help="JSONL results file")
    args = parser.parse_args()

    records = load_jsonl(args.input_file)
    if not records:
        raise SystemExit(f"No records found in {args.input_file}")

    metrics = analyze_records(records)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number}: {exc}") from exc
    return records


def analyze_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    baseline_lengths = [_word_count(record.get("baseline_summary", "")) for record in records]
    guided_lengths = [_word_count(record.get("guided_summary", "")) for record in records]
    reference_lengths = [_word_count(record.get("reference_summary", "")) for record in records]

    baseline_rouge = _rouge_scores(records, "baseline_summary")
    guided_rouge = _rouge_scores(records, "guided_summary")
    empty_answers = [_empty_answer_count(record.get("qa_context", {})) for record in records]
    qa_coverage = [_qa_coverage(record.get("qa_context", {})) for record in records]

    return {
        "num_records": len(records),
        "avg_reference_length": _safe_mean(reference_lengths),
        "avg_baseline_length": _safe_mean(baseline_lengths),
        "avg_guided_length": _safe_mean(guided_lengths),
        "avg_guided_minus_baseline_length": _safe_mean(
            [guided - baseline for guided, baseline in zip(guided_lengths, baseline_lengths)]
        ),
        "avg_empty_qa_answers": _safe_mean(empty_answers),
        "avg_qa_coverage": _safe_mean(qa_coverage),
        "baseline_rouge1": baseline_rouge,
        "guided_rouge1": guided_rouge,
        "guided_minus_baseline_rouge1_f1": round(
            guided_rouge["f1"] - baseline_rouge["f1"],
            4,
        ),
    }


def _rouge_scores(records: list[dict[str, Any]], summary_key: str) -> dict[str, float]:
    scores = [
        _rouge1(record.get(reference_key, ""), record.get(summary_key, ""))
        for record in records
        for reference_key in ["reference_summary"]
        if clean_text(str(record.get(reference_key, ""))) and clean_text(str(record.get(summary_key, "")))
    ]
    if not scores:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    return {
        "precision": _safe_mean([score["precision"] for score in scores]),
        "recall": _safe_mean([score["recall"] for score in scores]),
        "f1": _safe_mean([score["f1"] for score in scores]),
    }


def _rouge1(reference: Any, candidate: Any) -> dict[str, float]:
    reference_tokens = _tokens(reference)
    candidate_tokens = _tokens(candidate)
    if not reference_tokens or not candidate_tokens:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    reference_counts = _counts(reference_tokens)
    candidate_counts = _counts(candidate_tokens)
    overlap = sum(min(reference_counts.get(token, 0), candidate_counts.get(token, 0)) for token in candidate_counts)
    precision = overlap / len(candidate_tokens)
    recall = overlap / len(reference_tokens)
    f1 = 0.0 if precision + recall == 0 else (2 * precision * recall) / (precision + recall)
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def _empty_answer_count(qa_context: Any) -> int:
    if not isinstance(qa_context, dict):
        return 0
    return sum(1 for answer in qa_context.values() if clean_text(str(answer)).lower() in NOT_DETECTED)


def _qa_coverage(qa_context: Any) -> float:
    if not isinstance(qa_context, dict) or not qa_context:
        return 0.0
    answered = len(qa_context) - _empty_answer_count(qa_context)
    return round(answered / len(qa_context), 4)


def _word_count(value: Any) -> int:
    return len(_tokens(value))


def _tokens(value: Any) -> list[str]:
    return re.findall(r"[A-Za-z0-9']+", clean_text(str(value)).lower())


def _counts(tokens: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for token in tokens:
        counts[token] = counts.get(token, 0) + 1
    return counts


def _safe_mean(values: list[int | float]) -> float:
    return round(float(mean(values)), 4) if values else 0.0


if __name__ == "__main__":
    main()
