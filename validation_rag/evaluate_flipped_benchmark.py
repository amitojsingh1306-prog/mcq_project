from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

try:
    from .batch_validate import REPORTS_DIR, batch_validate
    from .ingest_mcqs import ingest_mcqs
    from .validate_mcq import normalize_answer_choice
except ImportError:  # Allows: python validation_rag/evaluate_flipped_benchmark.py
    from batch_validate import REPORTS_DIR, batch_validate
    from ingest_mcqs import ingest_mcqs
    from validate_mcq import normalize_answer_choice


CHOICES = ["A", "B", "C", "D"]


def _flip_answer(answer: Any) -> str:
    normalized = normalize_answer_choice(answer)
    if normalized not in CHOICES:
        return "A"
    return CHOICES[(CHOICES.index(normalized) + 1) % len(CHOICES)]


def _write_normalized_csv(mcqs: list[dict[str, Any]], path: Path, *, flip: bool) -> None:
    fieldnames = [
        "question_id",
        "question_text",
        "option_a",
        "option_b",
        "option_c",
        "option_d",
        "marked_answer",
        "explanation",
        "validation_batch_id",
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for mcq in mcqs:
            options = mcq.get("options", {})
            marked_answer = mcq.get("marked_answer")
            writer.writerow(
                {
                    "question_id": mcq.get("question_id", mcq.get("mcq_id")),
                    "question_text": mcq.get("question"),
                    "option_a": options.get("A", ""),
                    "option_b": options.get("B", ""),
                    "option_c": options.get("C", ""),
                    "option_d": options.get("D", ""),
                    "marked_answer": _flip_answer(marked_answer) if flip else marked_answer,
                    "explanation": mcq.get("explanation", ""),
                    "validation_batch_id": mcq.get("validation_batch_id", ""),
                }
            )


def _load_latest_results() -> list[dict[str, Any]]:
    payload = json.loads((REPORTS_DIR / "results.json").read_text(encoding="utf-8"))
    return payload.get("results", [])


def _copy_report_outputs(destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for name in (
        "results.csv",
        "results.json",
        "results.jsonl",
        "summary.md",
        "uncertain_diagnostics.csv",
        "uncertain_diagnostics.json",
    ):
        source = REPORTS_DIR / name
        if source.exists():
            shutil.copy2(source, destination / name)


def _verdict_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    return dict(Counter(str(row.get("verdict", "MEDICAL_UNCERTAIN")).upper() for row in rows))


def _metrics(original_rows: list[dict[str, Any]], flipped_rows: list[dict[str, Any]]) -> dict[str, Any]:
    original_counts = _verdict_counts(original_rows)
    flipped_counts = _verdict_counts(flipped_rows)

    false_incorrect = original_counts.get("INCORRECT", 0)
    true_incorrect = flipped_counts.get("INCORRECT", 0)
    false_correct = flipped_counts.get("CORRECT", 0)
    uncertain = original_counts.get("MEDICAL_UNCERTAIN", 0) + flipped_counts.get("MEDICAL_UNCERTAIN", 0)

    precision_denominator = true_incorrect + false_incorrect
    recall_denominator = len(flipped_rows)
    precision = true_incorrect / precision_denominator if precision_denominator else 0.0
    recall = true_incorrect / recall_denominator if recall_denominator else 0.0

    return {
        "original_counts": original_counts,
        "flipped_counts": flipped_counts,
        "confusion_matrix": {
            "expected_correct_key": {
                "CORRECT": original_counts.get("CORRECT", 0),
                "INCORRECT": original_counts.get("INCORRECT", 0),
                "MEDICAL_UNCERTAIN": original_counts.get("MEDICAL_UNCERTAIN", 0),
                "VALIDATION_FAILED": original_counts.get("VALIDATION_FAILED", 0),
            },
            "expected_wrong_key": {
                "CORRECT": flipped_counts.get("CORRECT", 0),
                "INCORRECT": flipped_counts.get("INCORRECT", 0),
                "MEDICAL_UNCERTAIN": flipped_counts.get("MEDICAL_UNCERTAIN", 0),
                "VALIDATION_FAILED": flipped_counts.get("VALIDATION_FAILED", 0),
            },
        },
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "false_correct_count": false_correct,
        "false_incorrect_count": false_incorrect,
        "uncertain_count": uncertain,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate original and flipped MCQ answer-key validation.")
    parser.add_argument("mcq_file", help="Path to the Gold CSV input file.")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--evidence-k", type=int, default=3)
    args = parser.parse_args()

    benchmark_dir = REPORTS_DIR / "benchmark"
    benchmark_dir.mkdir(parents=True, exist_ok=True)
    mcqs = ingest_mcqs(args.mcq_file)
    if args.limit is not None:
        mcqs = mcqs[: args.limit]

    original_input = benchmark_dir / "original_input.csv"
    flipped_input = benchmark_dir / "flipped_input.csv"
    _write_normalized_csv(mcqs, original_input, flip=False)
    _write_normalized_csv(mcqs, flipped_input, flip=True)

    batch_validate(
        original_input,
        limit=None,
        concurrency=args.concurrency,
        max_retries=args.max_retries,
        evidence_k=args.evidence_k,
    )
    original_rows = _load_latest_results()
    _copy_report_outputs(benchmark_dir / "original")

    batch_validate(
        flipped_input,
        limit=None,
        concurrency=args.concurrency,
        max_retries=args.max_retries,
        evidence_k=args.evidence_k,
    )
    flipped_rows = _load_latest_results()
    _copy_report_outputs(benchmark_dir / "flipped")

    metrics = _metrics(original_rows, flipped_rows)
    metrics["limit"] = len(mcqs)
    metrics["original_input"] = str(original_input)
    metrics["flipped_input"] = str(flipped_input)
    metrics_path = benchmark_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"benchmark metrics: {metrics_path}")


if __name__ == "__main__":
    main()
