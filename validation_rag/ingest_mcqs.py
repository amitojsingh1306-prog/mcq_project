from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd


ANSWER_MAP = {
    "1": "A",
    "2": "B",
    "3": "C",
    "4": "D",
}


def normalize_answer(value: Any) -> str | None:
    """Normalize common marked-answer formats to A/B/C/D."""
    if value is None or pd.isna(value):
        return None

    answer = str(value).strip()
    if not answer:
        return None

    if answer in ANSWER_MAP:
        return ANSWER_MAP[answer]

    match = re.match(r"^(?:option\s*)?([A-D])(?:[\).\]:\-\s]|$)", answer, re.IGNORECASE)
    if match:
        return match.group(1).upper()

    return None


def load_table(path: str | Path) -> pd.DataFrame:
    """Load MCQ rows from xlsx, csv, or json."""
    file_path = Path(path)
    suffix = file_path.suffix.lower()

    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(file_path)
    if suffix == ".csv":
        return pd.read_csv(file_path)
    if suffix == ".json":
        with file_path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        if isinstance(payload, dict):
            payload = payload.get("mcqs", payload.get("data", payload))
        return pd.DataFrame(payload)

    raise ValueError(f"Unsupported MCQ file type: {suffix}")


def _normalized_columns(df: pd.DataFrame) -> dict[str, str]:
    return {
        re.sub(r"[^a-z0-9]+", "", str(column).lower()): column
        for column in df.columns
    }


def _find_column(
    columns: dict[str, str],
    candidates: list[str],
    *,
    required: bool = True,
) -> str | None:
    for candidate in candidates:
        key = re.sub(r"[^a-z0-9]+", "", candidate.lower())
        if key in columns:
            return columns[key]
    if required:
        raise ValueError(f"Missing required column. Tried: {', '.join(candidates)}")
    return None


def ingest_mcqs(path: str | Path) -> list[dict[str, Any]]:
    """Read and normalize MCQs without using any explanation column as evidence."""
    df = load_table(path)
    columns = _normalized_columns(df)

    id_col = _find_column(columns, ["question_id", "mcq_id", "id", "index"], required=False)
    question_id_col = _find_column(columns, ["question_id"], required=False)
    validation_batch_id_col = _find_column(columns, ["validation_batch_id"], required=False)
    explanation_col = _find_column(columns, ["explanation"], required=False)
    question_col = _find_column(columns, ["question", "question_text", "stem"])
    option_cols = {
        "A": _find_column(columns, ["option a", "option_a", "a", "choice a", "choice_a"]),
        "B": _find_column(columns, ["option b", "option_b", "b", "choice b", "choice_b"]),
        "C": _find_column(columns, ["option c", "option_c", "c", "choice c", "choice_c"]),
        "D": _find_column(columns, ["option d", "option_d", "d", "choice d", "choice_d"]),
    }
    answer_col = _find_column(
        columns,
        ["answer", "marked answer", "marked_answer", "correct answer", "correct_answer"],
    )

    mcqs: list[dict[str, Any]] = []
    for row_number, row in df.iterrows():
        marked_answer = normalize_answer(row.get(answer_col))
        mcq_id = row.get(id_col) if id_col else row_number + 1
        if pd.isna(mcq_id):
            mcq_id = row_number + 1

        question_id = row.get(question_id_col) if question_id_col else mcq_id
        validation_batch_id = row.get(validation_batch_id_col) if validation_batch_id_col else None
        explanation = row.get(explanation_col) if explanation_col else None

        mcqs.append(
            {
                "mcq_id": str(mcq_id),
                "question_id": "" if pd.isna(question_id) else str(question_id),
                "question": "" if pd.isna(row.get(question_col)) else str(row.get(question_col)).strip(),
                "options": {
                    label: "" if pd.isna(row.get(column)) else str(row.get(column)).strip()
                    for label, column in option_cols.items()
                },
                "marked_answer": marked_answer,
                "explanation": "" if explanation is None or pd.isna(explanation) else str(explanation),
                "validation_batch_id": (
                    "" if validation_batch_id is None or pd.isna(validation_batch_id) else str(validation_batch_id)
                ),
            }
        )

    return mcqs


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize MCQs from xlsx, csv, or json.")
    parser.add_argument("mcq_file", help="Path to an MCQ xlsx/csv/json file.")
    parser.add_argument("--limit", type=int, default=None, help="Print only the first N normalized MCQs.")
    args = parser.parse_args()

    mcqs = ingest_mcqs(args.mcq_file)
    if args.limit is not None:
        mcqs = mcqs[: args.limit]
    print(json.dumps(mcqs, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
