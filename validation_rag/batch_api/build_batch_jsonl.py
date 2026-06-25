from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

try:
    from .common import (
        BATCH_INPUT_DIR,
        MANIFEST_PATH,
        METADATA_PATH,
        ensure_dirs,
        ensure_import_path,
        write_json,
    )
except ImportError:  # Allows: python validation_rag/batch_api/build_batch_jsonl.py
    from common import (
        BATCH_INPUT_DIR,
        MANIFEST_PATH,
        METADATA_PATH,
        ensure_dirs,
        ensure_import_path,
        write_json,
    )

ensure_import_path()

from validation_rag.ingest_mcqs import ingest_mcqs
from validation_rag.search_reference import query_from_mcq, search_reference
from validation_rag.validate_mcq import DEFAULT_MODEL, SYSTEM_PROMPT


MAX_REQUESTS_PER_FILE = 50_000
ENDPOINT = "/v1/chat/completions"


def _clean_previous_inputs() -> None:
    ensure_dirs()
    for path in BATCH_INPUT_DIR.glob("batch_input_*.jsonl"):
        path.unlink()
    if METADATA_PATH.exists():
        METADATA_PATH.unlink()


def _batch_request(mcq: dict[str, Any], evidence: list[dict[str, str]], model: str) -> dict[str, Any]:
    user_payload = {
        "mcq_id": str(mcq.get("mcq_id", "")),
        "question": mcq.get("question", ""),
        "options": mcq.get("options", {}),
        "marked_answer": mcq.get("marked_answer"),
        "retrieved_reference_context": evidence,
        "required_output": {
            "verdict": "CORRECT | INCORRECT | MEDICAL_UNCERTAIN",
            "proposed_answer": "A|B|C|D",
            "confidence": 0.0,
            "evidence": [
                {
                    "source": "https://...",
                    "url": "https://...",
                    "title": "...",
                    "chunk_id": "...",
                    "text": "...",
                }
            ],
            "reasoning": "...",
            "evidence_quality": "HIGH|MEDIUM|LOW",
            "needs_human_review": False,
            "uncertain_reason": "none|weak_evidence|ambiguous_question|contradictory_evidence|api_error",
        },
    }
    return {
        "custom_id": f"mcq-{mcq.get('mcq_id')}",
        "method": "POST",
        "url": ENDPOINT,
        "body": {
            "model": model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ],
        },
    }


def build_batch_jsonl(
    input_file: str | Path,
    *,
    limit: int | None = None,
    max_requests_per_file: int = MAX_REQUESTS_PER_FILE,
    model: str | None = None,
) -> dict[str, Any]:
    if max_requests_per_file < 1 or max_requests_per_file > MAX_REQUESTS_PER_FILE:
        raise ValueError("max_requests_per_file must be between 1 and 50000")

    started_at = time.perf_counter()
    input_path = Path(input_file)
    model_id = model or os.getenv("GROQ_MODEL", DEFAULT_MODEL)

    _clean_previous_inputs()
    mcqs = ingest_mcqs(input_path)
    if limit is not None:
        mcqs = mcqs[:limit]

    total = len(mcqs)
    batch_file_count = math.ceil(total / max_requests_per_file) if total else 0
    files: list[dict[str, Any]] = []

    metadata_handle = METADATA_PATH.open("w", encoding="utf-8")
    current_handle = None
    current_path: Path | None = None
    current_count = 0

    try:
        for index, mcq in enumerate(mcqs):
            file_number = index // max_requests_per_file + 1
            if current_handle is None or current_count >= max_requests_per_file:
                if current_handle is not None:
                    current_handle.close()
                    files[-1]["request_count"] = current_count

                current_path = BATCH_INPUT_DIR / f"batch_input_{file_number:05d}.jsonl"
                current_handle = current_path.open("w", encoding="utf-8")
                current_count = 0
                files.append(
                    {
                        "path": str(current_path),
                        "request_count": 0,
                        "file_id": None,
                        "batch_id": None,
                        "status": "not_submitted",
                    }
                )

            evidence = search_reference(
                query_from_mcq(mcq),
                k=5,
                exclude_chunk_id=str(mcq.get("mcq_id")),
            )
            request = _batch_request(mcq, evidence, model_id)
            current_handle.write(json.dumps(request, ensure_ascii=False) + "\n")
            metadata_handle.write(
                json.dumps(
                    {
                        "custom_id": request["custom_id"],
                        "mcq": mcq,
                        "evidence": evidence,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            current_count += 1
    finally:
        metadata_handle.close()
        if current_handle is not None:
            current_handle.close()
            files[-1]["request_count"] = current_count

    manifest = {
        "input_file": str(input_path),
        "created_at": int(time.time()),
        "model": model_id,
        "endpoint": ENDPOINT,
        "total_mcqs": total,
        "max_requests_per_file": max_requests_per_file,
        "number_of_batch_files": batch_file_count,
        "number_of_groq_jobs": batch_file_count,
        "metadata_path": str(METADATA_PATH),
        "files": files,
        "elapsed_seconds": round(time.perf_counter() - started_at, 2),
    }
    write_json(MANIFEST_PATH, manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Groq Batch API JSONL files from MCQs.")
    parser.add_argument("input_file", help="Path to MCQ xlsx/csv/json input.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-requests-per-file", type=int, default=MAX_REQUESTS_PER_FILE)
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    manifest = build_batch_jsonl(
        args.input_file,
        limit=args.limit,
        max_requests_per_file=args.max_requests_per_file,
        model=args.model,
    )
    print(f"Number of MCQs: {manifest['total_mcqs']}")
    print(f"Number of batch files: {manifest['number_of_batch_files']}")
    print(f"Number of Groq jobs: {manifest['number_of_groq_jobs']}")
    print(f"Manifest: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
