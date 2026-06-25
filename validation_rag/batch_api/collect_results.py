from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

try:
    from .common import (
        BATCH_OUTPUT_DIR,
        JOBS_PATH,
        METADATA_PATH,
        RESULTS_CSV_PATH,
        RESULTS_JSONL_PATH,
        ensure_dirs,
        load_groq_client,
        read_json,
    )
except ImportError:  # Allows: python validation_rag/batch_api/collect_results.py
    from common import (
        BATCH_OUTPUT_DIR,
        JOBS_PATH,
        METADATA_PATH,
        RESULTS_CSV_PATH,
        RESULTS_JSONL_PATH,
        ensure_dirs,
        load_groq_client,
        read_json,
    )

EVIDENCE_QUALITIES = {"HIGH", "MEDIUM", "LOW"}
VALIDATION_VERDICTS = {"CORRECT", "INCORRECT", "MEDICAL_UNCERTAIN", "VALIDATION_FAILED"}


def _error_type(error: Any) -> str | None:
    if not error:
        return None
    normalized = str(error).lower()
    if "429" in normalized or "ratelimit" in normalized or "rate limit" in normalized:
        return "RATE_LIMITED"
    return "API_ERROR"


def _clamp_confidence(value: Any) -> float:
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, confidence))


def _finalize_validation(validation: dict[str, Any]) -> dict[str, Any]:
    finalized = dict(validation)
    verdict = str(finalized.get("verdict", "MEDICAL_UNCERTAIN")).upper()
    if verdict == "UNCERTAIN":
        verdict = "MEDICAL_UNCERTAIN"
    if finalized.get("error"):
        verdict = "VALIDATION_FAILED"
        finalized["error_type"] = finalized.get("error_type") or _error_type(finalized.get("error"))
    if verdict not in VALIDATION_VERDICTS:
        verdict = "MEDICAL_UNCERTAIN"
    finalized["verdict"] = verdict

    evidence_quality = str(finalized.get("evidence_quality", "LOW")).upper()
    if evidence_quality not in EVIDENCE_QUALITIES:
        evidence_quality = "LOW"
    finalized["evidence_quality"] = evidence_quality

    confidence = _clamp_confidence(finalized.get("confidence"))
    if finalized.get("error"):
        confidence = 0.0
    elif verdict == "MEDICAL_UNCERTAIN" and confidence > 0.60:
        confidence = 0.60
    finalized["confidence"] = confidence
    if verdict == "VALIDATION_FAILED":
        finalized["uncertain_reason"] = "api_error"

    finalized["needs_human_review"] = bool(
        finalized.get("needs_human_review", finalized.get("needs_review", False))
    ) or (
        verdict == "MEDICAL_UNCERTAIN"
        or verdict == "VALIDATION_FAILED"
        or confidence < 0.70
        or bool(finalized.get("error"))
        or evidence_quality == "LOW"
    )
    finalized["needs_review"] = finalized["needs_human_review"]
    return finalized


def _load_metadata() -> dict[str, dict[str, Any]]:
    metadata: dict[str, dict[str, Any]] = {}
    if not METADATA_PATH.exists():
        raise FileNotFoundError(f"No request metadata found at {METADATA_PATH}. Run build_batch_jsonl.py first.")

    with METADATA_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            item = json.loads(line)
            metadata[item["custom_id"]] = item
    return metadata


def _download_file(client: Any, file_id: str, output_path: Path) -> None:
    response = client.files.content(file_id)
    if hasattr(response, "write_to_file"):
        response.write_to_file(str(output_path))
        return
    content = response.read() if hasattr(response, "read") else response
    if isinstance(content, str):
        output_path.write_text(content, encoding="utf-8")
    else:
        output_path.write_bytes(content)


def _extract_content(batch_line: dict[str, Any]) -> str:
    body = ((batch_line.get("response") or {}).get("body") or {})
    choices = body.get("choices") or []
    if not choices:
        return "{}"
    return ((choices[0].get("message") or {}).get("content")) or "{}"


def _safe_validation(content: str) -> dict[str, Any]:
    try:
        payload = json.loads(content)
    except json.JSONDecodeError as exc:
        return {
            "verdict": "VALIDATION_FAILED",
            "proposed_answer": None,
            "confidence": 0.0,
            "evidence": [],
            "reasoning": f"Batch output was not valid JSON. Error: {exc}",
            "evidence_quality": "LOW",
            "needs_human_review": True,
            "needs_review": True,
            "uncertain_reason": "api_error",
            "error_type": "API_ERROR",
            "error": f"JSONDecodeError: {exc}",
        }

    verdict = str(payload.get("verdict", "MEDICAL_UNCERTAIN")).upper()
    if verdict == "UNCERTAIN":
        verdict = "MEDICAL_UNCERTAIN"
    if verdict not in {"CORRECT", "INCORRECT", "MEDICAL_UNCERTAIN"}:
        verdict = "MEDICAL_UNCERTAIN"

    proposed_answer = payload.get("proposed_answer")
    if proposed_answer is not None:
        proposed_answer = str(proposed_answer).strip().upper()
    if proposed_answer not in {"A", "B", "C", "D"}:
        proposed_answer = None

    try:
        confidence = float(payload.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0

    evidence = payload.get("evidence")
    if not isinstance(evidence, list):
        evidence = []

    return _finalize_validation({
        "verdict": verdict,
        "proposed_answer": proposed_answer,
        "confidence": max(0.0, min(1.0, confidence)),
        "evidence": evidence,
        "reasoning": str(payload.get("reasoning", "")).strip(),
        "evidence_quality": payload.get("evidence_quality", "LOW"),
        "needs_human_review": payload.get("needs_human_review", payload.get("needs_review")),
        "needs_review": payload.get("needs_review", payload.get("needs_human_review")),
        "uncertain_reason": payload.get("uncertain_reason"),
        "error_type": payload.get("error_type"),
        "error": payload.get("error"),
    })


def _result_row(custom_id: str, validation: dict[str, Any], metadata: dict[str, Any]) -> dict[str, Any]:
    mcq = metadata.get("mcq", {})
    evidence = validation.get("evidence") or metadata.get("evidence", [])
    return {
        "mcq_id": str(mcq.get("mcq_id") or custom_id.removeprefix("mcq-")),
        "question": mcq.get("question"),
        "marked_answer": mcq.get("marked_answer"),
        "proposed_answer": validation.get("proposed_answer"),
        "verdict": validation.get("verdict"),
        "confidence": validation.get("confidence"),
        "evidence_quality": validation.get("evidence_quality", "LOW"),
        "needs_human_review": validation.get("needs_human_review"),
        "needs_review": validation.get("needs_review"),
        "uncertain_reason": validation.get("uncertain_reason"),
        "error_type": validation.get("error_type"),
        "reasoning": validation.get("reasoning"),
        "evidence": evidence,
        "error": validation.get("error"),
        "evidence_sources": "; ".join(
            f"{item.get('source')}#{item.get('chunk_id')}" for item in evidence
        ),
    }


def collect_results() -> dict[str, Any]:
    ensure_dirs()
    jobs_payload = read_json(JOBS_PATH, None)
    if not jobs_payload:
        raise FileNotFoundError(f"No jobs file found at {JOBS_PATH}. Run submit_batch.py first.")

    metadata = _load_metadata()
    client = load_groq_client()
    rows: list[dict[str, Any]] = []
    downloaded_files: list[str] = []

    for job in jobs_payload.get("jobs", []):
        if job.get("status") != "completed":
            continue
        output_file_id = job.get("output_file_id")
        if not output_file_id:
            continue

        output_path = BATCH_OUTPUT_DIR / f"{job.get('batch_id')}_output.jsonl"
        _download_file(client, output_file_id, output_path)
        downloaded_files.append(str(output_path))

        with output_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                batch_line = json.loads(line)
                custom_id = batch_line.get("custom_id")
                if not custom_id:
                    continue

                if batch_line.get("error"):
                    validation = {
                        "verdict": "VALIDATION_FAILED",
                        "proposed_answer": None,
                        "confidence": 0.0,
                        "evidence": metadata.get(custom_id, {}).get("evidence", []),
                        "reasoning": f"Batch request failed: {batch_line.get('error')}",
                        "evidence_quality": "LOW",
                        "needs_human_review": True,
                        "needs_review": True,
                        "uncertain_reason": "api_error",
                        "error_type": _error_type(batch_line.get("error")),
                        "error": json.dumps(batch_line.get("error"), ensure_ascii=False),
                    }
                else:
                    validation = _safe_validation(_extract_content(batch_line))
                rows.append(_result_row(custom_id, validation, metadata.get(custom_id, {})))

    rows.sort(key=lambda row: int(row["mcq_id"]) if str(row["mcq_id"]).isdigit() else str(row["mcq_id"]))

    RESULTS_JSONL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_JSONL_PATH.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    fieldnames = [
        "mcq_id",
        "question",
        "marked_answer",
        "proposed_answer",
        "verdict",
        "confidence",
        "evidence_quality",
        "needs_human_review",
        "needs_review",
        "uncertain_reason",
        "error_type",
        "reasoning",
        "evidence",
        "error",
        "evidence_sources",
    ]
    with RESULTS_CSV_PATH.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            csv_row = dict(row)
            csv_row["evidence"] = json.dumps(csv_row.get("evidence", []), ensure_ascii=False)
            writer.writerow(csv_row)

    return {
        "downloaded_files": downloaded_files,
        "results": len(rows),
        "results_jsonl": str(RESULTS_JSONL_PATH),
        "results_csv": str(RESULTS_CSV_PATH),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Groq batch outputs and build validation reports.")
    parser.parse_args()
    summary = collect_results()
    print(f"downloaded files: {len(summary['downloaded_files'])}")
    print(f"results: {summary['results']}")
    print(f"results.jsonl: {summary['results_jsonl']}")
    print(f"results.csv: {summary['results_csv']}")


if __name__ == "__main__":
    main()
