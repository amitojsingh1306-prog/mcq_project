from __future__ import annotations

import json
import os
import random
import urllib.error
import urllib.request
from datetime import datetime, timezone
from io import BytesIO, StringIO
from pathlib import Path
from typing import Any
import csv
import logging
import re
import uuid

import boto3
import pandas as pd
from botocore.exceptions import BotoCoreError, ClientError
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

try:
    from .batch_validate import batch_validate
    from .ingest_mcqs import ingest_mcqs, normalize_answer
    from .validate_mcq import create_groq_client, validate_mcq
except ImportError:  # Allows: python validation_rag/demo_ui.py
    from batch_validate import batch_validate
    from ingest_mcqs import ingest_mcqs, normalize_answer
    from validate_mcq import create_groq_client, validate_mcq


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")
PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_MCQ_FILE = PROJECT_ROOT / "data" / "General Surgery-Qbank-nmc-tagged.xlsx"
RESULTS_JSONL = PACKAGE_DIR / "reports" / "results.jsonl"
RESULTS_JSON = PACKAGE_DIR / "reports" / "results.json"
RESULTS_CSV = PACKAGE_DIR / "reports" / "results.csv"
CURRENT_BATCH_PATH = PACKAGE_DIR / "reports" / "current_batch.json"
STATIC_DIR = PACKAGE_DIR / "static"
UPLOADS_DIR = PROJECT_ROOT / "uploads"
SUPPORTED_UPLOAD_EXTENSIONS = {".xlsx", ".xls", ".csv"}
AWS_ENV_VARS = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_REGION", "S3_BUCKET")
DATABRICKS_ENV_VARS = ("DATABRICKS_HOST", "DATABRICKS_TOKEN", "DATABRICKS_JOB_ID")
UPLOAD_USER_ID = "demo_user"
RAW_UPLOAD_COLUMNS = [
    "Index",
    "Question",
    "Option_A",
    "Option_B",
    "Option_C",
    "Option_D",
    "Answer",
    "Difficulty_Level",
    "Thinking_Level",
    "Skill_Focus",
]
GOLD_COLUMNS = [
    "question_id",
    "question",
    "option_a",
    "option_b",
    "option_c",
    "option_d",
    "marked_answer",
    "difficulty",
    "thinking_level",
    "skill_focus",
    "validation_batch_id",
]
logger = logging.getLogger(__name__)
BATCH_REPORT_COLUMNS = [
    "mcq_id",
    "question",
    "marked_answer",
    "proposed_answer",
    "verdict",
    "human_verdict",
    "human_reviewed",
    "final_review_status",
    "confidence",
    "error_type",
    "reasoning",
]
REPORT_STATUSES = ("CORRECT", "INCORRECT", "MEDICAL_UNCERTAIN", "VALIDATION_FAILED")

EXPLANATION_SYSTEM_PROMPT = """You are a medical tutor explaining an MCQ answer.
Use only the supplied question, options, selected answer, AI validation result, and retrieved trusted web evidence.
Do not use or mention any Excel explanation column.
Give a concise, clinically useful explanation for a learner.
If the selected answer is correct, the why_selected_answer_is_wrong field must explain why it is right.
Return strict JSON only with exactly these keys:
why_selected_answer_is_wrong, why_correct_answer_is_right, clinical_takeaway, ai_reasoning."""


def _error_type(error: Any) -> str | None:
    if not error:
        return None
    normalized = str(error).lower()
    if "429" in normalized or "ratelimit" in normalized or "rate limit" in normalized:
        return "RATE_LIMITED"
    return "API_ERROR"


def _normalize_validation_row(row: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(row)
    error = normalized.get("error")
    verdict = str(normalized.get("verdict", "MEDICAL_UNCERTAIN")).upper()
    if verdict == "UNCERTAIN":
        verdict = "MEDICAL_UNCERTAIN"
    if error:
        verdict = "VALIDATION_FAILED"
        normalized["error_type"] = normalized.get("error_type") or _error_type(error)
    if verdict not in REPORT_STATUSES:
        verdict = "MEDICAL_UNCERTAIN"
    normalized["verdict"] = verdict
    normalized["confidence"] = 0.0 if error else normalized.get("confidence", 0.0)
    normalized["needs_human_review"] = bool(
        normalized.get("needs_human_review", normalized.get("needs_review"))
        or verdict in {"MEDICAL_UNCERTAIN", "VALIDATION_FAILED"}
        or normalized.get("error_type") == "RATE_LIMITED"
    )
    human_verdict = str(normalized.get("human_verdict") or "").strip().upper()
    normalized["human_verdict"] = human_verdict
    raw_human_reviewed = normalized.get("human_reviewed")
    if isinstance(raw_human_reviewed, str):
        human_reviewed = raw_human_reviewed.strip().lower() in {"true", "yes", "1"}
    else:
        human_reviewed = bool(raw_human_reviewed)
    normalized["human_reviewed"] = human_reviewed or bool(human_verdict)
    normalized["final_review_status"] = str(
        normalized.get("final_review_status") or ""
    ).strip().upper()
    return normalized


def _load_report_rows(expected_batch_id: str | None = None) -> list[dict[str, Any]]:
    if RESULTS_JSON.exists():
        try:
            payload = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            payload = {}
        if expected_batch_id and payload.get("batch_id") != expected_batch_id:
            return []
        rows = payload.get("results", [])
        if isinstance(rows, list):
            return [row for row in rows if isinstance(row, dict)]

    if expected_batch_id:
        return []
    if not RESULTS_JSONL.exists():
        return []

    rows: list[dict[str, Any]] = []
    with RESULTS_JSONL.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            rows.append(row)
    return rows


class AnswerRequest(BaseModel):
    mcq_id: str
    selected_answer: str


class DemoState:
    def __init__(self) -> None:
        self.mcq_file = Path(os.getenv("VALIDATION_RAG_MCQ_FILE", DEFAULT_MCQ_FILE))
        self.mcqs = ingest_mcqs(self.mcq_file)
        self.mcq_by_id = {str(mcq["mcq_id"]): mcq for mcq in self.mcqs}
        self.validation_cache = self._load_validation_cache()
        self.current_batch = self._load_current_batch()

    def _load_current_batch(self) -> dict[str, Any] | None:
        if not CURRENT_BATCH_PATH.exists():
            return None
        try:
            payload = json.loads(CURRENT_BATCH_PATH.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None
        return payload if isinstance(payload, dict) and payload.get("batch_id") else None

    def set_current_batch(self, payload: dict[str, Any]) -> None:
        self.current_batch = payload
        CURRENT_BATCH_PATH.parent.mkdir(parents=True, exist_ok=True)
        CURRENT_BATCH_PATH.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def ensure_reference_index(self) -> None:
        return None

    def random_mcq(self) -> dict[str, Any]:
        eligible = [mcq for mcq in self.mcqs if mcq.get("marked_answer") in {"A", "B", "C", "D"}]
        if not eligible:
            raise HTTPException(status_code=500, detail="No valid MCQs found in workbook.")
        return random.choice(eligible)

    def report_rows(self) -> list[dict[str, Any]]:
        batch_id = str((self.current_batch or {}).get("batch_id") or "")
        if not batch_id:
            return []
        rows: list[dict[str, Any]] = []
        for row in _load_report_rows(batch_id):
            row = _normalize_validation_row(row)
            verdict = row["verdict"]
            error = row.get("error")
            error_type = row.get("error_type")
            evidence = row.get("evidence", [])
            if not isinstance(evidence, list):
                evidence = []

            rows.append(
                {
                    "mcq_id": str(row.get("mcq_id", "")),
                    "question": row.get("question", ""),
                    "marked_answer": row.get("marked_answer"),
                    "proposed_answer": row.get("proposed_answer"),
                    "verdict": verdict,
                    "human_verdict": row.get("human_verdict", ""),
                    "human_reviewed": row.get("human_reviewed", False),
                    "final_review_status": row.get("final_review_status", ""),
                    "confidence": row.get("confidence", 0.0),
                    "evidence_quality": row.get("evidence_quality", row.get("retrieval_quality", "LOW")),
                    "needs_human_review": row.get("needs_human_review", row.get("needs_review")),
                    "reasoning": row.get("reasoning", ""),
                    "evidence_sources": row.get("evidence_sources", ""),
                    "evidence": evidence,
                    "error_type": error_type,
                    "error": error,
                    "status": error_type if error_type == "RATE_LIMITED" else verdict,
                }
            )
        return rows

    def get_mcq(self, mcq_id: str) -> dict[str, Any]:
        mcq = self.mcq_by_id.get(str(mcq_id))
        if not mcq:
            raise HTTPException(status_code=404, detail="MCQ not found.")
        return mcq

    def get_validation(self, mcq: dict[str, Any]) -> dict[str, Any]:
        mcq_id = str(mcq["mcq_id"])
        cached = self.validation_cache.get(mcq_id)
        if cached:
            return cached

        self.ensure_reference_index()
        result = validate_mcq(mcq, k=5)
        self.validation_cache[mcq_id] = result
        return result

    def _load_validation_cache(self) -> dict[str, dict[str, Any]]:
        cache: dict[str, dict[str, Any]] = {}
        if not RESULTS_JSONL.exists():
            return cache

        with RESULTS_JSONL.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                mcq_id = row.get("mcq_id")
                if mcq_id is None:
                    continue
                row = _normalize_validation_row(row)
                cache[str(mcq_id)] = {
                    "verdict": row.get("verdict", "MEDICAL_UNCERTAIN"),
                    "proposed_answer": row.get("proposed_answer"),
                    "confidence": row.get("confidence", 0.0),
                    "evidence_quality": row.get("evidence_quality", row.get("retrieval_quality", "LOW")),
                    "needs_human_review": row.get("needs_human_review", row.get("needs_review")),
                    "evidence": row.get("evidence", []),
                    "reasoning": row.get("reasoning", ""),
                    "error_type": row.get("error_type"),
                    "error": row.get("error"),
                }
        return cache


app = FastAPI(title="Validation RAG Demo UI")
state = DemoState()


def _safe_upload_path(filename: str) -> Path:
    original_name = Path(filename or "").name
    suffix = Path(original_name).suffix.lower()
    if suffix not in SUPPORTED_UPLOAD_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_UPLOAD_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Please upload one of: {supported}.",
        )

    stem = Path(original_name).stem or "mcq-upload"
    safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "-", stem).strip(".-") or "mcq-upload"
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    return UPLOADS_DIR / f"{safe_stem}-{uuid.uuid4().hex[:8]}{suffix}"


def _safe_filename_stem(filename: str) -> str:
    original_name = Path(filename or "").name
    stem = Path(original_name).stem or "teacher-upload"
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", stem).strip(".-") or "teacher-upload"


def _required_aws_config() -> dict[str, str]:
    config = {name: (os.getenv(name) or "").strip() for name in AWS_ENV_VARS}
    missing = [name for name, value in config.items() if not value]
    if missing:
        raise HTTPException(
            status_code=500,
            detail=f"Missing AWS configuration in .env: {', '.join(missing)}",
        )
    config["S3_UPLOAD_PREFIX"] = (os.getenv("S3_UPLOAD_PREFIX") or "raw_uploads/").strip()
    return config


def _new_batch_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{timestamp}-{uuid.uuid4().hex[:8]}"


def _csv_for_s3(upload_path: Path, original_filename: str) -> tuple[Path, str]:
    suffix = upload_path.suffix.lower()
    csv_filename = f"{_safe_filename_stem(original_filename)}.csv"
    csv_path = UPLOADS_DIR / f"{Path(upload_path).stem}.csv"

    if suffix in {".xlsx", ".xls"}:
        try:
            dataframe = pd.read_excel(upload_path)
            if not len(dataframe.columns):
                dataframe = pd.DataFrame(columns=RAW_UPLOAD_COLUMNS)
            dataframe.to_csv(csv_path, index=False)
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Could not convert Excel file to CSV: {type(exc).__name__}: {exc}",
            ) from exc
        return csv_path, csv_filename

    if suffix == ".csv":
        return upload_path, csv_filename

    supported = ", ".join(sorted(SUPPORTED_UPLOAD_EXTENSIONS))
    raise HTTPException(
        status_code=400,
        detail=f"Unsupported file type. Please upload one of: {supported}.",
    )


def _upload_csv_to_s3(
    csv_path: Path,
    csv_filename: str,
    *,
    user_id: str,
    batch_id: str,
) -> dict[str, str]:
    config = _required_aws_config()
    prefix = config["S3_UPLOAD_PREFIX"].strip("/")
    key_parts = [part for part in (prefix, user_id, batch_id, csv_filename) if part]
    s3_key = "/".join(key_parts)

    try:
        s3 = boto3.client(
            "s3",
            aws_access_key_id=config["AWS_ACCESS_KEY_ID"],
            aws_secret_access_key=config["AWS_SECRET_ACCESS_KEY"],
            region_name=config["AWS_REGION"],
        )
        s3.upload_file(str(csv_path), config["S3_BUCKET"], s3_key)
    except (BotoCoreError, ClientError) as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Could not upload CSV to S3: {type(exc).__name__}: {exc}",
        ) from exc

    return {
        "csv_filename": csv_filename,
        "batch_id": batch_id,
        "user_id": user_id,
        "s3_bucket": config["S3_BUCKET"],
        "s3_key": s3_key,
        "s3_uri": f"s3://{config['S3_BUCKET']}/{s3_key}",
        "message": "CSV uploaded to S3 successfully.",
    }


def _upload_job_params_to_s3(*, input_path: str, batch_id: str, user_id: str) -> str:
    config = _required_aws_config()
    params_key = "job_params/latest_params.json"
    params = {
        "input_path": input_path,
        "batch_id": batch_id,
        "user_id": user_id,
    }

    try:
        s3 = boto3.client(
            "s3",
            aws_access_key_id=config["AWS_ACCESS_KEY_ID"],
            aws_secret_access_key=config["AWS_SECRET_ACCESS_KEY"],
            region_name=config["AWS_REGION"],
        )
        s3.put_object(
            Bucket=config["S3_BUCKET"],
            Key=params_key,
            Body=json.dumps(params).encode("utf-8"),
            ContentType="application/json",
        )
    except (BotoCoreError, ClientError) as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Could not upload Databricks job parameters to S3: {type(exc).__name__}: {exc}",
        ) from exc

    return f"s3://{config['S3_BUCKET']}/{params_key}"


def _empty_summary() -> dict[str, int | bool]:
    return _summary_from_rows([])


def _replace_report_with_empty_batch(batch_id: str) -> None:
    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(
        json.dumps(
            {
                "batch_id": batch_id,
                "summary": _empty_summary(),
                "results": [],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    RESULTS_JSONL.write_text("", encoding="utf-8")
    with RESULTS_CSV.open("w", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=BATCH_REPORT_COLUMNS).writeheader()


def _stamp_report_batch(batch_id: str) -> None:
    payload = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    payload["batch_id"] = batch_id
    RESULTS_JSON.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _log_report_state(batch_id: str, stage: str) -> None:
    rows = _load_report_rows(batch_id)
    logger.warning(
        "Validation report state: stage=%s current_batch_id=%s expected_report_path=%s "
        "report_exists=%s rows_found=%s",
        stage,
        batch_id,
        RESULTS_JSON,
        RESULTS_JSON.exists(),
        len(rows),
    )


def _download_gold_batch(*, batch_id: str, user_id: str) -> Path:
    config = _required_aws_config()
    prefix = f"gold/{user_id}/{batch_id}/"
    frames: list[pd.DataFrame] = []

    try:
        s3 = boto3.client(
            "s3",
            aws_access_key_id=config["AWS_ACCESS_KEY_ID"],
            aws_secret_access_key=config["AWS_SECRET_ACCESS_KEY"],
            region_name=config["AWS_REGION"],
        )
        paginator = s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=config["S3_BUCKET"], Prefix=prefix):
            for item in page.get("Contents", []):
                key = str(item.get("Key") or "")
                if not key.endswith(".csv"):
                    continue
                body = s3.get_object(Bucket=config["S3_BUCKET"], Key=key)["Body"].read()
                try:
                    frames.append(pd.read_csv(BytesIO(body)))
                except pd.errors.EmptyDataError:
                    continue
    except (BotoCoreError, ClientError) as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Could not load current Gold batch from S3: {type(exc).__name__}: {exc}",
        ) from exc

    if frames:
        gold = pd.concat(frames, ignore_index=True)
    else:
        gold = pd.DataFrame(columns=GOLD_COLUMNS)
    gold["validation_batch_id"] = batch_id
    for column in GOLD_COLUMNS:
        if column not in gold.columns:
            gold[column] = None
    gold = gold[GOLD_COLUMNS]

    batch_dir = UPLOADS_DIR / "gold" / user_id / batch_id
    batch_dir.mkdir(parents=True, exist_ok=True)
    gold_path = batch_dir / "gold_mcqs_validation.csv"
    gold.to_csv(gold_path, index=False)
    return gold_path


def _databricks_config() -> tuple[dict[str, str] | None, str | None]:
    config = {name: (os.getenv(name) or "").strip() for name in DATABRICKS_ENV_VARS}
    missing = [name for name, value in config.items() if not value]
    if missing:
        return None, f"Databricks job not triggered; missing config in .env: {', '.join(missing)}"
    config["DATABRICKS_HOST"] = config["DATABRICKS_HOST"].rstrip("/")
    return config, None


def _trigger_databricks_job() -> dict[str, Any]:
    config, message = _databricks_config()
    if config is None:
        return {
            "databricks_triggered": False,
            "databricks_run_id": None,
            "databricks_run_page_url": None,
            "databricks_message": message,
        }

    url = f"{config['DATABRICKS_HOST']}/api/2.1/jobs/run-now"
    payload = {"job_id": config["DATABRICKS_JOB_ID"]}
    logger.warning("Databricks run-now request payload: %s", json.dumps(payload, ensure_ascii=False))
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {config['DATABRICKS_TOKEN']}",
            "Content-Type": "application/json",
        },
    )

    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8") or "{}")
            logger.warning("Databricks run-now response payload: %s", json.dumps(payload, ensure_ascii=False))
            logger.warning("Databricks run-now run_id: %s", payload.get("run_id"))
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        return {
            "databricks_triggered": False,
            "databricks_run_id": None,
            "databricks_run_page_url": None,
            "databricks_message": (
                f"Databricks job trigger failed: HTTP {exc.code}: {error_body}"
            ),
        }
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        return {
            "databricks_triggered": False,
            "databricks_run_id": None,
            "databricks_run_page_url": None,
            "databricks_message": f"Databricks job trigger failed: {type(exc).__name__}: {exc}",
        }

    return {
        "databricks_triggered": True,
        "databricks_run_id": payload.get("run_id"),
        "databricks_run_page_url": payload.get("run_page_url"),
        "databricks_message": "Databricks job triggered successfully.",
    }


def _databricks_run_state(run_id: int | str) -> dict[str, Any]:
    config, message = _databricks_config()
    if config is None:
        raise HTTPException(status_code=503, detail=message)

    url = f"{config['DATABRICKS_HOST']}/api/2.1/jobs/runs/get?run_id={run_id}"
    request = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {config['DATABRICKS_TOKEN']}"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise HTTPException(
            status_code=502,
            detail=f"Could not check Databricks run: HTTP {exc.code}: {error_body}",
        ) from exc
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Could not check Databricks run: {type(exc).__name__}: {exc}",
        ) from exc


def _summary_from_rows(rows: list[dict[str, Any]]) -> dict[str, int]:
    validation_failed = sum(1 for row in rows if row["verdict"] == "VALIDATION_FAILED")
    rate_limited = sum(1 for row in rows if row.get("error_type") == "RATE_LIMITED")
    return {
        "total_validated": len(rows),
        "correct": sum(1 for row in rows if row["status"] == "CORRECT"),
        "incorrect": sum(1 for row in rows if row["status"] == "INCORRECT"),
        "uncertain": sum(1 for row in rows if row["status"] == "MEDICAL_UNCERTAIN"),
        "validation_failed": validation_failed,
        "rate_limited": rate_limited,
        "errors": validation_failed,
        "rate_limit_banner": bool(rows) and validation_failed / len(rows) > 0.50 and rate_limited > 0,
    }


def _public_mcq(mcq: dict[str, Any]) -> dict[str, Any]:
    return {
        "mcq_id": str(mcq["mcq_id"]),
        "question": mcq.get("question", ""),
        "options": mcq.get("options", {}),
    }


def _validated_correct_answer(mcq: dict[str, Any], validation: dict[str, Any]) -> str | None:
    verdict = str(validation.get("verdict", "MEDICAL_UNCERTAIN")).upper()
    if verdict == "VALIDATION_FAILED":
        return None
    proposed = normalize_answer(validation.get("proposed_answer"))
    marked = normalize_answer(mcq.get("marked_answer"))

    if verdict == "CORRECT" and marked:
        return marked
    if verdict == "INCORRECT" and proposed:
        return proposed
    if proposed:
        return proposed
    return marked


def _fallback_explanation(
    *,
    selected: str,
    correct: str | None,
    validation: dict[str, Any],
) -> dict[str, str]:
    reasoning = validation.get("reasoning") or "AI validation did not return detailed reasoning."
    selected_wrong = (
        f"The selected answer is correct. {reasoning}"
        if correct and selected == correct
        else "The selected answer does not match the AI-validated answer."
    )
    return {
        "why_selected_answer_is_wrong": selected_wrong,
        "why_correct_answer_is_right": reasoning,
        "clinical_takeaway": "Review the key diagnostic or management principle tested by this question.",
        "ai_reasoning": reasoning,
    }


def _generate_explanation(
    *,
    mcq: dict[str, Any],
    selected: str,
    correct: str | None,
    validation: dict[str, Any],
) -> dict[str, str]:
    if correct is None:
        return _fallback_explanation(selected=selected, correct=correct, validation=validation)

    options = mcq.get("options", {})
    payload = {
        "question": mcq.get("question", ""),
        "options": options,
        "selected_answer": selected,
        "selected_answer_text": options.get(selected, ""),
        "correct_answer": correct,
        "correct_answer_text": options.get(correct, ""),
        "is_selected_correct": selected == correct,
        "ai_validation": validation,
        "required_output": {
            "why_selected_answer_is_wrong": "...",
            "why_correct_answer_is_right": "...",
            "clinical_takeaway": "...",
            "ai_reasoning": "...",
        },
    }

    try:
        client = create_groq_client(timeout=45.0)
        model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        response = client.chat.completions.create(
            model=model,
            temperature=0.2,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": EXPLANATION_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
        )
        content = response.choices[0].message.content or "{}"
        parsed = json.loads(content)
        selected_explanation = str(parsed.get("why_selected_answer_is_wrong", "")).strip()
        correct_explanation = str(parsed.get("why_correct_answer_is_right", "")).strip()
        if selected == correct and any(
            word in selected_explanation.lower() for word in ("incorrect", "wrong")
        ):
            selected_explanation = (
                "The selected answer is correct. "
                + (correct_explanation or validation.get("reasoning", ""))
            ).strip()
        return {
            "why_selected_answer_is_wrong": selected_explanation,
            "why_correct_answer_is_right": correct_explanation,
            "clinical_takeaway": str(parsed.get("clinical_takeaway", "")).strip(),
            "ai_reasoning": str(parsed.get("ai_reasoning", "")).strip(),
        }
    except Exception:
        return _fallback_explanation(selected=selected, correct=correct, validation=validation)


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/random-mcq")
def random_mcq() -> dict[str, Any]:
    return _public_mcq(state.random_mcq())


@app.get("/api/sample-mcq")
def sample_mcq() -> dict[str, Any]:
    return _public_mcq(state.random_mcq())


@app.post("/api/validate-current-sheet")
def validate_current_sheet() -> dict[str, Any]:
    current_batch = state.current_batch
    if not current_batch:
        raise HTTPException(
            status_code=404,
            detail="No current upload batch found. Upload a teacher sheet first.",
        )

    batch_id = str(current_batch["batch_id"])
    user_id = str(current_batch.get("user_id") or UPLOAD_USER_ID)
    _log_report_state(batch_id, "request_started")

    if not current_batch.get("validated"):
        run_id = current_batch.get("databricks_run_id")
        if not run_id:
            raise HTTPException(
                status_code=409,
                detail="The current upload has no Databricks run to validate.",
            )

        run = _databricks_run_state(run_id)
        run_state = run.get("state") or {}
        life_cycle_state = str(run_state.get("life_cycle_state") or "")
        result_state = str(run_state.get("result_state") or "")
        if life_cycle_state not in {"TERMINATED", "SKIPPED", "INTERNAL_ERROR"}:
            raise HTTPException(
                status_code=409,
                detail="Databricks ETL is still running for the current batch. Try again shortly.",
            )
        if result_state != "SUCCESS":
            raise HTTPException(
                status_code=502,
                detail=(
                    f"Databricks ETL did not succeed for batch {batch_id}: "
                    f"{result_state or life_cycle_state}."
                ),
            )

        gold_path = _download_gold_batch(batch_id=batch_id, user_id=user_id)
        detected_mcqs = ingest_mcqs(gold_path)
        logger.warning(
            "Current Gold batch loaded: current_batch_id=%s expected_gold_path=%s "
            "gold_exists=%s rows_found=%s",
            batch_id,
            gold_path,
            gold_path.exists(),
            len(detected_mcqs),
        )
        if detected_mcqs:
            batch_validate(gold_path)
            _stamp_report_batch(batch_id)
        else:
            _replace_report_with_empty_batch(batch_id)
        current_batch = {
            **current_batch,
            "gold_path": str(gold_path),
            "gold_row_count": len(detected_mcqs),
            "validated": True,
        }
        state.set_current_batch(current_batch)

    _log_report_state(batch_id, "response_ready")
    rows = state.report_rows()
    summary = _summary_from_rows(rows)
    gold_row_count = int(current_batch.get("gold_row_count") or 0)

    return {
        "source": "current_batch",
        "batch_id": batch_id,
        "sheet": Path(str(current_batch.get("gold_path") or "current Gold batch")).name,
        "count": len(rows),
        "total_mcqs": gold_row_count,
        "summary": summary,
        "rows": rows,
        "message": "No valid MCQs found" if gold_row_count == 0 else "Report ready.",
    }


@app.post("/api/upload-to-s3")
async def upload_to_s3(file: UploadFile = File(...)) -> dict[str, Any]:
    upload_path = _safe_upload_path(file.filename or "")
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    upload_path.write_bytes(content)

    csv_path, csv_filename = _csv_for_s3(upload_path, file.filename or upload_path.name)
    batch_id = _new_batch_id()
    user_id = UPLOAD_USER_ID
    upload_info = _upload_csv_to_s3(
        csv_path,
        csv_filename,
        user_id=user_id,
        batch_id=batch_id,
    )
    job_params_uri = _upload_job_params_to_s3(
        input_path=upload_info["s3_uri"],
        batch_id=batch_id,
        user_id=user_id,
    )
    _replace_report_with_empty_batch(batch_id)
    databricks_info = _trigger_databricks_job()
    state.set_current_batch(
        {
            "batch_id": batch_id,
            "user_id": user_id,
            "original_filename": file.filename,
            "input_path": upload_info["s3_uri"],
            "job_params_uri": job_params_uri,
            "databricks_run_id": databricks_info.get("databricks_run_id"),
            "validated": False,
        }
    )
    return {
        "source": "s3_upload",
        "original_filename": file.filename,
        "uploaded_filename": file.filename,
        "csv_filename": upload_info["csv_filename"],
        "batch_id": upload_info["batch_id"],
        "user_id": upload_info["user_id"],
        "input_path": upload_info["s3_uri"],
        "s3_bucket": upload_info["s3_bucket"],
        "s3_key": upload_info["s3_key"],
        "s3_uri": upload_info["s3_uri"],
        "job_params_uri": job_params_uri,
        "message": upload_info["message"],
        **databricks_info,
    }


@app.post("/api/upload-and-validate")
async def upload_and_validate(file: UploadFile = File(...), limit: int = 20) -> dict[str, Any]:
    if limit < 1:
        raise HTTPException(status_code=400, detail="limit must be at least 1.")

    upload_path = _safe_upload_path(file.filename or "")
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    upload_path.write_bytes(content)

    try:
        detected_mcqs = ingest_mcqs(upload_path)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not read MCQs from uploaded file: {type(exc).__name__}: {exc}",
        ) from exc

    batch_id = _new_batch_id()
    _replace_report_with_empty_batch(batch_id)
    if detected_mcqs:
        try:
            batch_validate(upload_path, limit=limit)
            _stamp_report_batch(batch_id)
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Validation failed for uploaded file: {type(exc).__name__}: {exc}",
            ) from exc
    state.set_current_batch(
        {
            "batch_id": batch_id,
            "user_id": UPLOAD_USER_ID,
            "original_filename": file.filename,
            "gold_path": str(upload_path),
            "gold_row_count": min(len(detected_mcqs), limit),
            "validated": True,
        }
    )

    rows = state.report_rows()
    summary = _summary_from_rows(rows)
    return {
        "source": "uploaded_file",
        "batch_id": batch_id,
        "sheet": upload_path.name,
        "uploaded_filename": file.filename,
        "count": len(rows),
        "total_mcqs": len(detected_mcqs),
        "limit": limit,
        "summary": summary,
        "rows": rows,
        "message": "No valid MCQs found" if not detected_mcqs else "Report ready.",
    }


@app.get("/api/validation-report.csv")
def download_validation_report() -> StreamingResponse:
    rows = state.report_rows()
    if not rows:
        raise HTTPException(status_code=404, detail="No validation report found.")

    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=BATCH_REPORT_COLUMNS, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    buffer.seek(0)

    return StreamingResponse(
        iter([buffer.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="validation_report.csv"'},
    )


@app.post("/api/explain-answer")
def explain_answer(request: AnswerRequest) -> dict[str, Any]:
    selected = normalize_answer(request.selected_answer)
    if selected not in {"A", "B", "C", "D"}:
        raise HTTPException(status_code=400, detail="Selected answer must be A, B, C, or D.")

    mcq = state.get_mcq(request.mcq_id)
    validation = state.get_validation(mcq)
    validation = _normalize_validation_row(validation)
    if validation.get("verdict") == "VALIDATION_FAILED":
        message = (
            "Rate limited — validation not completed"
            if validation.get("error_type") == "RATE_LIMITED"
            else "Validation failed — validation not completed"
        )
        return {
            "mcq_id": str(mcq["mcq_id"]),
            "selected_answer": selected,
            "selected_answer_text": mcq.get("options", {}).get(selected, ""),
            "is_validation_completed": False,
            "is_correct": False,
            "correct_answer": None,
            "correct_answer_text": "",
            "validation_verdict": validation.get("verdict"),
            "validation_confidence": 0.0,
            "error_type": validation.get("error_type"),
            "error": validation.get("error"),
            "why_selected_answer_is_wrong": message,
            "why_correct_answer_is_right": message,
            "clinical_takeaway": "Retry validation after the API limit clears.",
            "ai_reasoning": message,
            "validation_reasoning": validation.get("reasoning", ""),
        }
    correct = _validated_correct_answer(mcq, validation)
    options = mcq.get("options", {})
    explanation = _generate_explanation(
        mcq=mcq,
        selected=selected,
        correct=correct,
        validation=validation,
    )

    return {
        "mcq_id": str(mcq["mcq_id"]),
        "selected_answer": selected,
        "selected_answer_text": options.get(selected, ""),
        "is_validation_completed": True,
        "is_correct": bool(correct and selected == correct),
        "correct_answer": correct,
        "correct_answer_text": options.get(correct, "") if correct else "",
        "validation_verdict": validation.get("verdict", "MEDICAL_UNCERTAIN"),
        "validation_confidence": validation.get("confidence", 0.0),
        "error_type": validation.get("error_type"),
        "error": validation.get("error"),
        "why_selected_answer_is_wrong": explanation["why_selected_answer_is_wrong"],
        "why_correct_answer_is_right": explanation["why_correct_answer_is_right"],
        "clinical_takeaway": explanation["clinical_takeaway"],
        "ai_reasoning": explanation["ai_reasoning"],
        "validation_reasoning": validation.get("reasoning", ""),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("validation_rag.demo_ui:app", host="127.0.0.1", port=8010, reload=True)
