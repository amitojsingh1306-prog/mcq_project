from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

try:
    from .cluster_mcqs import cluster_mcqs, save_clusters
    from .ingest_mcqs import ingest_mcqs
    from .search_reference import query_from_mcq, search_reference_diagnostics
    from .validate_mcq import DEFAULT_MODEL, create_groq_client, normalize_answer_choice, validate_mcq, validate_mcq_pack
except ImportError:  # Allows: python validation_rag/batch_validate.py
    from cluster_mcqs import cluster_mcqs, save_clusters
    from ingest_mcqs import ingest_mcqs
    from search_reference import query_from_mcq, search_reference_diagnostics
    from validate_mcq import DEFAULT_MODEL, create_groq_client, normalize_answer_choice, validate_mcq, validate_mcq_pack


PACKAGE_DIR = Path(__file__).resolve().parent
REPORTS_DIR = PACKAGE_DIR / "reports"
JSONL_PATH = REPORTS_DIR / "results.jsonl"
CACHE_PATH = REPORTS_DIR / "validation_cache.jsonl"
HUMAN_REVIEW_PATH = REPORTS_DIR / "human_review.csv"
ALLOWED_CONCURRENCY = {5, 10, 20}
EVIDENCE_QUALITIES = {"HIGH", "MEDIUM", "LOW"}
VALIDATION_VERDICTS = {"CORRECT", "INCORRECT", "MEDICAL_UNCERTAIN", "VALIDATION_FAILED"}
RETRIEVAL_MISS_CONFIRMED_CORRECT = "RETRIEVAL_MISS_CONFIRMED_CORRECT"
DEFAULT_BAYESIAN_PRIOR_CORRECT = 0.75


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


def _token_count(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def _bool_value(value: Any, default: bool = True) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "yes", "1"}:
            return True
        if normalized in {"false", "no", "0"}:
            return False
    return bool(value)


def _validation_score_percent(verdict: str, confidence: Any) -> float:
    normalized_confidence = _clamp_confidence(confidence)
    normalized_verdict = str(verdict or "").upper()
    if normalized_verdict == "CORRECT":
        score = normalized_confidence * 100
    elif normalized_verdict == "INCORRECT":
        score = (1 - normalized_confidence) * 100
    elif normalized_verdict == "MEDICAL_UNCERTAIN":
        score = normalized_confidence * 100
    else:
        score = 0.0
    return round(max(0.0, min(100.0, score)), 2)


def _validation_score_label(score: Any) -> str:
    try:
        normalized_score = float(score)
    except (TypeError, ValueError):
        normalized_score = 0.0
    if normalized_score >= 80:
        return "Strongly supported"
    if normalized_score >= 50:
        return "Moderately supported / needs review"
    return "High risk of incorrect answer"


def _quality_probability_adjustment(value: Any, weights: dict[str, float]) -> float:
    if value is None:
        return 0.0
    quality = str(value).upper()
    if quality in weights:
        return weights[quality]
    return 0.0


def _clamp_float(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def _support_quality_adjustment(row: dict[str, Any], weights: dict[str, float]) -> float:
    return (
        _quality_probability_adjustment(row.get("evidence_quality"), weights)
        + _quality_probability_adjustment(row.get("retrieval_quality"), weights)
    )


def _risk_score_label(risk_percent: Any) -> str:
    try:
        risk = float(risk_percent)
    except (TypeError, ValueError):
        risk = 100.0
    if risk < 30:
        return "Low risk"
    if risk < 60:
        return "Moderate risk"
    return "High risk"


def _bayesian_prior_correct_probability() -> float:
    raw_prior = os.getenv(
        "BAYESIAN_PRIOR_CORRECT",
        str(DEFAULT_BAYESIAN_PRIOR_CORRECT),
    )
    try:
        prior = float(raw_prior)
    except (TypeError, ValueError):
        prior = DEFAULT_BAYESIAN_PRIOR_CORRECT
    return _clamp_float(prior, 0.01, 0.99)


def _bayesian_posterior_scores(row: dict[str, Any]) -> dict[str, Any]:
    verdict = str(row.get("verdict", "MEDICAL_UNCERTAIN")).upper()
    supported = _bool_value(row.get("supported"), True)
    evidence_quality = str(row.get("evidence_quality") or "LOW").upper()
    retrieval_quality = str(row.get("retrieval_quality") or "LOW").upper()
    error_type = str(row.get("error_type") or "").upper()
    failed = (
        verdict == "VALIDATION_FAILED"
        or error_type == "RATE_LIMITED"
        or bool(row.get("error"))
    )
    strong_evidence = (
        evidence_quality == "HIGH"
        and retrieval_quality == "HIGH"
        and supported
    )

    if failed or verdict == "MEDICAL_UNCERTAIN":
        evidence_likelihood = 0.50
    elif verdict == "CORRECT":
        evidence_likelihood = 0.95 if strong_evidence else 0.85
    elif verdict == "INCORRECT":
        evidence_likelihood = 0.10 if strong_evidence else 0.20
    else:
        evidence_likelihood = 0.50

    prior = _bayesian_prior_correct_probability()
    prior_odds = prior / (1.0 - prior)
    evidence_odds = evidence_likelihood / (1.0 - evidence_likelihood)
    posterior_odds = prior_odds * evidence_odds
    posterior = posterior_odds / (1.0 + posterior_odds)

    if failed or verdict == "MEDICAL_UNCERTAIN":
        posterior = _clamp_float(posterior, 0.40, 0.60)

    posterior_percent = round(posterior * 100.0, 2)
    posterior = round(posterior_percent / 100.0, 4)
    posterior_risk_percent = round(100.0 - posterior_percent, 2)
    return {
        "prior_correct_probability": round(prior, 4),
        "evidence_likelihood": evidence_likelihood,
        "posterior_correct_probability": posterior,
        "posterior_correct_probability_percent": posterior_percent,
        "posterior_risk_percent": posterior_risk_percent,
        "posterior_risk_label": _risk_score_label(posterior_risk_percent),
    }


def _probability_risk_scores(row: dict[str, Any]) -> dict[str, Any]:
    """Estimate answer validity probability from finalized validator signals only."""
    verdict = str(row.get("verdict", "MEDICAL_UNCERTAIN")).upper()
    confidence = _clamp_confidence(row.get("confidence"))
    supported = _bool_value(row.get("supported"), True)
    answer_disagreement = bool(row.get("answer_disagreement"))
    has_error = bool(row.get("error")) or verdict == "VALIDATION_FAILED"

    if verdict == "CORRECT":
        probability = 0.85
        probability += 0.10 * ((confidence - 0.5) / 0.5)
        probability += _support_quality_adjustment(
            row,
            {
                "HIGH": 0.025,
                "MEDIUM": 0.0,
                "LOW": -0.05,
            },
        )
        probability -= 0.05 if not supported else 0.0
        probability -= 0.05 if answer_disagreement else 0.0
        probability -= 0.10 if has_error else 0.0
        probability = _clamp_float(probability, 0.70, 0.99)
    elif verdict == "INCORRECT":
        probability = 0.15
        probability -= 0.10 * confidence
        probability += _support_quality_adjustment(
            row,
            {
                "HIGH": -0.025,
                "MEDIUM": -0.01,
                "LOW": 0.025,
            },
        )
        probability -= 0.05 if supported else 0.0
        probability -= 0.03 if answer_disagreement else 0.0
        probability -= 0.05 if has_error else 0.0
        probability = _clamp_float(probability, 0.01, 0.30)
    elif verdict == "MEDICAL_UNCERTAIN":
        probability = 0.50
        probability += 0.05 * (confidence - 0.5)
        probability += _support_quality_adjustment(
            row,
            {
                "HIGH": 0.01,
                "MEDIUM": 0.005,
                "LOW": -0.005,
            },
        )
        probability += 0.02 if supported else -0.02
        probability -= 0.03 if has_error else 0.0
        probability = _clamp_float(probability, 0.40, 0.60)
    else:
        probability = 0.20
        probability += 0.05 * (confidence - 0.5)
        probability -= 0.05 if has_error else 0.0
        probability = _clamp_float(probability, 0.00, 0.20)

    probability_percent = round(probability * 100.0, 2)
    risk_percent = round(100.0 - probability_percent, 2)
    probability = round(probability_percent / 100.0, 4)
    risk = round(risk_percent / 100.0, 4)
    return {
        "probability_score": probability,
        "probability_score_percent": probability_percent,
        "risk_score": risk,
        "risk_score_percent": risk_percent,
        "risk_score_label": _risk_score_label(risk_percent),
    }


def _review_flag(row: dict[str, Any]) -> bool:
    confidence = _clamp_confidence(row.get("confidence"))
    return (
        str(row.get("verdict", "MEDICAL_UNCERTAIN")).upper() in {"MEDICAL_UNCERTAIN", "VALIDATION_FAILED"}
        or confidence < 0.70
        or float(row.get("validation_score_percent", 0) or 0) < 50
        or bool(row.get("error"))
        or str(row.get("evidence_quality", row.get("retrieval_quality", "LOW"))).upper() == "LOW"
    )


def _finalize_report_row(row: dict[str, Any]) -> dict[str, Any]:
    finalized = dict(row)
    verdict = str(finalized.get("verdict", "MEDICAL_UNCERTAIN")).upper()
    if verdict == "UNCERTAIN":
        verdict = "MEDICAL_UNCERTAIN"
    if finalized.get("error"):
        verdict = "VALIDATION_FAILED"
        finalized["error_type"] = finalized.get("error_type") or _error_type(finalized.get("error"))
    if verdict not in VALIDATION_VERDICTS:
        verdict = "MEDICAL_UNCERTAIN"
    finalized["verdict"] = verdict

    evidence_quality = str(
        finalized.get("evidence_quality", finalized.get("retrieval_quality", "LOW"))
    ).upper()
    if evidence_quality not in EVIDENCE_QUALITIES:
        evidence_quality = "LOW"
    if not finalized.get("evidence") and not finalized.get("error"):
        evidence_quality = "LOW"
        if re.search(r"\b(provided|retrieved|trusted)\s+evidence\b|\bevidence\s+from\b|\bsupported\s+by\s+evidence\b", str(finalized.get("reasoning", "")), re.I):
            finalized["reasoning"] = (
                "No trusted evidence was retrieved for this MCQ, so the answer cannot be "
                "validated from retrieved sources."
            )
    finalized["evidence_quality"] = evidence_quality

    marked_answer = normalize_answer_choice(finalized.get("marked_answer"))
    proposed_answer = normalize_answer_choice(finalized.get("proposed_answer"))
    if marked_answer:
        finalized["marked_answer"] = marked_answer
    if proposed_answer:
        finalized["proposed_answer"] = proposed_answer
    has_trusted_evidence = bool(finalized.get("evidence")) and evidence_quality != "LOW"
    explicit_parsing_failure = not proposed_answer
    uncertain_reason = str(finalized.get("uncertain_reason") or "none").lower()
    model_supported = _bool_value(finalized.get("supported"), True)

    if verdict != "VALIDATION_FAILED":
        if explicit_parsing_failure or not has_trusted_evidence or not model_supported or not marked_answer:
            verdict = "MEDICAL_UNCERTAIN"
            if uncertain_reason == "none":
                uncertain_reason = "weak_evidence"
        elif marked_answer and proposed_answer and marked_answer == proposed_answer:
            verdict = "CORRECT"
            uncertain_reason = "none"
        else:
            verdict = "INCORRECT"
            uncertain_reason = "none"
        finalized["verdict"] = verdict
        finalized["uncertain_reason"] = uncertain_reason

    confidence = _clamp_confidence(finalized.get("confidence"))
    if finalized.get("error"):
        confidence = 0.0
    elif verdict == "MEDICAL_UNCERTAIN" and confidence > 0.60:
        confidence = 0.60
    finalized["confidence"] = confidence
    if verdict == "VALIDATION_FAILED":
        finalized["uncertain_reason"] = "api_error"

    validation_score = _validation_score_percent(verdict, confidence)
    finalized["validation_score_percent"] = validation_score
    finalized["incorrect_risk_percent"] = round(100 - validation_score, 2)
    finalized["validation_score_label"] = _validation_score_label(validation_score)
    finalized.update(_probability_risk_scores(finalized))
    finalized.update(_bayesian_posterior_scores(finalized))

    finalized["model"] = str(finalized.get("model") or DEFAULT_MODEL)
    finalized["input_tokens"] = _token_count(finalized.get("input_tokens")) or _token_count(finalized.get("prompt_tokens"))
    finalized["output_tokens"] = _token_count(finalized.get("output_tokens")) or _token_count(finalized.get("completion_tokens"))
    finalized["reasoning_tokens"] = _token_count(finalized.get("reasoning_tokens"))
    finalized["total_tokens"] = _token_count(finalized.get("total_tokens"))
    if not finalized["total_tokens"]:
        finalized["total_tokens"] = finalized["input_tokens"] + finalized["output_tokens"]
    finalized["prompt_tokens"] = finalized["input_tokens"]
    finalized["completion_tokens"] = finalized["output_tokens"]

    finalized["needs_human_review"] = bool(
        finalized.get("needs_human_review", finalized.get("needs_review", False))
    ) or _review_flag(finalized)
    finalized["needs_review"] = finalized["needs_human_review"]
    return finalized


def _normalize_human_verdict(value: Any) -> str | None:
    if value is None:
        return None
    verdict = str(value).strip().upper()
    return verdict or None


def _load_human_review(path: Path = HUMAN_REVIEW_PATH) -> dict[str, str]:
    if not path.exists():
        return {}

    with path.open("r", newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            return {}
        missing = {"question_id", "human_verdict"} - set(reader.fieldnames)
        if missing:
            missing_fields = ", ".join(sorted(missing))
            raise ValueError(f"{path} is missing required column(s): {missing_fields}")

        review: dict[str, str] = {}
        for row in reader:
            question_id = str(row.get("question_id") or "").strip()
            if not question_id:
                continue
            human_verdict = _normalize_human_verdict(row.get("human_verdict"))
            if not human_verdict:
                continue
            review[question_id] = human_verdict
        return review


def _final_review_status(system_verdict: Any, human_verdict: str | None) -> str:
    normalized_system_verdict = str(system_verdict or "MEDICAL_UNCERTAIN").upper()
    if (
        normalized_system_verdict == "MEDICAL_UNCERTAIN"
        and human_verdict == "CORRECT"
    ):
        return RETRIEVAL_MISS_CONFIRMED_CORRECT
    return human_verdict or normalized_system_verdict


def _merge_human_review(
    rows: list[dict[str, Any]],
    human_review: dict[str, str],
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for row in rows:
        output = dict(row)
        question_id = str(output.get("question_id") or "").strip()
        human_verdict = human_review.get(question_id)
        output["human_verdict"] = human_verdict or ""
        output["human_reviewed"] = bool(human_verdict)
        output["final_review_status"] = _final_review_status(
            output.get("verdict"),
            human_verdict,
        )
        merged.append(output)
    return merged


def _confidence_calibration_warning(rows: list[dict[str, Any]]) -> str | None:
    calibrated_rows = [
        row
        for row in rows
        if not row.get("error") and row.get("confidence") is not None
    ]
    if len(calibrated_rows) < 10:
        return None

    counts: dict[float, int] = {}
    for row in calibrated_rows:
        confidence = round(_clamp_confidence(row.get("confidence")), 2)
        counts[confidence] = counts.get(confidence, 0) + 1

    repeated_confidence, repeated_count = max(counts.items(), key=lambda item: item[1])
    if repeated_count >= 10 and repeated_count / len(calibrated_rows) >= 0.50:
        return (
            "confidence may be poorly calibrated "
            f"(confidence {repeated_confidence:.2f} appears in {repeated_count}/{len(calibrated_rows)} non-error rows)"
        )
    return None


def _report_row(
    mcq: dict[str, Any],
    result: dict[str, Any],
    *,
    cluster_id: str | None = None,
    representative_mcq_id: str | None = None,
    cluster_applied: bool = False,
    similarity_to_representative: float = 1.0,
) -> dict[str, Any]:
    evidence = result.get("evidence", [])
    marked_answer = normalize_answer_choice(mcq.get("marked_answer")) or mcq.get("marked_answer")
    proposed_answer = normalize_answer_choice(result.get("proposed_answer")) or result.get("proposed_answer")
    input_tokens = 0 if cluster_applied else (_token_count(result.get("input_tokens")) or _token_count(result.get("prompt_tokens")))
    output_tokens = 0 if cluster_applied else (_token_count(result.get("output_tokens")) or _token_count(result.get("completion_tokens")))
    reasoning_tokens = 0 if cluster_applied else _token_count(result.get("reasoning_tokens"))
    total_tokens = 0 if cluster_applied else _token_count(result.get("total_tokens"))
    if not total_tokens:
        total_tokens = input_tokens + output_tokens
    answer_disagreement = (
        proposed_answer in {"A", "B", "C", "D"}
        and marked_answer in {"A", "B", "C", "D"}
        and proposed_answer != marked_answer
    )
    row = {
        "mcq_id": str(mcq.get("mcq_id")),
        "question_id": mcq.get("question_id", mcq.get("mcq_id")),
        "validation_batch_id": mcq.get("validation_batch_id"),
        "cache_key": _cache_key(mcq),
        "cluster_id": cluster_id,
        "representative_mcq_id": representative_mcq_id or str(mcq.get("mcq_id")),
        "cluster_applied": cluster_applied,
        "similarity_to_representative": similarity_to_representative,
        "question": mcq.get("question"),
        "marked_answer": marked_answer,
        "proposed_answer": proposed_answer,
        "answer_disagreement": answer_disagreement,
        "verdict": result.get("verdict"),
        "supported": _bool_value(result.get("supported"), True),
        "confidence": result.get("confidence"),
        "model": result.get("model", DEFAULT_MODEL),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
        "prompt_tokens": input_tokens,
        "completion_tokens": output_tokens,
        "total_tokens": total_tokens,
        "evidence_quality": result.get("evidence_quality", result.get("retrieval_quality", "LOW")),
        "retrieval_quality": result.get("retrieval_quality", result.get("evidence_quality", "LOW")),
        "uncertain_reason": result.get("uncertain_reason"),
        "error_type": result.get("error_type"),
        "needs_human_review": result.get("needs_human_review", result.get("needs_review")),
        "needs_review": result.get("needs_review", result.get("needs_human_review")),
        "reasoning": result.get("reasoning"),
        "evidence": evidence,
        "error": result.get("error"),
        "evidence_sources": "; ".join(
            f"{item.get('source')}#{item.get('chunk_id')}" for item in evidence
        ),
    }
    return _finalize_report_row(row)


def _cache_key(mcq: dict[str, Any]) -> str:
    options = mcq.get("options", {})
    text = "\n".join(
        [
            str(mcq.get("question", "")).strip().lower(),
            str(options.get("A", "")).strip().lower(),
            str(options.get("B", "")).strip().lower(),
            str(options.get("C", "")).strip().lower(),
            str(options.get("D", "")).strip().lower(),
            str(normalize_answer_choice(mcq.get("marked_answer")) or mcq.get("marked_answer", "")).strip().upper(),
        ]
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _csv_row(row: dict[str, Any]) -> dict[str, Any]:
    output = dict(row)
    output["evidence"] = json.dumps(output.get("evidence", []), ensure_ascii=False)
    return output


def _has_answer_disagreement(row: dict[str, Any]) -> bool:
    marked_answer = normalize_answer_choice(row.get("marked_answer"))
    proposed_answer = normalize_answer_choice(row.get("proposed_answer"))
    return (
        proposed_answer in {"A", "B", "C", "D"}
        and marked_answer in {"A", "B", "C", "D"}
        and proposed_answer != marked_answer
    )


def _count_verdict(summary: dict[str, Any], row: dict[str, Any]) -> None:
    summary["total"] += 1
    verdict = str(row.get("verdict", "MEDICAL_UNCERTAIN")).lower()
    if verdict == "medical_uncertain":
        summary["uncertain"] += 1
    elif verdict in {"correct", "incorrect", "validation_failed"}:
        summary[verdict] += 1
    else:
        summary["uncertain"] += 1
    if row.get("error_type") == "RATE_LIMITED":
        summary["rate_limited"] += 1

    if row.get("answer_disagreement") or _has_answer_disagreement(row):
        summary["answer_disagreements"] += 1
        if len(summary["answer_disagreement_examples"]) < 10:
            summary["answer_disagreement_examples"].append(
                {
                    "mcq_id": row.get("mcq_id"),
                    "marked_answer": row.get("marked_answer"),
                    "proposed_answer": row.get("proposed_answer"),
                    "verdict": row.get("verdict"),
                    "question": row.get("question"),
                }
            )


def _add_token_summary(summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    total_input = sum(_token_count(row.get("input_tokens")) for row in rows)
    total_output = sum(_token_count(row.get("output_tokens")) for row in rows)
    total_reasoning = sum(_token_count(row.get("reasoning_tokens")) for row in rows)
    total = sum(_token_count(row.get("total_tokens")) for row in rows)
    completed = len(rows)
    summary["total_input_tokens"] = total_input
    summary["total_output_tokens"] = total_output
    summary["total_reasoning_tokens"] = total_reasoning
    summary["total_tokens"] = total
    summary["average_input_tokens_per_mcq"] = round(total_input / completed, 2) if completed else 0.0
    summary["average_output_tokens_per_mcq"] = round(total_output / completed, 2) if completed else 0.0
    summary["average_reasoning_tokens_per_mcq"] = round(total_reasoning / completed, 2) if completed else 0.0
    summary["average_total_tokens_per_mcq"] = round(total / completed, 2) if completed else 0.0
    summary["total_prompt_tokens"] = total_input
    summary["total_completion_tokens"] = total_output
    summary["average_prompt_tokens_per_mcq"] = summary["average_input_tokens_per_mcq"]
    summary["average_completion_tokens_per_mcq"] = summary["average_output_tokens_per_mcq"]


def _add_validation_score_summary(summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    scores = [
        float(row.get("validation_score_percent", 0) or 0)
        for row in rows
    ]
    summary["average_validation_score_percent"] = (
        round(sum(scores) / len(scores), 2) if scores else 0.0
    )
    below_50_rows = [
        row for row in rows if float(row.get("validation_score_percent", 0) or 0) < 50
    ]
    summary["validation_score_below_50_count"] = len(below_50_rows)
    below_50_by_verdict = {verdict: 0 for verdict in sorted(VALIDATION_VERDICTS)}
    for row in below_50_rows:
        verdict = str(row.get("verdict", "MEDICAL_UNCERTAIN")).upper()
        if verdict not in below_50_by_verdict:
            below_50_by_verdict[verdict] = 0
        below_50_by_verdict[verdict] += 1
    summary["validation_score_below_50_by_verdict"] = below_50_by_verdict


def _add_probability_score_summary(summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    scores = [
        float(row.get("probability_score_percent", 0) or 0)
        for row in rows
    ]
    summary["average_probability_score_percent"] = (
        round(sum(scores) / len(scores), 2) if scores else 0.0
    )
    summary["risk_score_above_50_count"] = sum(
        1 for row in rows if float(row.get("risk_score_percent", 0) or 0) > 50
    )


def _mcq_by_id(mcqs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(mcq.get("mcq_id")): mcq for mcq in mcqs}


def _load_jsonl_rows(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return rows

    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            mcq_id = row.get("mcq_id")
            if mcq_id is not None:
                rows[str(mcq_id)] = row
    return rows


def _load_cache(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            cache_key = row.get("cache_key")
            if cache_key:
                rows[str(cache_key)] = row
    return rows


def _append_jsonl_rows(handle: Any, rows: list[dict[str, Any]]) -> None:
    for row in rows:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    handle.flush()


def _append_cache_rows(rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with CACHE_PATH.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _result_from_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "verdict": row.get("verdict", "MEDICAL_UNCERTAIN"),
        "proposed_answer": row.get("proposed_answer"),
        "confidence": row.get("confidence", 0.0),
        "reasoning": row.get("reasoning", ""),
        "evidence": row.get("evidence", []),
        "supported": _bool_value(row.get("supported"), True),
        "evidence_quality": row.get("evidence_quality", row.get("retrieval_quality", "LOW")),
        "retrieval_quality": row.get("retrieval_quality", "LOW"),
        "uncertain_reason": row.get("uncertain_reason"),
        "error_type": row.get("error_type"),
        "needs_human_review": row.get("needs_human_review", row.get("needs_review")),
        "needs_review": row.get("needs_review", row.get("needs_human_review")),
        "model": row.get("model", DEFAULT_MODEL),
        "input_tokens": row.get("input_tokens", row.get("prompt_tokens", 0)),
        "output_tokens": row.get("output_tokens", row.get("completion_tokens", 0)),
        "reasoning_tokens": row.get("reasoning_tokens", 0),
        "prompt_tokens": row.get("prompt_tokens", 0),
        "completion_tokens": row.get("completion_tokens", 0),
        "total_tokens": row.get("total_tokens", 0),
        "error": row.get("error"),
    }


def _validation_task(
    task: dict[str, Any],
    *,
    client: Any,
    max_retries: int,
    evidence_k: int,
) -> list[dict[str, Any]]:
    result = validate_mcq(task["mcq"], k=evidence_k, client=client, max_retries=max_retries)
    rows: list[dict[str, Any]] = []
    for output in task["outputs"]:
        rows.append(
            _report_row(
                output["mcq"],
                result,
                cluster_id=output["cluster_id"],
                representative_mcq_id=output["representative_mcq_id"],
                cluster_applied=output["cluster_applied"],
                similarity_to_representative=output["similarity_to_representative"],
            )
        )
    return rows


def _packed_validation_task(
    tasks: list[dict[str, Any]],
    *,
    client: Any,
    max_retries: int,
    evidence_k: int,
) -> list[dict[str, Any]]:
    representatives = [task["mcq"] for task in tasks]
    results_by_id = validate_mcq_pack(
        representatives,
        k=evidence_k,
        client=client,
        max_retries=max_retries,
    )
    rows: list[dict[str, Any]] = []
    for task in tasks:
        mcq_id = str(task["mcq"].get("mcq_id"))
        result = results_by_id.get(
            mcq_id,
            {
                "verdict": "VALIDATION_FAILED",
                "proposed_answer": None,
                "supported": False,
                "confidence": 0.0,
                "reasoning": "Packed response did not include this MCQ.",
                "evidence": [],
                "evidence_quality": "LOW",
                "retrieval_quality": "LOW",
                "model": DEFAULT_MODEL,
                "input_tokens": 0,
                "output_tokens": 0,
                "reasoning_tokens": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "uncertain_reason": "api_error",
                "error_type": "API_ERROR",
                "needs_human_review": True,
                "needs_review": True,
                "error": "missing_packed_result",
            },
        )
        for output in task["outputs"]:
            rows.append(
                _report_row(
                    output["mcq"],
                    result,
                    cluster_id=output["cluster_id"],
                    representative_mcq_id=output["representative_mcq_id"],
                    cluster_applied=output["cluster_applied"],
                    similarity_to_representative=output["similarity_to_representative"],
                )
            )
    return rows


def _pack_tasks(tasks: list[dict[str, Any]], pack_size: int) -> list[list[dict[str, Any]]]:
    return [tasks[index : index + pack_size] for index in range(0, len(tasks), pack_size)]


def _build_tasks(
    mcqs: list[dict[str, Any]],
    *,
    use_clustering: bool,
    cluster_threshold: float,
    max_cluster_size: int,
    completed: dict[str, dict[str, Any]],
    summary: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    mcqs_by_id = _mcq_by_id(mcqs)

    if use_clustering:
        clusters = cluster_mcqs(mcqs, threshold=cluster_threshold, max_cluster_size=max_cluster_size)
    else:
        clusters = [
            {
                "cluster_id": f"C{index + 1:06d}",
                "representative_mcq_id": str(mcq.get("mcq_id")),
                "member_mcq_ids": [str(mcq.get("mcq_id"))],
                "representative_question": mcq.get("question", ""),
                "size": 1,
                "similarities": {str(mcq.get("mcq_id")): 1.0},
            }
            for index, mcq in enumerate(mcqs)
        ]

    save_clusters(clusters)
    tasks: list[dict[str, Any]] = []
    precomputed_rows: list[dict[str, Any]] = []

    for cluster in clusters:
        representative_id = str(cluster["representative_mcq_id"])
        representative = mcqs_by_id[representative_id]
        similarities = cluster.get("similarities", {})
        outputs_for_rep_call: list[dict[str, Any]] = []

        for raw_member_id in cluster["member_mcq_ids"]:
            member_id = str(raw_member_id)
            if member_id in completed:
                continue

            member = mcqs_by_id[member_id]
            similarity = float(similarities.get(member_id, 0.0))
            cluster_applied = (
                use_clustering
                and member_id != representative_id
                and similarity >= cluster_threshold
            )

            if member_id == representative_id or cluster_applied:
                outputs_for_rep_call.append(
                    {
                        "mcq": member,
                        "cluster_id": cluster["cluster_id"],
                        "representative_mcq_id": representative_id,
                        "cluster_applied": cluster_applied,
                        "similarity_to_representative": similarity,
                    }
                )
            else:
                tasks.append(
                    {
                        "mcq": member,
                        "outputs": [
                            {
                                "mcq": member,
                                "cluster_id": cluster["cluster_id"],
                                "representative_mcq_id": representative_id,
                                "cluster_applied": False,
                                "similarity_to_representative": similarity,
                            }
                        ],
                    }
                )

        if not outputs_for_rep_call:
            continue

        if representative_id in completed:
            representative_result = _result_from_row(completed[representative_id])
            for output in outputs_for_rep_call:
                if output["mcq"].get("mcq_id") == representative_id:
                    continue
                if output["cluster_applied"]:
                    row = _report_row(
                        output["mcq"],
                        representative_result,
                        cluster_id=output["cluster_id"],
                        representative_mcq_id=output["representative_mcq_id"],
                        cluster_applied=True,
                        similarity_to_representative=output["similarity_to_representative"],
                    )
                    completed[str(output["mcq"].get("mcq_id"))] = row
                    precomputed_rows.append(row)
                    summary["groq_calls_saved"] += 1
            continue

        tasks.append({"mcq": representative, "outputs": outputs_for_rep_call})

    return tasks, clusters, precomputed_rows


def _print_progress(
    *,
    processed: int,
    total: int,
    started_at: float,
    initial_completed: int,
    actual_calls: int,
    saved_calls: int,
) -> None:
    elapsed = time.perf_counter() - started_at
    newly_processed = max(1, processed - initial_completed)
    avg = elapsed / newly_processed
    remaining = max(0, total - processed)
    eta = remaining * avg
    print(
        f"progress: {processed}/{total} | elapsed: {elapsed:.1f}s | "
        f"avg: {avg:.2f}s/MCQ | remaining: {eta:.1f}s | "
        f"Groq calls: {actual_calls} | saved: {saved_calls}",
        flush=True,
    )


def _write_summary_markdown(
    *,
    mcq_file: str | Path,
    summary: dict[str, Any],
    rows: list[dict[str, Any]],
) -> Path:
    error_count = sum(1 for row in rows if row.get("error"))
    no_evidence_count = sum(1 for row in rows if not row.get("evidence"))
    completed = summary.get("total", 0)
    target = summary.get("target_mcqs", completed)
    completion = (completed / target * 100) if target else 0.0
    path = REPORTS_DIR / "summary.md"
    lines = [
        "# Validation Report Summary",
        "",
        f"- Input file: `{mcq_file}`",
        f"- MCQs targeted: {target}",
        f"- MCQs completed: {completed} ({completion:.1f}%)",
        f"- Correct: {summary.get('correct', 0)}",
        f"- Incorrect: {summary.get('incorrect', 0)}",
        f"- Medical Uncertain: {summary.get('uncertain', 0)}",
        f"- Rate Limited / Failed: {summary.get('validation_failed', 0)}",
        f"- Rate Limited: {summary.get('rate_limited', 0)}",
        f"- Answer disagreements: {summary.get('answer_disagreements', 0)}",
        f"- Average validation score percent: {summary.get('average_validation_score_percent', 0)}",
        f"- Average probability score percent: {summary.get('average_probability_score_percent', 0)}",
        f"- Rows below 50% validation score: {summary.get('validation_score_below_50_count', 0)}",
        f"- Rows above 50% risk score: {summary.get('risk_score_above_50_count', 0)}",
        f"- Needs human review: {sum(1 for row in rows if row.get('needs_human_review'))}",
        f"- Rows with errors: {error_count}",
        f"- Rows with no retrieved evidence: {no_evidence_count}",
        f"- Resumed existing rows: {summary.get('resumed_existing_results', 0)}",
        f"- Requests sent this run: {summary.get('requests_sent', 0)}",
        f"- Runtime seconds: {summary.get('actual_runtime_seconds', 0)}",
        f"- Average seconds per MCQ: {summary.get('avg_seconds_per_mcq', 0)}",
        "",
        "## Token Usage",
        "",
        f"- Total Input Tokens: {summary.get('total_input_tokens', 0)}",
        f"- Total Output Tokens: {summary.get('total_output_tokens', 0)}",
        f"- Total Reasoning Tokens: {summary.get('total_reasoning_tokens', 0)}",
        f"- Total Tokens: {summary.get('total_tokens', 0)}",
        f"- Average Input Tokens per MCQ: {summary.get('average_input_tokens_per_mcq', 0)}",
        f"- Average Output Tokens per MCQ: {summary.get('average_output_tokens_per_mcq', 0)}",
        f"- Average Reasoning Tokens per MCQ: {summary.get('average_reasoning_tokens_per_mcq', 0)}",
        f"- Average Tokens per MCQ: {summary.get('average_total_tokens_per_mcq', 0)}",
        "",
        "## Output Files",
        "",
        f"- JSONL checkpoint: `{JSONL_PATH}`",
        f"- JSON report: `{REPORTS_DIR / 'results.json'}`",
        f"- CSV report: `{REPORTS_DIR / 'results.csv'}`",
        "",
        "## Notes",
        "",
        "- The Excel `Explanation` column is not used as evidence.",
        "- Default validation is one MCQ per Groq request for report quality.",
        "- `--resume` can continue an interrupted run from `results.jsonl`.",
    ]
    below_50_by_verdict = summary.get("validation_score_below_50_by_verdict", {})
    if below_50_by_verdict:
        lines.extend(["", "## Rows Below 50% By Verdict", ""])
        for verdict in sorted(below_50_by_verdict):
            lines.append(f"- {verdict}: {below_50_by_verdict.get(verdict, 0)}")
    examples = summary.get("answer_disagreement_examples", [])
    if examples:
        lines.extend(["", "## Answer Disagreement Examples", ""])
        for example in examples:
            lines.append(
                "- "
                f"MCQ {example.get('mcq_id')}: marked {example.get('marked_answer')}, "
                f"proposed {example.get('proposed_answer')}, verdict {example.get('verdict')} - "
                f"{example.get('question')}"
            )
    if summary.get("warnings"):
        lines.extend(["", "## Warnings", ""])
        for warning in summary["warnings"]:
            lines.append(f"- {warning}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _uncertain_stage(row: dict[str, Any], diagnostics: dict[str, Any]) -> str:
    if _token_count(diagnostics.get("raw_result_count")) == 0:
        return "retrieval"
    if _token_count(diagnostics.get("trusted_result_count")) == 0:
        return "trusted_filtering"
    if _token_count(diagnostics.get("final_evidence_count")) == 0:
        return "evidence_extraction"
    if not row.get("proposed_answer") or not _bool_value(row.get("supported"), True):
        return "llm_support_decision"
    if str(row.get("evidence_quality", "LOW")).upper() == "LOW":
        return "llm_support_decision"
    return "verdict_derivation"


def _write_uncertain_diagnostics(
    mcqs: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    *,
    evidence_k: int,
) -> dict[str, str]:
    rows_by_id = {str(row.get("mcq_id")): row for row in rows}
    diagnostics_rows: list[dict[str, Any]] = []
    for mcq in mcqs:
        row = rows_by_id.get(str(mcq.get("mcq_id")))
        if not row or str(row.get("verdict", "")).upper() != "MEDICAL_UNCERTAIN":
            continue
        query = query_from_mcq(mcq)
        diagnostics = search_reference_diagnostics(query, k=evidence_k)
        evidence = row.get("evidence") or []
        diagnostics_rows.append(
            {
                "mcq_id": row.get("mcq_id"),
                "question_id": row.get("question_id"),
                "validation_batch_id": row.get("validation_batch_id"),
                "question": row.get("question"),
                "search_query": query,
                "request_url": diagnostics.get("request_url"),
                "raw_result_count": diagnostics.get("raw_result_count", 0),
                "trusted_result_count": diagnostics.get("trusted_result_count", 0),
                "final_evidence_count": len(evidence),
                "diagnostic_final_evidence_count": diagnostics.get("final_evidence_count", 0),
                "retrieval_source": diagnostics.get("retrieval_source", "none"),
                "uncertain_reason": row.get("uncertain_reason"),
                "pipeline_stage": _uncertain_stage(row, diagnostics),
                "supported": row.get("supported"),
                "proposed_answer": row.get("proposed_answer"),
                "evidence_quality": row.get("evidence_quality"),
                "retrieval_quality": row.get("retrieval_quality"),
                "reasoning": row.get("reasoning"),
                "evidence_sources": row.get("evidence_sources"),
            }
        )

    json_path = REPORTS_DIR / "uncertain_diagnostics.json"
    csv_path = REPORTS_DIR / "uncertain_diagnostics.csv"
    json_path.write_text(json.dumps(diagnostics_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    fieldnames = [
        "mcq_id",
        "question_id",
        "validation_batch_id",
        "question",
        "search_query",
        "request_url",
        "raw_result_count",
        "trusted_result_count",
        "final_evidence_count",
        "diagnostic_final_evidence_count",
        "retrieval_source",
        "uncertain_reason",
        "pipeline_stage",
        "supported",
        "proposed_answer",
        "evidence_quality",
        "retrieval_quality",
        "reasoning",
        "evidence_sources",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(diagnostics_rows)
    return {"json": str(json_path), "csv": str(csv_path)}


def batch_validate(
    mcq_file: str | Path,
    limit: int | None = None,
    *,
    use_clustering: bool = False,
    cluster_threshold: float = 0.90,
    max_cluster_size: int = 20,
    concurrency: int = 5,
    resume: bool = False,
    benchmark: bool = False,
    max_retries: int = 3,
    packed_mode: bool = False,
    pack_size: int = 10,
    use_cache: bool = False,
    evidence_k: int = 3,
) -> dict[str, Any]:
    if concurrency not in ALLOWED_CONCURRENCY:
        raise ValueError("--concurrency must be one of: 5, 10, 20")
    if pack_size < 1:
        raise ValueError("--pack-size must be at least 1")

    started_at = time.perf_counter()
    all_mcqs = ingest_mcqs(mcq_file)
    mcqs = all_mcqs[:limit] if limit is not None else all_mcqs
    target_ids = {str(mcq.get("mcq_id")) for mcq in mcqs}

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    completed = _load_jsonl_rows(JSONL_PATH) if resume else {}
    completed = {
        mcq_id: row for mcq_id, row in completed.items() if mcq_id in target_ids
    }
    if use_cache and not use_clustering:
        cache = _load_cache(CACHE_PATH)
        for mcq in mcqs:
            mcq_id = str(mcq.get("mcq_id"))
            if mcq_id in completed:
                continue
            cached = cache.get(_cache_key(mcq))
            if cached:
                row = dict(cached)
                row.update(
                    {
                        "mcq_id": mcq_id,
                        "cluster_id": None,
                        "representative_mcq_id": mcq_id,
                        "cluster_applied": False,
                        "similarity_to_representative": 1.0,
                        "question": mcq.get("question"),
                        "question_id": mcq.get("question_id", mcq_id),
                        "validation_batch_id": mcq.get("validation_batch_id"),
                        "marked_answer": mcq.get("marked_answer"),
                    }
                )
                completed[mcq_id] = row
    if not resume and JSONL_PATH.exists():
        JSONL_PATH.unlink()

    summary: dict[str, Any] = {
        "total": 0,
        "correct": 0,
        "incorrect": 0,
        "uncertain": 0,
        "validation_failed": 0,
        "rate_limited": 0,
        "answer_disagreements": 0,
        "answer_disagreement_examples": [],
        "number_of_clusters": len(mcqs),
        "groq_calls_saved": 0,
        "actual_groq_calls_made": 0,
        "requests_sent": 0,
        "packed_mode": packed_mode,
        "pack_size": pack_size if packed_mode else 1,
        "resumed_existing_results": len(completed),
        "target_mcqs": len(mcqs),
        "evidence_k": evidence_k,
        "cache_enabled": use_cache,
    }

    loaded_completed_ids = set(completed)
    tasks, clusters, precomputed_rows = _build_tasks(
        mcqs,
        use_clustering=use_clustering,
        cluster_threshold=cluster_threshold,
        max_cluster_size=max_cluster_size,
        completed=completed,
        summary=summary,
    )
    summary["number_of_clusters"] = len(clusters)

    rows_by_id = dict(completed)
    processed = len(rows_by_id)
    initial_completed = processed
    next_progress_at = ((processed // 10) + 1) * 10
    client = create_groq_client() if tasks else None

    with JSONL_PATH.open("a", encoding="utf-8") as jsonl_handle:
        if precomputed_rows:
            _append_jsonl_rows(
                jsonl_handle,
                [
                    row
                    for row in precomputed_rows
                    if str(row.get("mcq_id")) not in loaded_completed_ids
                ],
            )

        work_units = _pack_tasks(tasks, pack_size) if packed_mode else [[task] for task in tasks]
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = {}
            for unit in work_units:
                if packed_mode:
                    future = executor.submit(
                        _packed_validation_task,
                        unit,
                        client=client,
                        max_retries=max_retries,
                        evidence_k=evidence_k,
                    )
                else:
                    future = executor.submit(
                        _validation_task,
                        unit[0],
                        client=client,
                        max_retries=max_retries,
                        evidence_k=evidence_k,
                    )
                futures[future] = unit
            for future in as_completed(futures):
                unit = futures[future]
                try:
                    rows = future.result()
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    fallback = {
                        "verdict": "VALIDATION_FAILED",
                        "proposed_answer": None,
                        "supported": False,
                        "confidence": 0.0,
                        "reasoning": (
                            "Validation task failed before a reliable Groq result "
                            f"could be recorded. Error: {type(exc).__name__}: {exc}"
                        ),
                        "evidence": [],
                        "evidence_quality": "LOW",
                        "retrieval_quality": "LOW",
                        "model": DEFAULT_MODEL,
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "reasoning_tokens": 0,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                        "uncertain_reason": "api_error",
                        "error_type": _error_type(error),
                        "needs_human_review": True,
                        "needs_review": True,
                        "error": error,
                    }
                    rows = []
                    for task in unit:
                        rows.extend(
                            _report_row(
                                output["mcq"],
                                fallback,
                                cluster_id=output["cluster_id"],
                                representative_mcq_id=output["representative_mcq_id"],
                                cluster_applied=False,
                                similarity_to_representative=output["similarity_to_representative"],
                            )
                            for output in task["outputs"]
                        )
                summary["actual_groq_calls_made"] += 1
                summary["requests_sent"] += 1
                summary["groq_calls_saved"] += sum(
                    1 for row in rows if row.get("cluster_applied")
                )
                if packed_mode:
                    summary["groq_calls_saved"] += max(0, len(unit) - 1)

                fresh_rows = [
                    row for row in rows if str(row.get("mcq_id")) not in rows_by_id
                ]
                for row in fresh_rows:
                    rows_by_id[str(row["mcq_id"])] = row
                _append_jsonl_rows(jsonl_handle, fresh_rows)
                if use_cache:
                    _append_cache_rows(fresh_rows)

                processed = len(rows_by_id)
                while processed >= next_progress_at:
                    _print_progress(
                        processed=processed,
                        total=len(mcqs),
                        started_at=started_at,
                        initial_completed=initial_completed,
                        actual_calls=summary["actual_groq_calls_made"],
                        saved_calls=summary["groq_calls_saved"],
                    )
                    next_progress_at += 10

    ordered_rows = [
        _finalize_report_row(rows_by_id[str(mcq.get("mcq_id"))])
        for mcq in mcqs
        if str(mcq.get("mcq_id")) in rows_by_id
    ]
    human_review = _load_human_review()
    ordered_rows = _merge_human_review(ordered_rows, human_review)
    diagnostics_paths = _write_uncertain_diagnostics(mcqs, ordered_rows, evidence_k=evidence_k)
    for row in ordered_rows:
        _count_verdict(summary, row)
    _add_token_summary(summary, ordered_rows)
    _add_validation_score_summary(summary, ordered_rows)
    _add_probability_score_summary(summary, ordered_rows)

    confidence_warning = _confidence_calibration_warning(ordered_rows)
    if confidence_warning:
        summary.setdefault("warnings", []).append(confidence_warning)
        warnings.warn(confidence_warning, RuntimeWarning, stacklevel=2)
    if (
        summary.get("total", 0) > 0
        and summary.get("validation_failed", 0) / summary["total"] > 0.50
        and summary.get("rate_limited", 0) > 0
    ):
        summary.setdefault("warnings", []).append(
            "Most validations could not be completed due to API rate limits."
        )

    elapsed_seconds = time.perf_counter() - started_at
    summary["actual_runtime_seconds"] = round(elapsed_seconds, 2)
    summary["avg_seconds_per_mcq"] = round(elapsed_seconds / len(mcqs), 4) if mcqs else 0.0
    summary["mcqs_per_minute"] = round((len(mcqs) / elapsed_seconds) * 60, 2) if elapsed_seconds > 0 else 0.0

    json_path = REPORTS_DIR / "results.json"
    csv_path = REPORTS_DIR / "results.csv"
    json_path.write_text(
        json.dumps(
            {
                "summary": summary,
                "results": ordered_rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    fieldnames = [
        "mcq_id",
        "question_id",
        "validation_batch_id",
        "cache_key",
        "cluster_id",
        "representative_mcq_id",
        "cluster_applied",
        "similarity_to_representative",
        "question",
        "marked_answer",
        "proposed_answer",
        "answer_disagreement",
        "verdict",
        "supported",
        "confidence",
        "validation_score_percent",
        "incorrect_risk_percent",
        "validation_score_label",
        "probability_score",
        "probability_score_percent",
        "risk_score",
        "risk_score_percent",
        "risk_score_label",
        "prior_correct_probability",
        "evidence_likelihood",
        "posterior_correct_probability",
        "posterior_correct_probability_percent",
        "posterior_risk_percent",
        "posterior_risk_label",
        "model",
        "input_tokens",
        "output_tokens",
        "reasoning_tokens",
        "total_tokens",
        "prompt_tokens",
        "completion_tokens",
        "evidence_quality",
        "retrieval_quality",
        "uncertain_reason",
        "error_type",
        "needs_human_review",
        "needs_review",
        "human_verdict",
        "human_reviewed",
        "final_review_status",
        "reasoning",
        "evidence",
        "error",
        "evidence_sources",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(_csv_row(row) for row in ordered_rows)

    summary_path = _write_summary_markdown(
        mcq_file=mcq_file,
        summary=summary,
        rows=ordered_rows,
    )
    summary["summary_report"] = str(summary_path)
    summary["uncertain_diagnostics"] = diagnostics_paths
    json_path.write_text(
        json.dumps(
            {
                "summary": summary,
                "results": ordered_rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    if benchmark:
        print(f"benchmark total runtime: {summary['actual_runtime_seconds']}s")
        print(f"benchmark avg seconds per MCQ: {summary['avg_seconds_per_mcq']}")
        print(f"benchmark MCQs per minute: {summary['mcqs_per_minute']}")
        print(f"benchmark requests sent: {summary['requests_sent']}")
        print(f"benchmark MCQs validated: {summary['total']}")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate MCQs with Excel-derived RAG context.")
    parser.add_argument("mcq_file", help="Path to an MCQ xlsx/csv/json file.")
    parser.add_argument("--limit", type=int, default=None, help="Validate only the first N MCQs.")
    parser.add_argument("--use-clustering", action="store_true", help="Validate high-similarity clusters once.")
    parser.add_argument("--cluster-threshold", type=float, default=0.90)
    parser.add_argument("--max-cluster-size", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=5, choices=sorted(ALLOWED_CONCURRENCY))
    parser.add_argument("--resume", action="store_true", help="Skip MCQ IDs already present in results.jsonl.")
    parser.add_argument("--benchmark", action="store_true", help="Print measured benchmark metrics.")
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--evidence-k", type=int, default=3, help="Number of retrieved reference rows per MCQ.")
    parser.add_argument("--use-cache", action="store_true", help="Reuse prior validation results by normalized MCQ hash.")
    parser.add_argument("--packed-mode", action="store_true", help="Validate multiple MCQs per Groq request.")
    parser.add_argument("--pack-size", type=int, default=10, help="MCQs per packed Groq request.")
    parser.add_argument(
        "--benchmark-pack-sizes",
        action="store_true",
        help="Run measured packed benchmarks for pack sizes 1, 5, and 10.",
    )
    args = parser.parse_args()

    if args.benchmark_pack_sizes:
        for size in (1, 5, 10):
            print(f"\nbenchmarking pack-size {size}")
            summary = batch_validate(
                args.mcq_file,
                args.limit,
                use_clustering=args.use_clustering,
                cluster_threshold=args.cluster_threshold,
                max_cluster_size=args.max_cluster_size,
                concurrency=args.concurrency,
                resume=False,
                benchmark=False,
                max_retries=args.max_retries,
                packed_mode=size > 1,
                pack_size=size,
                use_cache=False,
                evidence_k=args.evidence_k,
            )
            print(f"pack-size: {size}")
            print(f"requests sent: {summary['requests_sent']}")
            print(f"MCQs validated: {summary['total']}")
            print(f"avg seconds per MCQ: {summary['avg_seconds_per_mcq']}")
        return

    summary = batch_validate(
        args.mcq_file,
        args.limit,
        use_clustering=args.use_clustering,
        cluster_threshold=args.cluster_threshold,
        max_cluster_size=args.max_cluster_size,
        concurrency=args.concurrency,
        resume=args.resume,
        benchmark=args.benchmark,
        max_retries=args.max_retries,
        packed_mode=args.packed_mode,
        pack_size=args.pack_size,
        use_cache=args.use_cache,
        evidence_k=args.evidence_k,
    )
    print(f"total: {summary['total']}")
    print(f"correct: {summary['correct']}")
    print(f"incorrect: {summary['incorrect']}")
    print(f"medical uncertain: {summary['uncertain']}")
    print(f"validation failed: {summary['validation_failed']}")
    print(f"rate limited: {summary['rate_limited']}")
    print(f"answer disagreements: {summary['answer_disagreements']}")
    if summary["answer_disagreement_examples"]:
        print("answer disagreement examples:")
        for example in summary["answer_disagreement_examples"][:5]:
            print(
                f"- MCQ {example['mcq_id']}: marked {example['marked_answer']} "
                f"vs proposed {example['proposed_answer']} ({example['verdict']})"
            )
    for warning in summary.get("warnings", []):
        print(f"warning: {warning}")
    print(f"number of clusters: {summary['number_of_clusters']}")
    print(f"Groq calls saved: {summary['groq_calls_saved']}")
    print(f"actual Groq calls made: {summary['actual_groq_calls_made']}")
    print(f"requests sent: {summary['requests_sent']}")
    print(f"MCQs validated: {summary['total']}")
    print(f"total runtime: {summary['actual_runtime_seconds']}s")
    print(f"avg seconds per MCQ: {summary['avg_seconds_per_mcq']}")
    print(f"MCQs per minute: {summary['mcqs_per_minute']}")
    print(f"summary report: {summary['summary_report']}")


if __name__ == "__main__":
    main()
