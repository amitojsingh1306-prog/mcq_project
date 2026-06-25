from __future__ import annotations

import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from groq import Groq

try:
    from .search_reference import query_from_mcq, retrieval_quality, search_reference
except ImportError:  # Allows: python validation_rag/validate_mcq.py
    from search_reference import query_from_mcq, retrieval_quality, search_reference


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
DEFAULT_MODEL = GROQ_MODEL
EVIDENCE_QUALITIES = {"HIGH", "MEDIUM", "LOW"}
VALIDATION_VERDICTS = {"CORRECT", "INCORRECT", "MEDICAL_UNCERTAIN", "VALIDATION_FAILED"}
UNCERTAIN_REASONS = {
    "none",
    "weak_evidence",
    "ambiguous_question",
    "contradictory_evidence",
    "api_error",
}


def normalize_answer_choice(value: Any) -> str | None:
    """Normalize MCQ answer labels such as '(C)' or 'Option C' to 'C'."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    normalized = re.sub(r"\s+", " ", text).strip()
    direct = normalized.strip(" \t\r\n.()[]{}:;-").upper()
    if direct in {"A", "B", "C", "D"}:
        return direct

    match = re.match(
        r"^(?:option|choice|answer|ans|marked answer|selected answer)\s*[:\-]?\s*[\(\[]?\s*([A-D])\s*[\)\].]?$",
        normalized,
        re.I,
    )
    if match:
        return match.group(1).upper()

    return None
MEDICAL_STOPWORDS = {
    "about",
    "above",
    "after",
    "answer",
    "best",
    "case",
    "cause",
    "choice",
    "common",
    "correct",
    "diagnosis",
    "does",
    "each",
    "following",
    "given",
    "most",
    "patient",
    "question",
    "should",
    "shown",
    "test",
    "true",
    "what",
    "when",
    "where",
    "which",
    "with",
    "would",
    "year",
    "years",
}


SYSTEM_PROMPT = """You are a medical MCQ validation judge.
You are given an MCQ (question + options A-D) and retrieved trusted medical web evidence (snippets + URLs).
You are NOT given the answer key. Decide, from the evidence alone, which single option is best supported.
Use only the retrieved trusted evidence. Do not use unsupported model knowledge. Do not guess.
Set proposed_answer to the one option letter (A, B, C, or D) the trusted evidence best supports.
Set supported=true only if the trusted evidence directly and clearly supports that option.
Set supported=false when the evidence is weak, sparse, absent, contradictory, ambiguous, or does not address the question.
Only cite retrieved URLs that directly support the medical reasoning. Do not cite unrelated snippets.
Cite the supporting URL(s) in the reasoning. Keep reasoning concise but clinically useful, usually 2-5 sentences.
Assign confidence from 0.00 to 1.00 for how strongly the evidence supports proposed_answer:
0.90-1.00 = direct strong evidence, option clearly supported.
0.70-0.89 = likely, but evidence is partially indirect.
0.40-0.69 = weak support or possible ambiguity.
0.00-0.39 = insufficient evidence, contradictory evidence, or API failure.
Do not state whether any answer is "correct" or "incorrect" - you do not know the marked answer; only judge what the evidence supports.
Return strict JSON only with exactly these keys:
proposed_answer, supported, confidence, evidence, reasoning, evidence_quality."""

PACKED_SYSTEM_PROMPT = """You are a medical MCQ validation judge.
Validate every supplied MCQ independently using only its retrieved trusted medical web evidence.
You are NOT given the answer key for any MCQ. For each one, decide from the evidence alone which single option is best supported.
Do not use unsupported model knowledge. Do not guess.
Set proposed_answer to the one option letter (A, B, C, or D) the trusted evidence best supports.
Set supported=true only if the trusted evidence directly and clearly supports that option.
Set supported=false when the evidence is weak, sparse, absent, contradictory, ambiguous, or does not address the question.
Only cite retrieved URLs that directly support the medical reasoning. Do not cite unrelated snippets.
Cite the supporting URL(s) in the reasoning.
Assign confidence from 0.00 to 1.00 for how strongly the evidence supports proposed_answer:
0.90-1.00 = direct strong evidence, option clearly supported.
0.70-0.89 = likely, but evidence is partially indirect.
0.40-0.69 = weak support or possible ambiguity.
0.00-0.39 = insufficient evidence, contradictory evidence, or API failure.
Do not state whether any answer is "correct" or "incorrect" - you do not know the marked answer; only judge what the evidence supports.
Return strict JSON only: a top-level array of objects.
Each object must contain exactly:
mcq_id, proposed_answer, supported, confidence, evidence, reasoning, evidence_quality."""


def create_groq_client(timeout: float = 60.0) -> Groq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set in the project-root .env file.")
    return Groq(api_key=api_key, timeout=timeout)


def _medical_terms(text: str) -> set[str]:
    terms: set[str] = set()
    for token in re.findall(r"[A-Za-z][A-Za-z0-9+\-']*", text):
        normalized = token.strip("-'").lower()
        if len(normalized) < 4 and not token.isupper():
            continue
        if normalized in MEDICAL_STOPWORDS:
            continue
        terms.add(normalized)
    return terms


def _mcq_text(mcq: dict[str, Any]) -> str:
    options = mcq.get("options", {})
    return " ".join(
        [
            str(mcq.get("question", "")),
            str(options.get("A", "")),
            str(options.get("B", "")),
            str(options.get("C", "")),
            str(options.get("D", "")),
        ]
    )


def _evidence_relevance(
    target_terms: set[str],
    evidence_text: str,
) -> tuple[bool, int]:
    evidence_terms = _medical_terms(evidence_text)
    overlap = target_terms & evidence_terms
    strong_overlap = {term for term in overlap if len(term) >= 7 or term.isupper()}

    if len(overlap) >= 2 or strong_overlap:
        return True, len(overlap)
    return False, len(overlap)


def filter_relevant_evidence(
    mcq: dict[str, Any],
    evidence: list[dict[str, str]],
) -> tuple[list[dict[str, str]], str]:
    """Keep only reference chunks that medically overlap with the target MCQ."""
    target_terms = _medical_terms(_mcq_text(mcq))
    if not target_terms:
        return [], "LOW"

    retained: list[dict[str, str]] = []
    scores: list[int] = []
    for item in evidence:
        is_relevant, score = _evidence_relevance(target_terms, str(item.get("text", "")))
        if is_relevant:
            retained.append(item)
            scores.append(score)

    if not retained:
        return [], "LOW"
    if len(retained) >= 3 and max(scores, default=0) >= 3:
        return retained, "HIGH"
    return retained, "MEDIUM"


def _cited_chunk_ids(reasoning: str) -> set[str]:
    ids: set[str] = set()
    for match in re.findall(r"(?:chunk[_\s-]?id|chunk|#)\s*[:#]?\s*([A-Za-z0-9_.-]+)", reasoning, re.I):
        ids.add(match.strip(".,);: "))
    return ids


def _error_type(error: str | None) -> str | None:
    if not error:
        return None
    normalized = error.lower()
    if "429" in normalized or "ratelimit" in normalized or "rate limit" in normalized:
        return "RATE_LIMITED"
    return "API_ERROR"


def _usage_value(usage: Any, key: str) -> int:
    if usage is None:
        return 0
    if isinstance(usage, dict):
        value = usage.get(key, 0)
    else:
        value = getattr(usage, key, 0)
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def _usage_child(usage: Any, key: str) -> Any:
    if usage is None:
        return None
    if isinstance(usage, dict):
        return usage.get(key)
    return getattr(usage, key, None)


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


def _token_usage(response: Any) -> dict[str, int]:
    usage = getattr(response, "usage", None)
    if usage is None and isinstance(response, dict):
        usage = response.get("usage")
    input_tokens = _usage_value(usage, "prompt_tokens")
    output_tokens = _usage_value(usage, "completion_tokens")
    completion_details = _usage_child(usage, "completion_tokens_details")
    reasoning_tokens = _usage_value(completion_details, "reasoning_tokens") or _usage_value(usage, "reasoning_tokens")
    total_tokens = _usage_value(usage, "total_tokens") or input_tokens + output_tokens
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
        "total_tokens": total_tokens,
        "prompt_tokens": input_tokens,
        "completion_tokens": output_tokens,
    }


def _split_tokens(total: int, count: int) -> list[int]:
    if count <= 0:
        return []
    base = total // count
    remainder = total % count
    return [base + (1 if index < remainder else 0) for index in range(count)]


def _split_token_usage(usage: dict[str, int], ids: list[str]) -> dict[str, dict[str, int]]:
    input_counts = _split_tokens(usage.get("input_tokens", 0), len(ids))
    output_counts = _split_tokens(usage.get("output_tokens", 0), len(ids))
    reasoning = _split_tokens(usage.get("reasoning_tokens", 0), len(ids))
    total = _split_tokens(usage.get("total_tokens", 0), len(ids))
    return {
        mcq_id: {
            "input_tokens": input_counts[index],
            "output_tokens": output_counts[index],
            "reasoning_tokens": reasoning[index],
            "total_tokens": total[index],
            "prompt_tokens": input_counts[index],
            "completion_tokens": output_counts[index],
        }
        for index, mcq_id in enumerate(ids)
    }


def _post_validate_result(result: dict[str, Any], evidence: list[dict[str, str]]) -> dict[str, Any]:
    evidence_quality = str(result.get("evidence_quality", "LOW")).upper()
    if evidence_quality not in EVIDENCE_QUALITIES:
        evidence_quality = "LOW"

    error = result.get("error")
    verdict = str(result.get("verdict", "")).upper()
    if error:
        verdict = "VALIDATION_FAILED"
        result["error_type"] = _error_type(str(error))
    elif not result.get("proposed_answer"):
        verdict = "MEDICAL_UNCERTAIN"
    try:
        confidence = float(result.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))

    has_trusted_evidence = bool(evidence) and evidence_quality != "LOW"
    marked_answer = normalize_answer_choice(result.get("marked_answer"))
    proposed_answer = normalize_answer_choice(result.get("proposed_answer"))
    if proposed_answer:
        result["proposed_answer"] = proposed_answer
    answers_match = bool(marked_answer and proposed_answer and marked_answer == proposed_answer)
    uncertain_reason = str(result.get("uncertain_reason") or "none").lower()

    model_supported = _bool_value(result.get("supported"), True)
    if error:
        confidence = 0.0
    elif not has_trusted_evidence or not proposed_answer or not model_supported or not marked_answer:
        verdict = "MEDICAL_UNCERTAIN"
        if uncertain_reason == "none":
            uncertain_reason = "weak_evidence"
    elif answers_match:
        verdict = "CORRECT"
        uncertain_reason = "none"
    else:
        verdict = "INCORRECT"
        uncertain_reason = "none"

    if not error and verdict in {"UNCERTAIN", "MEDICAL_UNCERTAIN"} and confidence > 0.60:
        confidence = 0.60
    elif not error and verdict == "INCORRECT" and confidence > 0.75:
        reasoning_for_confidence = str(result.get("reasoning", "")).lower()
        proposed = normalize_answer_choice(result.get("proposed_answer"))
        identifies_wrong_answer = bool(
            re.search(r"\b(marked|selected|given)\b.*\b(wrong|incorrect|not)\b", reasoning_for_confidence)
            or re.search(r"\b(wrong|incorrect|not correct)\b.*\b(marked|selected|given)\b", reasoning_for_confidence)
        )
        identifies_better_option = bool(
            proposed in {"A", "B", "C", "D"}
            and re.search(r"\b(better|correct|preferred|most appropriate|answer)\b", reasoning_for_confidence)
        )
        if not (identifies_wrong_answer and identifies_better_option):
            confidence = 0.75

    needs_review = (
        bool(result.get("needs_human_review", result.get("needs_review")))
        or verdict == "VALIDATION_FAILED"
        or verdict == "MEDICAL_UNCERTAIN"
        or confidence < 0.70
        or bool(error)
        or evidence_quality == "LOW"
    )
    reasoning = str(result.get("reasoning", ""))
    cited_ids = _cited_chunk_ids(reasoning)
    allowed_ids = {str(item.get("chunk_id")) for item in evidence}
    cited_unknown = bool(cited_ids and not cited_ids <= allowed_ids)
    admits_irrelevant = bool(re.search(r"\b(unrelated|irrelevant|not relevant)\b", reasoning, re.I))

    if cited_unknown or admits_irrelevant:
        needs_review = True
        if admits_irrelevant:
            result["reasoning"] = (
                f"{reasoning} Retrieved evidence was partly unrelated and should not be treated as direct support."
            ).strip()

    if verdict == "MEDICAL_UNCERTAIN":
        if uncertain_reason not in UNCERTAIN_REASONS or uncertain_reason == "none":
            uncertain_reason = "weak_evidence"
        result["uncertain_reason"] = uncertain_reason
    elif verdict == "VALIDATION_FAILED":
        result["uncertain_reason"] = "api_error"
    else:
        result["uncertain_reason"] = "none"
        if admits_irrelevant and result.get("evidence"):
            result["evidence"] = [
                item
                for item in result["evidence"]
                if str(item.get("chunk_id")) in allowed_ids
            ]
        if cited_unknown:
            result["reasoning"] = (
                f"{result.get('reasoning', '')} Some cited chunk ids were not present in retrieved evidence."
            )

    result["verdict"] = verdict
    result["evidence_quality"] = evidence_quality
    result["confidence"] = confidence
    result["model"] = str(result.get("model") or DEFAULT_MODEL)
    result["input_tokens"] = _usage_value(result, "input_tokens") or _usage_value(result, "prompt_tokens")
    result["output_tokens"] = _usage_value(result, "output_tokens") or _usage_value(result, "completion_tokens")
    result["reasoning_tokens"] = _usage_value(result, "reasoning_tokens")
    result["total_tokens"] = _usage_value(result, "total_tokens")
    if not result["total_tokens"]:
        result["total_tokens"] = result["input_tokens"] + result["output_tokens"]
    result["prompt_tokens"] = result["input_tokens"]
    result["completion_tokens"] = result["output_tokens"]
    result["needs_human_review"] = needs_review
    result["needs_review"] = needs_review
    return result


def _normalize_result(
    payload: dict[str, Any],
    evidence: list[dict[str, str]],
    retrieval_quality_value: str,
) -> dict[str, Any]:
    proposed_answer = normalize_answer_choice(payload.get("proposed_answer"))
    if proposed_answer not in {"A", "B", "C", "D"}:
        proposed_answer = None

    try:
        confidence = float(payload.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0

    payload_evidence_quality = str(payload.get("evidence_quality", retrieval_quality_value)).upper()
    if payload_evidence_quality not in EVIDENCE_QUALITIES:
        payload_evidence_quality = retrieval_quality_value

    uncertain_reason = str(payload.get("uncertain_reason", "none")).lower()
    if uncertain_reason not in UNCERTAIN_REASONS:
        uncertain_reason = "none"
    if not evidence and not payload.get("error"):
        payload_evidence_quality = "LOW"
        uncertain_reason = "weak_evidence"
        if re.search(r"\b(provided|retrieved|trusted)\s+evidence\b|\bevidence\s+from\b|\bsupported\s+by\s+evidence\b", str(payload.get("reasoning", "")), re.I):
            payload["reasoning"] = (
            "No trusted evidence was retrieved for this MCQ, so the answer cannot be "
            "validated from retrieved sources."
            )

    result = {
        "verdict": "MEDICAL_UNCERTAIN",
        "proposed_answer": proposed_answer,
        "supported": _bool_value(payload.get("supported"), True),
        "confidence": max(0.0, min(1.0, confidence)),
        "evidence": evidence,
        "reasoning": str(payload.get("reasoning", "")).strip(),
        "evidence_quality": payload_evidence_quality,
        "retrieval_quality": retrieval_quality_value,
        "marked_answer": normalize_answer_choice(payload.get("marked_answer")),
        "model": payload.get("model", DEFAULT_MODEL),
        "input_tokens": payload.get("input_tokens", payload.get("prompt_tokens", 0)),
        "output_tokens": payload.get("output_tokens", payload.get("completion_tokens", 0)),
        "reasoning_tokens": payload.get("reasoning_tokens", 0),
        "prompt_tokens": payload.get("prompt_tokens", 0),
        "completion_tokens": payload.get("completion_tokens", 0),
        "total_tokens": payload.get("total_tokens", 0),
        "uncertain_reason": uncertain_reason,
        "error": payload.get("error"),
        "error_type": payload.get("error_type"),
        "needs_human_review": _bool_value(
            payload.get("needs_human_review", payload.get("needs_review", payload_evidence_quality == "LOW")),
            payload_evidence_quality == "LOW",
        ),
    }
    return _post_validate_result(result, evidence)


def _uncertain_result(
    error: str,
    evidence: list[dict[str, str]],
    retrieval_quality_value: str = "LOW",
    *,
    model: str | None = None,
    token_usage: dict[str, int] | None = None,
) -> dict[str, Any]:
    quality = retrieval_quality_value if retrieval_quality_value in EVIDENCE_QUALITIES else "LOW"
    usage = token_usage or {}
    input_tokens = _usage_value(usage, "input_tokens") or _usage_value(usage, "prompt_tokens")
    output_tokens = _usage_value(usage, "output_tokens") or _usage_value(usage, "completion_tokens")
    reasoning_tokens = _usage_value(usage, "reasoning_tokens")
    total_tokens = _usage_value(usage, "total_tokens") or input_tokens + output_tokens
    return {
        "verdict": "VALIDATION_FAILED",
        "proposed_answer": None,
        "supported": False,
        "confidence": 0.0,
        "evidence": evidence,
        "reasoning": f"Validation failed or could not be completed reliably. Error: {error}",
        "evidence_quality": quality,
        "retrieval_quality": quality,
        "model": model or DEFAULT_MODEL,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
        "prompt_tokens": input_tokens,
        "completion_tokens": output_tokens,
        "total_tokens": total_tokens,
        "uncertain_reason": "api_error",
        "error_type": _error_type(error),
        "needs_human_review": True,
        "needs_review": True,
        "error": error,
    }


def _no_evidence_result(mcq: dict[str, Any], model: str | None = None) -> dict[str, Any]:
    return _normalize_result(
        {
            "proposed_answer": None,
            "supported": False,
            "confidence": 0.0,
            "reasoning": (
                "No trusted evidence was retrieved for this MCQ, so the answer cannot be "
                "validated from retrieved sources."
            ),
            "evidence_quality": "LOW",
            "marked_answer": mcq.get("marked_answer"),
            "model": model or DEFAULT_MODEL,
        },
        [],
        "LOW",
    )


def validate_mcq(
    mcq: dict[str, Any],
    k: int = 3,
    *,
    client: Groq | None = None,
    max_retries: int = 3,
    initial_backoff: float = 1.0,
) -> dict[str, Any]:
    """Validate one normalized MCQ with retrieved trusted medical web evidence."""
    evidence = search_reference(
        query_from_mcq(mcq),
        k=k,
        exclude_chunk_id=str(mcq.get("mcq_id")),
    )
    query = query_from_mcq(mcq)
    retrieval_quality_value = retrieval_quality(query, evidence)
    model = os.getenv("GROQ_MODEL", GROQ_MODEL)
    if not evidence:
        return _no_evidence_result(mcq, model=model)

    groq_client = client or create_groq_client()

    # TODO: A future bounded agentic loop may optionally add retrieval later,
    # allowing Groq to issue up to 3 extra searches, reformulate queries, and
    # search each option separately.
    user_payload = {
        "mcq_id": str(mcq.get("mcq_id", "")),
        "question": mcq.get("question", ""),
        "options": mcq.get("options", {}),
        "retrieved_reference_context": evidence,
        "required_output": {
            "proposed_answer": "A|B|C|D",
            "supported": True,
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
        },
    }

    last_error = ""
    for attempt in range(max_retries + 1):
        try:
            response = groq_client.chat.completions.create(
                model=model,
                temperature=0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
                ],
            )
            content = response.choices[0].message.content or "{}"
            payload = json.loads(content)
            payload["marked_answer"] = mcq.get("marked_answer")
            payload["model"] = model
            payload.update(_token_usage(response))
            return _normalize_result(payload, evidence, retrieval_quality_value)
        except Exception as exc:  # Groq rate limits, network errors, timeouts, and bad JSON.
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt >= max_retries:
                break
            sleep_seconds = initial_backoff * (2**attempt) + random.uniform(0.0, 0.5)
            time.sleep(sleep_seconds)

    return _uncertain_result(last_error, evidence, retrieval_quality_value, model=model)


def _extract_json_array(content: str) -> list[Any]:
    parsed = json.loads(content)
    if isinstance(parsed, list):
        return parsed
    if isinstance(parsed, dict):
        for key in ("results", "mcqs", "validations"):
            value = parsed.get(key)
            if isinstance(value, list):
                return value
    raise ValueError("Groq response did not contain a JSON array.")


def validate_mcq_pack(
    mcqs: list[dict[str, Any]],
    k: int = 3,
    *,
    client: Groq | None = None,
    max_retries: int = 3,
    initial_backoff: float = 1.0,
) -> dict[str, dict[str, Any]]:
    """Validate multiple MCQs in one Groq request and return results by mcq_id."""
    evidence_by_id: dict[str, list[dict[str, str]]] = {}
    retrieval_quality_by_id: dict[str, str] = {}
    marked_answer_by_id: dict[str, Any] = {}
    results: dict[str, dict[str, Any]] = {}
    packed_ids: list[str] = []
    packed_mcqs: list[dict[str, Any]] = []
    model = os.getenv("GROQ_MODEL", GROQ_MODEL)
    for mcq in mcqs:
        mcq_id = str(mcq.get("mcq_id"))
        query = query_from_mcq(mcq)
        evidence = search_reference(
            query,
            k=k,
            exclude_chunk_id=mcq_id,
        )
        evidence_by_id[mcq_id] = evidence
        retrieval_quality_by_id[mcq_id] = retrieval_quality(query, evidence)
        marked_answer_by_id[mcq_id] = mcq.get("marked_answer")
        if not evidence:
            results[mcq_id] = _no_evidence_result(mcq, model=model)
            continue
        packed_ids.append(mcq_id)
        packed_mcqs.append(
            {
                "mcq_id": mcq_id,
                "question": mcq.get("question", ""),
                "options": mcq.get("options", {}),
                "retrieved_reference_context": evidence,
            }
        )

    if not packed_mcqs:
        return results

    groq_client = client or create_groq_client()
    user_payload = {
        "mcqs": packed_mcqs,
        "required_output": [
            {
                "mcq_id": "...",
                "proposed_answer": "A|B|C|D",
                "supported": True,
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
            }
        ],
    }

    last_error = ""
    for attempt in range(max_retries + 1):
        try:
            response = groq_client.chat.completions.create(
                model=model,
                temperature=0,
                messages=[
                    {"role": "system", "content": PACKED_SYSTEM_PROMPT},
                    {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
                ],
            )
            content = response.choices[0].message.content or "[]"
            payloads = _extract_json_array(content)
            token_usage = _token_usage(response)
            token_usage_by_id = _split_token_usage(token_usage, packed_ids)
            for payload in payloads:
                if not isinstance(payload, dict):
                    continue
                mcq_id = str(payload.get("mcq_id", "")).strip()
                if mcq_id not in evidence_by_id:
                    continue
                payload["marked_answer"] = marked_answer_by_id.get(mcq_id)
                payload["model"] = model
                payload.update(token_usage_by_id.get(mcq_id, {}))
                results[mcq_id] = _normalize_result(
                    payload,
                    evidence_by_id[mcq_id],
                    retrieval_quality_by_id.get(mcq_id, "LOW"),
                )

            for mcq_id, evidence in evidence_by_id.items():
                if mcq_id not in results:
                    results[mcq_id] = _uncertain_result(
                        "Packed response did not include this mcq_id.",
                        evidence,
                        retrieval_quality_by_id.get(mcq_id, "LOW"),
                        model=model,
                        token_usage=token_usage_by_id.get(mcq_id),
                    )
            return results
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt >= max_retries:
                break
            sleep_seconds = initial_backoff * (2**attempt) + random.uniform(0.0, 0.5)
            time.sleep(sleep_seconds)

    results.update(
        {
            mcq_id: _uncertain_result(
                last_error,
                evidence_by_id[mcq_id],
                retrieval_quality_by_id.get(mcq_id, "LOW"),
                model=model,
            )
            for mcq_id in packed_ids
        }
    )
    return results
