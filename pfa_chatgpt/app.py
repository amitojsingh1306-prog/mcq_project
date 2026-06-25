"""
app.py
Flask application for the Medsy PFA Quiz prototype (v2.2).

Changes in v2.2:
  - /api/v1/pfa/student/{id}/profile  now returns normalised_mastery (0–1)
    alongside raw_mastery, weighted_successes, weighted_failures.
  - /api/v1/pfa/attempt  now returns per-dimension normalised_mastery so the
    UI can update dimension cards in real time without a separate profile call.
  - /api/v1/pfa/predict  passes the richer dimension_scores dict through.
"""

import os
import random
from datetime import datetime, timezone

from flask import Flask, jsonify, request, session, send_from_directory

from pfa_engine import predict_probability, update_after_attempt
from pfa_models import PFAConfig
from pfa_store import InMemoryPFAStore
from questions import QUESTIONS
from pfa_calculator import validate_parameters, apply_time_decay_to_scores, normalise_mastery

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, static_folder=os.path.join(BASE_DIR, "static"))
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev-only-change-me")

# ---------------------------------------------------------------------------
_stores: dict[str, InMemoryPFAStore] = {}
CONFIG       = PFAConfig()
QUESTION_MAP = {q.question_id: q for q in QUESTIONS}


def _get_store(student_id: str) -> InMemoryPFAStore:
    if student_id not in _stores:
        _stores[student_id] = InMemoryPFAStore()
    return _stores[student_id]


def _now() -> datetime:
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Serve UI
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    if "student_id" not in session:
        session["student_id"] = f"student_{random.randint(10000, 99999)}"
    return send_from_directory(app.static_folder, "index.html")


# ---------------------------------------------------------------------------
# API: predict
# ---------------------------------------------------------------------------

@app.route("/api/v1/pfa/predict", methods=["POST"])
def api_predict():
    student_id = session.get("student_id", "anon")
    data       = request.get_json(force=True)
    qid        = data.get("question_id")

    question = QUESTION_MAP.get(qid)
    if question is None:
        return jsonify({"error": f"Unknown question_id {qid!r}"}), 400

    store      = _get_store(student_id)
    t0         = _now()
    result     = predict_probability(student_id, question, store, CONFIG, t0)
    elapsed_ms = (_now() - t0).total_seconds() * 1000

    return jsonify({
        "probability":         round(result["probability"], 4),
        "dimension_scores":    result["dimension_scores"],   # full dict per dim
        "logit":               result["logit"],
        "computation_time_ms": round(elapsed_ms, 2),
    })


# ---------------------------------------------------------------------------
# API: record attempt
# ---------------------------------------------------------------------------

@app.route("/api/v1/pfa/attempt", methods=["POST"])
def api_attempt():
    student_id = session.get("student_id", "anon")
    data       = request.get_json(force=True)
    qid        = data.get("question_id")
    chosen     = data.get("chosen_index")

    question = QUESTION_MAP.get(qid)
    if question is None:
        return jsonify({"error": f"Unknown question_id {qid!r}"}), 400
    if chosen is None:
        return jsonify({"error": "chosen_index is required"}), 400

    outcome = int(chosen) == question.correct_index
    now     = _now()
    store   = _get_store(student_id)

    dims_updated = update_after_attempt(
        student_id, question, outcome, store, CONFIG, now
    )

    new_pred = predict_probability(student_id, question, store, CONFIG, now)

    return jsonify({
        "success":            True,
        "correct":            outcome,
        "correct_index":      question.correct_index,
        "explanation":        question.explanation,
        "new_probability":    round(new_pred["probability"], 4),
        "dimension_scores":   new_pred["dimension_scores"],   # full dict ← NEW
        "dimensions_updated": dims_updated,
    })


# ---------------------------------------------------------------------------
# API: student profile
# ---------------------------------------------------------------------------

@app.route("/api/v1/pfa/student/<student_id>/profile")
def api_profile(student_id):
    if student_id == "{id}":
        student_id = session.get("student_id", "anon")

    store  = _get_store(student_id)
    scores = store.get_student_scores(student_id)
    now    = _now()

    rows = []
    for s in scores:
        dws, dwf = apply_time_decay_to_scores(s, now, CONFIG)
        raw_mastery  = CONFIG.gamma_success * dws + CONFIG.rho_failure * dwf
        norm_mastery = normalise_mastery(raw_mastery, CONFIG)

        rows.append({
            "dimension_type":      s.dimension_type.value,
            "dimension_value":     s.dimension_value,
            "weighted_successes":  round(dws, 3),
            "weighted_failures":   round(dwf, 3),
            "raw_mastery":         round(raw_mastery, 4),
            "normalised_mastery":  round(norm_mastery, 4),   # ← NEW: 0–1
            "mastery_percent":     round(norm_mastery * 100, 1),  # ← NEW: 0–100
            "total_attempts":      s.total_attempts,
            "last_attempt_at":     s.last_attempt_at.isoformat() if s.last_attempt_at else None,
        })

    rows.sort(key=lambda r: r["normalised_mastery"], reverse=True)
    total_attempts = sum(r["total_attempts"] for r in rows)

    return jsonify({
        "student_id":     student_id,
        "scores":         rows,
        "total_attempts": total_attempts,
    })


# ---------------------------------------------------------------------------
# API: validate parameters
# ---------------------------------------------------------------------------

@app.route("/api/v1/pfa/parameters/validate")
def api_validate_params():
    is_valid = validate_parameters(CONFIG)
    return jsonify({
        "valid":      is_valid,
        "parameters": {
            "gamma":       CONFIG.gamma_success,
            "rho":         CONFIG.rho_failure,
            "beta":        CONFIG.beta_skill,
            "mastery_max": CONFIG.mastery_max,
        }
    })


# ---------------------------------------------------------------------------
# API: questions
# ---------------------------------------------------------------------------

@app.route("/api/questions")
def api_questions():
    qs = random.sample(QUESTIONS, len(QUESTIONS))
    return jsonify([{
        "question_id":    q.question_id,
        "text":           q.text,
        "options":        q.options,
        "subject":        q.subject,
        "thinking_level": q.thinking_level,
        "organ_system":   q.organ_system,
        "disease_tag":    q.disease_tag,
        "topic":          q.topic,
        "competency":     q.competency,
        "difficulty":     q.difficulty,
    } for q in qs])


# ---------------------------------------------------------------------------
# Dev helper: reset
# ---------------------------------------------------------------------------

@app.route("/api/reset")
def api_reset():
    student_id = session.get("student_id", "anon")
    if student_id in _stores:
        _stores[student_id].clear_student(student_id)
    return jsonify({"reset": True, "student_id": student_id})


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app.run(debug=True, port=5000, use_reloader=False)
