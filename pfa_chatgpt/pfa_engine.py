"""
pfa_engine.py
High-level PFA operations: predict_probability and update_after_attempt.

Changes in v2.2:
  - predict_probability now returns normalised_mastery (0–1) per dimension
    in addition to raw mastery, so the UI has a meaningful number to show.
  - No changes to the core algorithm.
"""

from datetime import datetime
from typing import Dict, Optional

from pfa_calculator import (
    apply_time_decay_to_scores,
    normalise_mastery,
    sigmoid,
    update_score_incrementally,
)
from pfa_models import DimensionType, PFAConfig, PFAScore, Question
from pfa_store import InMemoryPFAStore


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def extract_dimensions(question: Question) -> Dict[DimensionType, Optional[str]]:
    """Extract all dimensions from a question, including the GENERAL catchall."""
    return {
        DimensionType.SUBJECT:        question.subject,
        DimensionType.THINKING_LEVEL: question.thinking_level,
        DimensionType.ORGAN_SYSTEM:   question.organ_system,
        DimensionType.DISEASE_TAG:    question.disease_tag,
        DimensionType.TOPIC:          question.topic,
        DimensionType.COMPETENCY:     question.competency,
        DimensionType.GENERAL:        "overall",
    }


# ---------------------------------------------------------------------------
# Predict
# ---------------------------------------------------------------------------

def predict_probability(
    student_id: str,
    question: Question,
    store: InMemoryPFAStore,
    config: PFAConfig,
    current_time: datetime,
) -> Dict:
    """
    Return the predicted P(correct) using the multi-dimensional weighted sum.

    Algorithm (Guide Section 10.3):
      1. Extract skills (+ GENERAL).
      2. For each skill:
           skill_m = beta + gamma * S + rho * F
      3. Sum: m = Σ(dim_weight * skill_m)
      4. P = sigmoid(m)

    Returns:
        {
          "probability":            float,        # P(correct) in (0,1)
          "dimension_scores":       { dim: {      # per-dimension breakdown
              "raw_mastery":        float,        # γ×WS + ρ×WF
              "normalised_mastery": float,        # 0–1 scale  ← NEW
              "weighted_successes": float,
              "weighted_failures":  float,
              "total_attempts":     int,
          }},
          "logit":                  float,
        }
    """
    dims    = extract_dimensions(question)
    m_total = 0.0
    dimension_scores: Dict[str, dict] = {}

    for dim_type, dim_value in dims.items():
        if dim_value is None:
            continue

        stored = store.get_score(student_id, dim_type, dim_value)

        if stored is None:
            skill_m = config.beta_skill
            dws = dwf = 0.0
            total_attempts = 0
        else:
            dws, dwf = apply_time_decay_to_scores(stored, current_time, config)
            skill_m = config.beta_skill + config.gamma_success * dws + config.rho_failure * dwf
            total_attempts = stored.total_attempts

        raw_mastery = config.gamma_success * dws + config.rho_failure * dwf
        norm        = normalise_mastery(raw_mastery, config)

        dimension_scores[dim_type.value] = {
            "raw_mastery":        round(raw_mastery, 4),
            "normalised_mastery": round(norm, 4),
            "weighted_successes": round(dws, 3),
            "weighted_failures":  round(dwf, 3),
            "total_attempts":     total_attempts,
        }

        dim_weight = config.dimension_weights.get(dim_type, 1.0)
        m_total   += dim_weight * skill_m

    return {
        "probability":      sigmoid(m_total),
        "dimension_scores": dimension_scores,
        "logit":            round(m_total, 4),
    }


# ---------------------------------------------------------------------------
# Update
# ---------------------------------------------------------------------------

def update_after_attempt(
    student_id: str,
    question: Question,
    outcome: bool,
    store: InMemoryPFAStore,
    config: PFAConfig,
    current_time: datetime,
) -> int:
    """
    Update all dimension PFA scores after a student answers a question.

    Returns:
        Number of dimension scores updated.
    """
    dims        = extract_dimensions(question)
    active_dims = [(dt, dv) for dt, dv in dims.items() if dv is not None]
    updated     = 0

    for dim_type, dim_value in active_dims:
        existing = store.get_score(student_id, dim_type, dim_value)

        if existing is None:
            existing = PFAScore(
                student_id=student_id,
                dimension_type=dim_type,
                dimension_value=dim_value,
            )

        new_score = update_score_incrementally(
            score=existing,
            outcome=outcome,
            difficulty=question.difficulty,
            current_time=current_time,
            config=config,
        )
        store.save_score(new_score)
        updated += 1

    return updated
