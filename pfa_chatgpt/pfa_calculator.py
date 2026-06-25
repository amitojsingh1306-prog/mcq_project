"""
pfa_calculator.py
Core math functions for Multi-Dimensional Weighted PFA (v2.2).

Changes in v2.2:
  - validate_parameters: updated gamma_max bound check to 0.50 (matches model).
  - normalise_mastery(): new helper — clamps mastery contribution to [0, 1].
  - compute_weighted_scores_from_history: no logic change.
  - All functions remain pure (no side-effects).
"""

import math
from datetime import datetime
from typing import List, Tuple

from pfa_models import PFAConfig, PFAScore


# ---------------------------------------------------------------------------
# 1. Sigmoid
# ---------------------------------------------------------------------------

def sigmoid(x: float) -> float:
    """
    Numerically stable sigmoid: maps any real number -> (0, 1).
    Clamps at ±700 to prevent float overflow.
    """
    if x >  700: return 1.0
    if x < -700: return 0.0
    return 1.0 / (1.0 + math.exp(-x))


# ---------------------------------------------------------------------------
# 2. Time decay
# ---------------------------------------------------------------------------

def compute_time_decay(days_ago: float, decay_rate: float = 0.95) -> float:
    """
    Exponential decay factor based on days elapsed.
    decay_rate = 0.95 means knowledge retains 95% per day.
    Attempts older than 365 days contribute nothing (returns 0.0).
    """
    if days_ago < 0:
        raise ValueError(f"days_ago must be >= 0, got {days_ago}")
    if days_ago >= 365:
        return 0.0
    return decay_rate ** days_ago


# ---------------------------------------------------------------------------
# 3. Difficulty weight
# ---------------------------------------------------------------------------

def get_difficulty_weight(difficulty: int, config: PFAConfig) -> float:
    """
    Map difficulty level (1–5) to a scalar weight.
    Higher difficulty → higher weight → attempt counts more.
    """
    if difficulty not in config.difficulty_weights:
        raise ValueError(
            f"Invalid difficulty {difficulty!r}. Must be in {sorted(config.difficulty_weights)}"
        )
    return config.difficulty_weights[difficulty]


# ---------------------------------------------------------------------------
# 4. Parameter Validation (Degeneracy check)
# ---------------------------------------------------------------------------

def validate_parameters(config: PFAConfig) -> bool:
    """
    Check for degenerate parameters.  Returns True if valid.

    Rules (from Guide Section 3):
      1. γ must be > 0
      2. γ must be >= |ρ| when ρ is negative (success signal ≥ failure signal)
      3. ρ must be <= 0
      4. Both must be within configured bounds
    """
    # γ must be strictly positive
    if config.gamma_success <= 0:
        return False
    # ρ must be non-positive
    if config.rho_failure > 0:
        return False
    # γ should be >= magnitude of ρ so success outweighs failure
    if config.gamma_success < abs(config.rho_failure):
        return False
    # Bound checks
    if not (config.gamma_min <= config.gamma_success <= config.gamma_max):
        return False
    if not (config.rho_min <= config.rho_failure <= config.rho_max):
        return False
    return True


# ---------------------------------------------------------------------------
# 5. Score decay helper
# ---------------------------------------------------------------------------

def apply_time_decay_to_scores(
    score: PFAScore,
    current_time: datetime,
    config: PFAConfig,
) -> Tuple[float, float]:
    """
    Decay a stored (WS, WF) pair to the present moment.

    Returns:
        (decayed_weighted_successes, decayed_weighted_failures)
    """
    if score.last_attempt_at is None:
        return 0.0, 0.0

    days_since = (current_time - score.last_attempt_at).total_seconds() / 86_400
    factor = compute_time_decay(min(days_since, 365.0), config.time_decay_rate)
    return score.weighted_successes * factor, score.weighted_failures * factor


# ---------------------------------------------------------------------------
# 6. Mastery normalisation  (NEW in v2.2)
# ---------------------------------------------------------------------------

def normalise_mastery(raw_mastery: float, config: PFAConfig) -> float:
    """
    Map raw mastery (γ×WS + ρ×WF) to a 0–1 scale.

    Uses a shifted sigmoid so that:
      • raw = 0          → ~0.50 at cold-start (no history)
      • raw = mastery_max → ~0.88 (well-learned)
      • raw < 0          → < 0.50 (more failures than successes)

    The output is then re-scaled to [0, 1] by mapping the cold-start
    sigmoid value (sigmoid(beta_skill)) to 0 so the displayed bar
    starts at 0% for a brand-new student.

    Steps:
      1.  logit  = beta_skill + raw           (inject into PFA logit space)
      2.  p      = sigmoid(logit)
      3.  p0     = sigmoid(beta_skill)        (cold-start baseline)
      4.  scaled = (p - p0) / (1 - p0)       (stretch [p0,1] → [0,1])
      5.  clamp  to [0, 1]
    """
    logit  = config.beta_skill + raw_mastery
    p      = sigmoid(logit)
    p0     = sigmoid(config.beta_skill)
    if (1.0 - p0) < 1e-9:
        return 1.0
    scaled = (p - p0) / (1.0 - p0)
    return max(0.0, min(1.0, scaled))


# ---------------------------------------------------------------------------
# 7. Incremental update
# ---------------------------------------------------------------------------

def update_score_incrementally(
    score: PFAScore,
    outcome: bool,
    difficulty: int,
    current_time: datetime,
    config: PFAConfig,
) -> PFAScore:
    """
    Return a new PFAScore that incorporates a fresh attempt.

    Steps:
      1. Decay existing (WS, WF) to current_time.
      2. Compute attempt weight = difficulty_weight.
      3. Add weight to WS (correct) or WF (incorrect).
    """
    decayed_ws, decayed_wf = apply_time_decay_to_scores(score, current_time, config)
    attempt_weight = get_difficulty_weight(difficulty, config)

    new_ws = decayed_ws + (attempt_weight if outcome       else 0.0)
    new_wf = decayed_wf + (attempt_weight if not outcome   else 0.0)

    return PFAScore(
        student_id=score.student_id,
        dimension_type=score.dimension_type,
        dimension_value=score.dimension_value,
        weighted_successes=new_ws,
        weighted_failures=new_wf,
        last_attempt_at=current_time,
        total_attempts=score.total_attempts + 1,
    )


# ---------------------------------------------------------------------------
# 8. Batch recompute from raw history (debug / migration utility)
# ---------------------------------------------------------------------------

def compute_weighted_scores_from_history(
    attempts: List[Tuple[datetime, bool, int]],
    current_time: datetime,
    config: PFAConfig,
) -> Tuple[float, float]:
    """
    Recompute (WS, WF) from a full attempt history — useful for debugging.
    """
    ws = wf = 0.0
    for timestamp, outcome, difficulty in attempts:
        days_ago    = (current_time - timestamp).total_seconds() / 86_400
        time_weight = compute_time_decay(days_ago, config.time_decay_rate)
        diff_weight = get_difficulty_weight(difficulty, config)
        weight      = time_weight * diff_weight
        if outcome:
            ws += weight
        else:
            wf += weight
    return ws, wf
