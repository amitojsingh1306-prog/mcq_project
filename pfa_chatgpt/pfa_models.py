"""
pfa_models.py
Data classes and enums for the Multi-Dimensional Weighted PFA system.

Changes in v2.2:
  - Added MASTERY_MAX constant for normalisation (theoretical ceiling).
  - Increased gamma_success (0.10 → 0.30) and tightened rho_failure
    (-0.15 → -0.20) so mastery converges faster and failures hurt more.
  - Extended gamma_max bound to match new default.
  - Added mastery_max to PFAConfig so the UI can normalise scores to [0,1].
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Dict
from enum import Enum


class DimensionType(str, Enum):
    SUBJECT        = "subject"
    TOPIC          = "topic"
    COMPETENCY     = "competency"
    THINKING_LEVEL = "thinking_level"
    ORGAN_SYSTEM   = "organ_system"
    DISEASE_TAG    = "disease_tag"
    GENERAL        = "general"


@dataclass
class PFAScore:
    """Weighted success/failure score for one student × dimension value."""
    student_id:          str
    dimension_type:      DimensionType
    dimension_value:     str
    weighted_successes:  float = 0.0
    weighted_failures:   float = 0.0
    last_attempt_at:     Optional[datetime] = None
    total_attempts:      int = 0


@dataclass
class Question:
    """A quiz question with all its dimension tags."""
    question_id:    str
    text:           str
    options:        list          # List[str]
    correct_index:  int
    explanation:    str
    subject:        str
    topic:          Optional[str]
    competency:     str
    thinking_level: str           # "HoT" or "LoT"
    organ_system:   Optional[str]
    disease_tag:    Optional[str]
    difficulty:     int           # 1–5


@dataclass
class PFAConfig:
    """All tunable parameters for the PFA system (v2.2)."""

    # ── Global PFA params ──────────────────────────────────────────────
    beta_skill:    float = -0.5   # Skill difficulty (β)
    gamma_success: float =  0.30  # Learning from success (γ)  ← was 0.10
    rho_failure:   float = -0.20  # Impact of failure   (ρ)   ← was -0.15

    # ── Dimension Weights ──────────────────────────────────────────────
    dimension_weights: Dict[DimensionType, float] = field(default_factory=lambda: {
        DimensionType.SUBJECT:        1.0,
        DimensionType.TOPIC:          0.5,
        DimensionType.COMPETENCY:     0.8,
        DimensionType.THINKING_LEVEL: 0.6,
        DimensionType.ORGAN_SYSTEM:   0.7,
        DimensionType.DISEASE_TAG:    0.4,
        DimensionType.GENERAL:        0.3,
    })

    # ── Parameter Bounds ───────────────────────────────────────────────
    gamma_min: float =  0.01
    gamma_max: float =  0.50      # widened to cover new default 0.30
    rho_min:   float = -0.30
    rho_max:   float =  0.0

    time_decay_rate: float = 0.95

    difficulty_weights: Dict[int, float] = field(default_factory=lambda: {
        1: 0.2, 2: 0.4, 3: 0.6, 4: 0.8, 5: 1.0
    })

    # ── Mastery normalisation ──────────────────────────────────────────
    # Theoretical maximum mastery contribution from one dimension.
    # Computed as: γ × WS_max  where WS_max = N_questions × max_diff_weight
    # For a 40-question quiz at difficulty-5: WS_max = 40 × 1.0 = 40
    # mastery_max = 0.30 × 40 = 12.0  (set conservatively; can be tuned)
    mastery_max: float = 12.0


@dataclass
class Attempt:
    """A single student attempt recorded for analytics."""
    student_id:   str
    question:     Question
    outcome:      bool       # True = correct
    attempted_at: datetime
