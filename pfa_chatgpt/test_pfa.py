"""
test_pfa.py
Unit and integration tests for the PFA v2.2 system.

Run with: python -m pytest test_pfa.py -v

Changes in v2.2:
  - Updated gamma / rho defaults in fixtures to match new PFAConfig.
  - Added TestNormaliseMastery class.
  - Fixed TestValidation: γ < ρ case now uses realistic values.
  - Updated cold-start probability to match new gamma/rho defaults.
  - Updated test_probability_increases_after_correct comment.
"""

import math
import sys
import os
from datetime import datetime, timedelta, timezone

import pytest

sys.path.insert(0, os.path.dirname(__file__))

from pfa_calculator import (
    apply_time_decay_to_scores,
    compute_time_decay,
    get_difficulty_weight,
    normalise_mastery,
    sigmoid,
    update_score_incrementally,
    validate_parameters,
)
from pfa_engine import predict_probability, update_after_attempt
from pfa_models import DimensionType, PFAConfig, PFAScore, Question
from pfa_store import InMemoryPFAStore


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def config():
    return PFAConfig()          # v2.2 defaults: γ=0.30, ρ=-0.20


@pytest.fixture
def store():
    return InMemoryPFAStore()


@pytest.fixture
def q_pharma():
    return Question(
        question_id="q1",
        text="Test question",
        options=["A", "B", "C", "D"],
        correct_index=0,
        explanation="Explanation here.",
        subject="Pharmacology",
        topic="Cardiovascular Drugs",
        competency="Diagnosis",
        thinking_level="HoT",
        organ_system="Cardiovascular",
        disease_tag="Hypertension",
        difficulty=4,
    )


def now():
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# sigmoid
# ---------------------------------------------------------------------------

class TestSigmoid:
    def test_midpoint(self):
        assert sigmoid(0) == 0.5

    def test_positive(self):
        assert abs(sigmoid(2) - 0.88) < 0.01

    def test_negative(self):
        assert abs(sigmoid(-2) - 0.12) < 0.01

    def test_large_positive_clamp(self):
        assert sigmoid(1000) == 1.0

    def test_large_negative_clamp(self):
        assert sigmoid(-1000) == 0.0


# ---------------------------------------------------------------------------
# compute_time_decay
# ---------------------------------------------------------------------------

class TestTimeDecay:
    def test_today(self):
        assert compute_time_decay(0, 0.95) == 1.0

    def test_one_day(self):
        assert abs(compute_time_decay(1, 0.95) - 0.95) < 1e-9

    def test_one_year_is_zero(self):
        assert compute_time_decay(365, 0.95) == 0.0

    def test_negative_days_raises(self):
        with pytest.raises(ValueError):
            compute_time_decay(-1, 0.95)


# ---------------------------------------------------------------------------
# get_difficulty_weight
# ---------------------------------------------------------------------------

class TestDifficultyWeight:
    def test_l1(self, config):
        assert get_difficulty_weight(1, config) == 0.2

    def test_l5(self, config):
        assert get_difficulty_weight(5, config) == 1.0

    def test_invalid_raises(self, config):
        with pytest.raises(ValueError):
            get_difficulty_weight(6, config)


# ---------------------------------------------------------------------------
# validate_parameters
# ---------------------------------------------------------------------------

class TestValidation:
    def test_valid_default(self, config):
        assert validate_parameters(config) is True

    def test_degenerate_gamma_zero(self, config):
        config.gamma_success = 0.0
        assert validate_parameters(config) is False

    def test_degenerate_gamma_negative(self, config):
        config.gamma_success = -0.1
        assert validate_parameters(config) is False

    def test_degenerate_rho_positive(self, config):
        config.rho_failure = 0.05
        assert validate_parameters(config) is False

    def test_gamma_less_than_abs_rho_is_invalid(self, config):
        # γ=0.05, ρ=-0.20 → γ < |ρ|  → invalid
        config.gamma_success = 0.05
        config.rho_failure   = -0.20
        assert validate_parameters(config) is False

    def test_gamma_greater_than_abs_rho_is_valid(self, config):
        # γ=0.30, ρ=-0.20 → γ >= |ρ|  → valid (default)
        assert validate_parameters(config) is True

    def test_out_of_bounds_gamma_high(self, config):
        config.gamma_success = 0.6   # > gamma_max=0.50
        assert validate_parameters(config) is False

    def test_out_of_bounds_rho_low(self, config):
        config.rho_failure = -0.35   # < rho_min=-0.30
        assert validate_parameters(config) is False


# ---------------------------------------------------------------------------
# normalise_mastery  (NEW in v2.2)
# ---------------------------------------------------------------------------

class TestNormaliseMastery:
    def test_zero_raw_mastery_gives_zero(self, config):
        """Cold-start (no history) should return 0.0."""
        assert normalise_mastery(0.0, config) == 0.0

    def test_positive_mastery_above_zero(self, config):
        """Some successes → normalised score > 0."""
        assert normalise_mastery(1.0, config) > 0.0

    def test_negative_mastery_is_zero(self, config):
        """More failures than successes → clamped to 0."""
        assert normalise_mastery(-2.0, config) == 0.0

    def test_large_mastery_approaches_one(self, config):
        """Very high mastery should approach 1.0."""
        assert normalise_mastery(100.0, config) > 0.95

    def test_output_in_unit_interval(self, config):
        for raw in [-5, -1, 0, 1, 3, 6, 12, 50]:
            val = normalise_mastery(float(raw), config)
            assert 0.0 <= val <= 1.0, f"Out of [0,1] for raw={raw}: {val}"


# ---------------------------------------------------------------------------
# update_score_incrementally
# ---------------------------------------------------------------------------

class TestUpdateScore:
    def _base_score(self, ws=1.0, wf=0.5):
        return PFAScore(
            student_id="s1",
            dimension_type=DimensionType.SUBJECT,
            dimension_value="Pharmacology",
            weighted_successes=ws,
            weighted_failures=wf,
            last_attempt_at=now(),
            total_attempts=5,
        )

    def test_correct_increases_ws(self, config):
        score   = self._base_score()
        updated = update_score_incrementally(score, True, 3, now(), config)
        assert updated.weighted_successes > score.weighted_successes

    def test_incorrect_increases_wf(self, config):
        score   = self._base_score()
        updated = update_score_incrementally(score, False, 3, now(), config)
        assert updated.weighted_failures > score.weighted_failures

    def test_total_attempts_incremented(self, config):
        score   = self._base_score()
        updated = update_score_incrementally(score, True, 3, now(), config)
        assert updated.total_attempts == score.total_attempts + 1

    def test_correct_does_not_change_wf(self, config):
        score   = self._base_score(wf=0.0)
        updated = update_score_incrementally(score, True, 3, now(), config)
        # wf should remain 0 (no decay on 0)
        assert updated.weighted_failures == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------------------
# Integration: full learning cycle
# ---------------------------------------------------------------------------

class TestLearningCycle:
    def test_probability_increases_after_correct(self, store, config, q_pharma):
        student = "alice"
        t = now()
        p1 = predict_probability(student, q_pharma, store, config, t)["probability"]
        update_after_attempt(student, q_pharma, True, store, config, t)
        p2 = predict_probability(student, q_pharma, store, config, t)["probability"]
        assert p2 > p1

    def test_probability_decreases_after_incorrect(self, store, config, q_pharma):
        student = "charlie"
        t = now()
        # First give a correct answer to get above baseline
        update_after_attempt(student, q_pharma, True, store, config, t)
        p1 = predict_probability(student, q_pharma, store, config, t)["probability"]
        update_after_attempt(student, q_pharma, False, store, config, t)
        p2 = predict_probability(student, q_pharma, store, config, t)["probability"]
        assert p2 < p1

    def test_general_catchall_updated(self, store, config, q_pharma):
        student = "bob"
        update_after_attempt(student, q_pharma, True, store, config, now())
        score = store.get_score(student, DimensionType.GENERAL, "overall")
        assert score is not None
        assert score.total_attempts == 1

    def test_cold_start_probability(self, store, config, q_pharma):
        """
        Cold-start with v2.2 defaults (γ=0.30, ρ=-0.20, β=-0.5):
        Active dims: subject(1.0), thinking(0.6), organ(0.7), disease(0.4),
                     topic(0.5), competency(0.8), general(0.3) → Σ=4.3
        logit = 4.3 × (-0.5) = -2.15  → sigmoid(-2.15) ≈ 0.1043
        """
        res = predict_probability("new", q_pharma, store, config, now())
        assert abs(res["probability"] - 0.1043) < 0.01

    def test_all_dims_updated(self, store, config, q_pharma):
        """7 dimensions should be updated (6 explicit + GENERAL)."""
        updated = update_after_attempt("diana", q_pharma, True, store, config, now())
        assert updated == 7

    def test_normalised_mastery_in_dimension_scores(self, store, config, q_pharma):
        """After a correct answer, normalised_mastery for each dim should be > 0."""
        student = "eve"
        update_after_attempt(student, q_pharma, True, store, config, now())
        result = predict_probability(student, q_pharma, store, config, now())
        for dim, info in result["dimension_scores"].items():
            assert "normalised_mastery" in info, f"Missing normalised_mastery for {dim}"
            assert 0.0 <= info["normalised_mastery"] <= 1.0

    def test_mastery_diverges_across_different_subjects(self, store, config):
        """
        Two questions from different subjects should produce different
        subject-dimension mastery scores.
        """
        q_a = Question(
            question_id="qa", text="Q", options=["A"], correct_index=0,
            explanation="", subject="Pharmacology", topic=None,
            competency="Diagnosis", thinking_level="HoT",
            organ_system=None, disease_tag=None, difficulty=3,
        )
        q_b = Question(
            question_id="qb", text="Q", options=["A"], correct_index=0,
            explanation="", subject="Physiology", topic=None,
            competency="Diagnosis", thinking_level="HoT",
            organ_system=None, disease_tag=None, difficulty=3,
        )
        student = "frank"
        t = now()
        # Answer Pharmacology correctly many times, Physiology not at all
        for _ in range(5):
            update_after_attempt(student, q_a, True, store, config, t)

        scores = store.get_student_scores(student)
        pharm = next(
            (s for s in scores
             if s.dimension_type == DimensionType.SUBJECT
             and s.dimension_value == "Pharmacology"), None
        )
        physio = next(
            (s for s in scores
             if s.dimension_type == DimensionType.SUBJECT
             and s.dimension_value == "Physiology"), None
        )

        assert pharm is not None
        assert physio is None   # never answered a Physiology question
        assert pharm.weighted_successes > 0
