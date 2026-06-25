from __future__ import annotations

import unittest
from unittest.mock import patch

from validation_rag.batch_validate import (
    RETRIEVAL_MISS_CONFIRMED_CORRECT,
    _bayesian_posterior_scores,
    _finalize_report_row,
    _merge_human_review,
    _probability_risk_scores,
)


def _score(**overrides):
    row = {
        "verdict": "MEDICAL_UNCERTAIN",
        "confidence": 0.0,
        "supported": False,
        "evidence_quality": "LOW",
        "retrieval_quality": "LOW",
        "answer_disagreement": False,
        "error": None,
    }
    row.update(overrides)
    return _probability_risk_scores(row)["probability_score_percent"]


class ProbabilityScoringTest(unittest.TestCase):
    def test_correct_high_confidence_scores_high(self):
        score = _score(
            verdict="CORRECT",
            confidence=0.9,
            supported=True,
            evidence_quality="HIGH",
            retrieval_quality="HIGH",
        )
        self.assertGreater(score, 85)

    def test_incorrect_high_confidence_scores_low(self):
        score = _score(
            verdict="INCORRECT",
            confidence=0.75,
            supported=True,
            evidence_quality="HIGH",
            retrieval_quality="HIGH",
            answer_disagreement=True,
        )
        self.assertLess(score, 30)

    def test_medical_uncertain_stays_near_middle(self):
        score = _score(
            verdict="MEDICAL_UNCERTAIN",
            confidence=0.0,
            supported=False,
            evidence_quality="LOW",
            retrieval_quality="LOW",
        )
        self.assertGreaterEqual(score, 40)
        self.assertLessEqual(score, 60)

    def test_correct_low_confidence_stays_correct_but_lower(self):
        low_score = _score(
            verdict="CORRECT",
            confidence=0.4,
            supported=True,
            evidence_quality="LOW",
            retrieval_quality="LOW",
        )
        high_score = _score(
            verdict="CORRECT",
            confidence=0.9,
            supported=True,
            evidence_quality="HIGH",
            retrieval_quality="HIGH",
        )
        self.assertGreaterEqual(low_score, 70)
        self.assertLess(low_score, high_score)

    def test_incorrect_low_confidence_stays_low(self):
        score = _score(
            verdict="INCORRECT",
            confidence=0.3,
            supported=False,
            evidence_quality="LOW",
            retrieval_quality="LOW",
        )
        self.assertLessEqual(score, 30)


class BayesianPosteriorScoringTest(unittest.TestCase):
    def test_correct_strong_evidence_has_high_posterior(self):
        scores = _bayesian_posterior_scores(
            {
                "verdict": "CORRECT",
                "supported": True,
                "evidence_quality": "HIGH",
                "retrieval_quality": "HIGH",
            }
        )

        self.assertGreater(scores["posterior_correct_probability_percent"], 90)
        self.assertEqual(scores["posterior_risk_label"], "Low risk")

    def test_incorrect_strong_evidence_overcomes_prior(self):
        scores = _bayesian_posterior_scores(
            {
                "verdict": "INCORRECT",
                "supported": True,
                "evidence_quality": "HIGH",
                "retrieval_quality": "HIGH",
            }
        )

        self.assertLess(scores["posterior_correct_probability_percent"], 50)

    def test_medical_uncertain_posterior_stays_near_middle(self):
        scores = _bayesian_posterior_scores(
            {
                "verdict": "MEDICAL_UNCERTAIN",
                "supported": False,
                "evidence_quality": "LOW",
                "retrieval_quality": "LOW",
            }
        )

        self.assertGreaterEqual(scores["posterior_correct_probability_percent"], 40)
        self.assertLessEqual(scores["posterior_correct_probability_percent"], 60)

    def test_prior_override_changes_posterior_sensibly(self):
        row = {
            "verdict": "CORRECT",
            "supported": False,
            "evidence_quality": "MEDIUM",
            "retrieval_quality": "MEDIUM",
        }
        with patch.dict("os.environ", {"BAYESIAN_PRIOR_CORRECT": "0.55"}):
            lower_prior = _bayesian_posterior_scores(row)
        with patch.dict("os.environ", {"BAYESIAN_PRIOR_CORRECT": "0.90"}):
            higher_prior = _bayesian_posterior_scores(row)

        self.assertEqual(lower_prior["prior_correct_probability"], 0.55)
        self.assertEqual(higher_prior["prior_correct_probability"], 0.90)
        self.assertLess(
            lower_prior["posterior_correct_probability_percent"],
            higher_prior["posterior_correct_probability_percent"],
        )

    def test_finalized_report_keeps_existing_and_bayesian_scores(self):
        row = _finalize_report_row(
            {
                "verdict": "CORRECT",
                "marked_answer": "A",
                "proposed_answer": "A",
                "supported": True,
                "confidence": 0.9,
                "evidence": [{"source": "test", "chunk_id": "1"}],
                "evidence_quality": "HIGH",
                "retrieval_quality": "HIGH",
            }
        )

        self.assertIn("probability_score_percent", row)
        self.assertIn("risk_score_percent", row)
        self.assertIn("posterior_correct_probability_percent", row)
        self.assertIn("posterior_risk_percent", row)


class HumanReviewMergeTest(unittest.TestCase):
    def test_marks_reviewed_row_without_changing_system_verdict(self):
        rows = [{"question_id": "q1", "verdict": "MEDICAL_UNCERTAIN"}]

        merged = _merge_human_review(rows, {"q1": "CORRECT"})

        self.assertEqual(merged[0]["verdict"], "MEDICAL_UNCERTAIN")
        self.assertEqual(merged[0]["human_verdict"], "CORRECT")
        self.assertTrue(merged[0]["human_reviewed"])
        self.assertEqual(
            merged[0]["final_review_status"],
            RETRIEVAL_MISS_CONFIRMED_CORRECT,
        )

    def test_unreviewed_row_uses_system_verdict_as_final_status(self):
        rows = [{"question_id": "q2", "verdict": "CORRECT"}]

        merged = _merge_human_review(rows, {})

        self.assertEqual(merged[0]["human_verdict"], "")
        self.assertFalse(merged[0]["human_reviewed"])
        self.assertEqual(merged[0]["final_review_status"], "CORRECT")


if __name__ == "__main__":
    unittest.main()
