import pytest

from src.schemas import (
    DecisionPolicy,
    DecisionStatus,
)

from src.decision import (
    assess_prediction,
    normalized_entropy,
)


# Synthetic test thresholds only.
POLICY = DecisionPolicy(
    confidence_threshold=0.80,
    entropy_threshold=0.60,
)


def make_payload(probabilities, quality=True):
    return {
        "case_id": "test-case",
        "model_version": "synthetic-test-v1",
        "probabilities": probabilities,
        "image_quality_ok": quality,
    }


HIGH_CONFIDENCE = {
    "NC": 0.02,
    "G3": 0.03,
    "G4": 0.90,
    "G5": 0.05,
}


def test_high_confidence():
    result = assess_prediction(
        make_payload(HIGH_CONFIDENCE),
        POLICY,
    )

    assert result.status == DecisionStatus.PROVISIONAL
    assert result.predicted_class == "G4"
    assert result.human_review_required
    assert result.review_status == "PENDING"


def test_low_confidence():
    result = assess_prediction(
        make_payload({
            "NC": 0.20,
            "G3": 0.25,
            "G4": 0.35,
            "G5": 0.20,
        }),
        POLICY,
    )

    assert result.status == DecisionStatus.REVIEW_REQUIRED
    assert "LOW_CONFIDENCE" in result.reasons


def test_bad_image_quality():
    result = assess_prediction(
        make_payload(HIGH_CONFIDENCE, False),
        POLICY,
    )

    assert result.status == DecisionStatus.REVIEW_REQUIRED


def test_unknown_image_quality():
    result = assess_prediction(
        make_payload(HIGH_CONFIDENCE, None),
        POLICY,
    )

    assert result.status == DecisionStatus.REVIEW_REQUIRED


def test_unconfigured_policy():
    result = assess_prediction(
        make_payload(HIGH_CONFIDENCE),
        DecisionPolicy(),
    )

    assert result.status == DecisionStatus.REVIEW_REQUIRED
    assert "POLICY_NOT_CONFIGURED" in result.reasons


@pytest.mark.parametrize("probabilities", [
    {"NC": 0.5, "G3": 0.5},

    {"NC": -0.1, "G3": 0.2,
     "G4": 0.8, "G5": 0.1},

    {"NC": 0.5, "G3": 0.5,
     "G4": 0.5, "G5": 0.5},

    {"NC": float("nan"), "G3": 0.1,
     "G4": 0.8, "G5": 0.1},

    {"NC": float("inf"), "G3": 0.1,
     "G4": 0.8, "G5": 0.1},
])
def test_invalid_probabilities(probabilities):
    result = assess_prediction(
        make_payload(probabilities),
        POLICY,
    )

    assert result.status == DecisionStatus.INVALID_INPUT


def test_uniform_entropy():
    probabilities = {
        "NC": 0.25,
        "G3": 0.25,
        "G4": 0.25,
        "G5": 0.25,
    }

    assert normalized_entropy(
        probabilities
    ) == pytest.approx(1.0)


def test_zero_entropy():
    probabilities = {
        "NC": 1.0,
        "G3": 0.0,
        "G4": 0.0,
        "G5": 0.0,
    }

    assert normalized_entropy(
        probabilities
    ) == pytest.approx(0.0)


def test_ambiguous_prediction():
    result = assess_prediction(
        make_payload({
            "NC": 0.5,
            "G3": 0.5,
            "G4": 0.0,
            "G5": 0.0,
        }),
        POLICY,
    )

    assert "AMBIGUOUS_PREDICTION" in result.reasons
    assert result.status == DecisionStatus.REVIEW_REQUIRED


def test_ground_truth_rejected():
    payload = make_payload(HIGH_CONFIDENCE)
    payload["ground_truth"] = "G4"

    result = assess_prediction(payload, POLICY)

    assert result.status == DecisionStatus.INVALID_INPUT
