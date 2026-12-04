import math

from pydantic import ValidationError

from src.schemas import (
    CLASSES,
    VisionPrediction,
    DecisionPolicy,
    DecisionResult,
    DecisionStatus,
)


def normalized_entropy(
    probabilities: dict[str, float]
) -> float:

    entropy = -sum(
        p * math.log(p)
        for p in probabilities.values()
        if p > 0
    )

    normalized = entropy / math.log(
        len(probabilities)
    )

    return max(0.0, min(1.0, normalized))


def assess_prediction(
    payload: dict,
    policy: DecisionPolicy,
) -> DecisionResult:

    try:
        prediction = VisionPrediction.model_validate(
            payload
        )

    except ValidationError:
        return DecisionResult(
            status=DecisionStatus.INVALID_INPUT,
            reasons=["INVALID_MODEL_OUTPUT"],
        )

    probabilities = prediction.probabilities

    predicted_class = max(
        CLASSES,
        key=lambda label: probabilities[label],
    )

    confidence = probabilities[predicted_class]

    entropy = normalized_entropy(probabilities)

    reasons = []

    # Quality gate: fail closed when unknown.
    if prediction.image_quality_ok is not True:
        reasons.append(
            "IMAGE_QUALITY_FAILED_OR_UNVERIFIED"
        )

    # Detect tied maximum probabilities.
    tied = sum(
        abs(p - confidence) < 1e-8
        for p in probabilities.values()
    )

    if tied > 1:
        reasons.append("AMBIGUOUS_PREDICTION")

    # Never silently use unvalidated thresholds.
    if (
        policy.confidence_threshold is None
        or policy.entropy_threshold is None
    ):
        reasons.append("POLICY_NOT_CONFIGURED")

    else:
        if confidence < policy.confidence_threshold:
            reasons.append("LOW_CONFIDENCE")

        if entropy > policy.entropy_threshold:
            reasons.append("HIGH_ENTROPY")

    if reasons:
        status = DecisionStatus.REVIEW_REQUIRED
    else:
        status = DecisionStatus.PROVISIONAL
        reasons = ["CONFIGURED_CHECKS_PASSED"]

    return DecisionResult(
        case_id=prediction.case_id,
        model_version=prediction.model_version,
        predicted_class=predicted_class,
        confidence=confidence,
        entropy=entropy,
        status=status,
        reasons=reasons,
        human_review_required=True,
        review_status="PENDING",
    )
