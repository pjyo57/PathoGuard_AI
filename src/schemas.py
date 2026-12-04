from enum import Enum
from math import isfinite

from pydantic import (
    BaseModel,
    Field,
    ConfigDict,
    field_validator,
)

CLASSES = ("NC", "G3", "G4", "G5")


class DecisionStatus(str, Enum):
    PROVISIONAL = "PROVISIONAL"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"
    INVALID_INPUT = "INVALID_INPUT"


class VisionPrediction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)
    model_version: str = Field(min_length=1)
    probabilities: dict[str, float]
    image_quality_ok: bool | None = None

    @field_validator("probabilities")
    @classmethod
    def validate_probabilities(cls, values):
        if set(values) != set(CLASSES):
            raise ValueError(
                "Expected exactly NC, G3, G4, G5"
            )

        for value in values.values():
            if not isfinite(value):
                raise ValueError(
                    "Probabilities must be finite"
                )

            if not 0 <= value <= 1:
                raise ValueError(
                    "Probabilities must be between 0 and 1"
                )

        if abs(sum(values.values()) - 1.0) > 1e-4:
            raise ValueError(
                "Probabilities must sum to 1"
            )

        return values


class DecisionPolicy(BaseModel):
    confidence_threshold: float | None = Field(
        default=None, ge=0, le=1
    )
    entropy_threshold: float | None = Field(
        default=None, ge=0, le=1
    )


class DecisionResult(BaseModel):
    case_id: str | None = None
    model_version: str | None = None
    predicted_class: str | None = None

    confidence: float | None = Field(
        default=None, ge=0, le=1
    )

    entropy: float | None = Field(
        default=None, ge=0, le=1
    )

    status: DecisionStatus
    reasons: list[str]

    human_review_required: bool = True
    review_status: str = "PENDING"

    disclaimer: str = (
        "Research prototype. Not a clinical diagnosis."
    )
