import numpy as np
import pytest
import torch

from src.pcam_pipeline import PCamPipeline
from src.triage import TriageEngine


class FakeModel:
    fingerprint = "test-fingerprint"

    def __init__(self, logits):
        self.logits = logits
        self.calls = 0

    def predict(self, images):
        self.calls += 1
        return torch.tensor([self.logits])


class FakeQuality:
    def __init__(self, passed):
        self.passed = passed

    def assess(self, image):
        return {
            "passed": self.passed,
            "reasons": [] if self.passed
            else ["LOW_SHARPNESS"]
        }


@pytest.fixture(autouse=True)
def disable_audit(monkeypatch):
    monkeypatch.setattr(
        "src.pcam_pipeline.log_event",
        lambda *args, **kwargs: None
    )


@pytest.mark.parametrize(
    "logits,expected",
    [
        ([10., -10.], "ROUTINE_REVIEW"),
        ([0., 0.], "UNCERTAIN_REVIEW"),
        ([-10., 10.], "HIGH_PRIORITY")
    ]
)
def test_routes(logits, expected):
    model = FakeModel(logits)

    pipeline = PCamPipeline(
        model=model,
        quality=FakeQuality(True),
        triage=TriageEngine()
    )

    result = pipeline.assess(
        np.zeros((96, 96, 3), dtype=np.uint8)
    )

    assert result["decision"] == expected
    assert result["human_review_required"]
    assert result["inference_performed"]
    assert model.calls == 1


def test_quality_bypass():
    model = FakeModel([0., 0.])

    pipeline = PCamPipeline(
        model=model,
        quality=FakeQuality(False),
        triage=TriageEngine()
    )

    result = pipeline.assess(
        np.zeros((96, 96, 3), dtype=np.uint8)
    )

    assert result["decision"] == "QUALITY_REVIEW"
    assert result["calibrated_score"] is None
    assert not result["inference_performed"]
    assert model.calls == 0


def test_invalid_input():
    model = FakeModel([0., 0.])

    pipeline = PCamPipeline(
        model=model,
        quality=FakeQuality(True),
        triage=TriageEngine()
    )

    result = pipeline.assess(
        np.zeros((32, 32, 3), dtype=np.uint8)
    )

    assert result["decision"] == "INVALID_INPUT"
    assert not result["inference_performed"]
    assert model.calls == 0
