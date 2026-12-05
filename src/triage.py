import json
from pathlib import Path

import numpy as np

from scipy.special import softmax


ROOT = Path(__file__).resolve().parents[1]

POLICY_PATH = (
    ROOT / "artifacts/triage/triage_policy.json"
)


class TriageEngine:

    def __init__(self, path=POLICY_PATH):

        with open(path) as f:
            self.policy = json.load(f)

        self.version = self.policy[
            "policy_version"
        ]

        self.temperature = float(
            self.policy["temperature"]
        )

        selected = self.policy[
            "selected_policy"
        ]

        self.low = float(
            selected["low_threshold"]
        )

        self.high = float(
            selected["high_threshold"]
        )

        if not 0 <= self.low < self.high <= 1:
            raise ValueError("Invalid thresholds")

        if not np.isfinite(self.temperature):
            raise ValueError("Invalid temperature")

        if self.temperature <= 0:
            raise ValueError("Invalid temperature")

    def calibrate(self, logits):

        logits = np.asarray(
            logits,
            dtype=np.float64
        )

        if logits.ndim != 2 or logits.shape[1] != 2:
            raise ValueError("Expected Nx2 logits")

        if not np.isfinite(logits).all():
            raise ValueError("Invalid logits")

        return softmax(
            logits / self.temperature,
            axis=1
        )[:, 1]

    def route(self, probability):

        p = float(probability)

        if not np.isfinite(p) or not 0 <= p <= 1:
            raise ValueError("Invalid probability")

        if p <= self.low:
            return "ROUTINE_REVIEW"

        if p >= self.high:
            return "HIGH_PRIORITY"

        return "UNCERTAIN_REVIEW"

    def predict(self, logits):

        probabilities = self.calibrate(logits)

        return [
            {
                "calibrated_score": float(p),
                "decision": self.route(p),
                "policy_version": self.version,
                "human_review_required": True,
                "clinical_validation": False
            }
            for p in probabilities
        ]
