import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

QUALITY_PATH = (
    ROOT / "artifacts/robustness/quality_policy.json"
)


def quality_metrics(image):

    image = np.asarray(image)

    if image.shape != (96, 96, 3):
        raise ValueError("Expected 96x96 RGB image")

    if image.dtype != np.uint8:
        raise ValueError("Expected uint8 image")

    gray = cv2.cvtColor(
        image, cv2.COLOR_RGB2GRAY
    )

    return {
        "sharpness": float(
            cv2.Laplacian(
                gray, cv2.CV_64F
            ).var()
        ),
        "contrast": float(gray.std()),
        "brightness": float(gray.mean()),
        "tissue_fraction": float(
            (gray < 220).mean()
        )
    }


class QualityGate:

    def __init__(self, path=QUALITY_PATH):

        with open(path) as f:
            self.policy = json.load(f)

        self.thresholds = self.policy["thresholds"]

    def assess(self, image):

        metrics = quality_metrics(image)
        reasons = []

        t = self.thresholds

        if metrics["sharpness"] < t["min_sharpness"]:
            reasons.append("LOW_SHARPNESS")

        if metrics["contrast"] < t["min_contrast"]:
            reasons.append("LOW_CONTRAST")

        if metrics["brightness"] < t["min_brightness"]:
            reasons.append("UNDEREXPOSED")

        if metrics["brightness"] > t["max_brightness"]:
            reasons.append("OVEREXPOSED")

        if metrics["tissue_fraction"] < t["min_tissue"]:
            reasons.append("LOW_TISSUE_CONTENT")

        return {
            "passed": not reasons,
            "reasons": reasons,
            "metrics": metrics,
            "quality_policy_version":
                self.policy["version"]
        }
