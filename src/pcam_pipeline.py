import hashlib
import time
from uuid import uuid4

import numpy as np
from scipy.special import softmax

from src.audit import log_event
from src.model import PathologyModel
from src.quality import QualityGate
from src.triage import TriageEngine


class PCamPipeline:

    def __init__(self, model=None, quality=None, triage=None):

        self.model = (
            model if model is not None
            else PathologyModel()
        )

        self.quality = (
            quality if quality is not None
            else QualityGate()
        )

        self.triage = (
            triage if triage is not None
            else TriageEngine()
        )

    def assess(self, image):

        start = time.perf_counter()

        image = np.asarray(image)

        result = {
            "case_id": "pcam-" + uuid4().hex,
            "dataset": "PatchCamelyon",
            "model_version": "pcam-resnet50-v1",
            "model_sha256": self.model.fingerprint,
            "policy_version": self.triage.version,
            "human_review_required": True,
            "review_status": "PENDING",
            "clinical_validation": False,
            "raw_score": None,
            "calibrated_score": None,
            "quality": None,
            "inference_performed": False,
            "reasons": [],
            "disclaimer": (
                "Research prototype. Patch-level "
                "assessment, not clinical diagnosis."
            )
        }

        if (
            image.shape != (96, 96, 3)
            or image.dtype != np.uint8
        ):
            result["decision"] = "INVALID_INPUT"
            result["reasons"] = ["INVALID_IMAGE_CONTRACT"]

        else:

            result["image_sha256"] = hashlib.sha256(
                image.tobytes()
            ).hexdigest()

            quality = self.quality.assess(image)
            result["quality"] = quality

            if not quality["passed"]:

                result["decision"] = "QUALITY_REVIEW"
                result["reasons"] = quality["reasons"]

            else:

                logits = self.model.predict(
                    image[None, ...]
                ).detach().cpu().numpy()

                decision = self.triage.predict(logits)[0]

                result["raw_score"] = float(
                    softmax(logits, axis=1)[0, 1]
                )

                result.update(decision)

                result["inference_performed"] = True

                result["reasons"] = [
                    "CALIBRATED_TRIAGE_POLICY"
                ]

        result["latency_ms"] = (
            time.perf_counter() - start
        ) * 1000

        log_event("PCAM_ASSESSMENT", result)
        return result
