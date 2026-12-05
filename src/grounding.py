import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CORPUS = (
    ROOT /
    "data/knowledge_base/pcam_internal_evidence.json"
)


class ClaimVerifier:

    ALLOWED_CASE_FIELDS = {
        "raw_score",
        "calibrated_score",
        "decision",
        "inference_performed",
        "human_review_required",
        "clinical_validation",
        "model_version",
        "model_sha256",
        "policy_version",
        "quality.passed"
    }

    OUT_OF_SCOPE = {
        "patient_diagnosis",
        "cancer_stage",
        "treatment",
        "prognosis",
        "gleason_grade"
    }

    def __init__(self, corpus_path=CORPUS):

        docs = json.loads(
            Path(corpus_path).read_text()
        )

        self.documents = {
            doc["id"]: doc for doc in docs
        }

    @staticmethod
    def resolve(data, field):

        for key in field.split("."):

            if isinstance(data, list):
                data = data[int(key)]
            else:
                data = data[key]

        return data

    @staticmethod
    def matches(actual, claimed):

        if isinstance(actual, bool):
            return (
                isinstance(claimed, bool)
                and actual == claimed
            )

        if isinstance(actual, (int, float)):

            if type(claimed) not in (int, float):
                return False

            return math.isclose(
                actual,
                claimed,
                rel_tol=1e-6,
                abs_tol=1e-8
            )

        return (
            type(actual) is type(claimed)
            and actual == claimed
        )

    def verify(self, claim, assessment=None):

        result = {
            "claim": claim,
            "status": "UNSUPPORTED",
            "release": False
        }

        source = claim.get("source")
        field = claim.get("field")

        if not isinstance(field, str):
            result["reason"] = "INVALID_FIELD"
            return result

        if "value" not in claim:
            result["reason"] = "MISSING_VALUE"
            return result

        if field in self.OUT_OF_SCOPE:

            result["status"] = "OUT_OF_SCOPE"
            result["reason"] = "PATCH_LEVEL_ONLY"

            return result

        if source == "CASE":

            if (
                assessment is None
                or field not in self.ALLOWED_CASE_FIELDS
            ):
                result["reason"] = "UNKNOWN_CASE_FIELD"
                return result

            data = assessment

        elif source == "PG-SCOPE":

            data = {
                "clinical_validation": False,
                "clinical_approval": False,
                "human_review_required": True,
                "patient_level_diagnosis": False
            }

        elif source in self.documents:

            data = self.documents[source].get("data")

            if data is None:
                result["reason"] = "NO_STRUCTURED_DATA"
                return result

        else:

            result["reason"] = "UNKNOWN_SOURCE"
            return result

        try:

            actual = self.resolve(data, field)

        except (
            KeyError,
            IndexError,
            TypeError,
            ValueError
        ):

            result["reason"] = "EVIDENCE_NOT_FOUND"
            return result

        result["actual_value"] = actual

        if actual is None:

            result["reason"] = "VALUE_UNAVAILABLE"
            return result

        if self.matches(actual, claim["value"]):

            result["status"] = "SUPPORTED"
            result["release"] = True
            result["reason"] = "EVIDENCE_MATCH"

        else:

            result["status"] = "CONTRADICTED"
            result["reason"] = "EVIDENCE_MISMATCH"

        return result
