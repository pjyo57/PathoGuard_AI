from src.grounding import ClaimVerifier
from src.audit import log_event


class PCamReportGenerator:

    def __init__(self, verifier=None):
        self.verifier = (
            verifier if verifier is not None
            else ClaimVerifier()
        )

    def generate(self, assessment, extra_claims=None):

        claims = []

        fields = [
            "decision",
            "inference_performed",
            "human_review_required",
            "clinical_validation",
            "model_version",
            "policy_version"
        ]

        if assessment["inference_performed"]:
            fields.extend([
                "raw_score",
                "calibrated_score"
            ])

        for field in fields:
            claims.append({
                "source": "CASE",
                "field": field,
                "value": assessment[field]
            })

        claims.extend([
            {
                "source": "PG-SCOPE",
                "field": "clinical_approval",
                "value": False
            },
            {
                "source": "PG-SCOPE",
                "field": "human_review_required",
                "value": True
            }
        ])

        if extra_claims:
            claims.extend(extra_claims)

        verified = [
            self.verifier.verify(c, assessment)
            for c in claims
        ]

        released = [
            c["claim"] for c in verified
            if c["release"]
        ]

        blocked = [
            c for c in verified
            if not c["release"]
        ]

        report = {
            "case_id": assessment["case_id"],
            "decision": assessment["decision"],
            "human_review_required": True,
            "clinical_validation": False,
            "report_mode": "structured_verified",
            "released_claims": released,
            "blocked_claims": blocked,
            "grounding_summary": {
                "total": len(verified),
                "supported": len(released),
                "blocked": len(blocked)
            },
            "disclaimer": (
                "Research prototype for patch-level "
                "review prioritization. "
                "Not a patient-level diagnosis."
            )
        }

        log_event("PCAM_REPORT", report)

        return report
