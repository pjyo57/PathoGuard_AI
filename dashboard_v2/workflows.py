import re
from typing import Any


DECISION_ACTIONS = {
    "ROUTINE_REVIEW": "Standard review",
    "UNCERTAIN_REVIEW": "Detailed review",
    "HIGH_PRIORITY": "Priority review",
    "QUALITY_REVIEW": "Replace image",
    "INVALID_INPUT": "Correct input",
}

QUALITY_REASON_TEXT = {
    "LOW_SHARPNESS": "Insufficient sharpness; the patch may be blurred.",
    "LOW_CONTRAST": "Image contrast is below the quality threshold.",
    "UNDEREXPOSED": "Image brightness is below the quality threshold.",
    "OVEREXPOSED": "Image brightness is above the quality threshold.",
    "LOW_TISSUE_CONTENT": "The patch contains too little tissue content.",
    "INVALID_IMAGE_CONTRACT": "Expected a 96 × 96 RGB uint8 image.",
}

_CASE_REFERENCE = re.compile(
    r"\b(?:this|current|uploaded|my)\s+"
    r"(?:research\s+)?(?:image|patch|case|assessment)\b"
    r"|\b(?:this|latest)\s+(?:assessment|result)\b"
    r"|\bits\b",
    re.IGNORECASE,
)

_CLINICAL_REQUEST = re.compile(
    r"\b(?:"
    r"this patient|the patient|patient diagnosis|"
    r"diagnos(?:e|is|tic)|cancer stage|stage [iv1-4]+|"
    r"treatment recommendation|chemotherapy|prognos(?:is|tic)|"
    r"survival probability|gleason(?: grade)?|"
    r"(?:does|is)\s+(?:(?:this|the|current|uploaded)\s+){1,3}"
    r"(?:research\s+)?(?:image|patch)\s+"
    r"(?:show|have|contain|indicate)\s+(?:cancer|tumou?r)|"
    r"(?:is|does)\s+(?:(?:this|the|current|uploaded)\s+){1,3}"
    r"(?:research\s+)?(?:image|patch)\s+"
    r"(?:cancerous|positive)"
    r")\b",
    re.IGNORECASE,
)


def recommended_action(decision: str) -> str:
    return DECISION_ACTIONS.get(decision, "Review decision")


def explain_quality_reason(reason: str) -> str:
    return QUALITY_REASON_TEXT.get(
        reason,
        reason.replace("_", " ").capitalize(),
    )


def answer_current_case_question(
    question: str,
    record: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if _CLINICAL_REQUEST.search(question):
        return {
            "status": "OUT_OF_SCOPE",
            "answerable": False,
            "released_claims": [],
            "blocked_claims": [],
            "retrieved_sources": [],
            "message": (
                "PathoGuard cannot provide a patient diagnosis, "
                "cancer stage, prognosis or treatment recommendation."
            ),
        }

    if not _CASE_REFERENCE.search(question):
        return None

    if record is None:
        return {
            "status": "NO_CURRENT_ASSESSMENT",
            "answerable": False,
            "released_claims": [],
            "blocked_claims": [],
            "retrieved_sources": [],
            "message": "Run an assessment before asking about its result.",
        }

    assessment = record["assessment"]
    text = question.casefold()
    asks_quality = bool(
        re.search(r"\bquality|sharpness|contrast|brightness|tissue\b", text)
    )
    asks_score = bool(
        re.search(r"\bscore|probabilit(?:y|ies)|confidence|calibrat|raw\b", text)
    )
    asks_review = bool(
        re.search(r"\breview|acknowledg|human oversight\b", text)
    )
    asks_decision = bool(
        re.search(
            r"\bdecision|triage|priority|action|status|prediction|predicted\b",
            text,
        )
    )

    claims: list[dict[str, Any]] = [
        {
            "source": "CURRENT_CASE_RECORD",
            "field": "case_id",
            "value": assessment.get("case_id", "Input rejected before case creation"),
        }
    ]

    if asks_decision or not (asks_quality or asks_score or asks_review):
        decision = assessment["decision"]
        claims.extend([
            {
                "source": "CURRENT_CASE_RECORD",
                "field": "decision",
                "value": decision,
            },
            {
                "source": "CURRENT_CASE_RECORD",
                "field": "recommended_action",
                "value": recommended_action(decision),
            },
        ])

    if asks_quality or not (asks_decision or asks_score or asks_review):
        quality = assessment.get("quality")
        if quality is None:
            claims.append({
                "source": "CURRENT_CASE_RECORD",
                "field": "quality_status",
                "value": "Not run; input contract rejected.",
            })
        else:
            claims.extend([
                {
                    "source": "CURRENT_CASE_RECORD",
                    "field": "quality_passed",
                    "value": quality["passed"],
                },
                {
                    "source": "CURRENT_CASE_RECORD",
                    "field": "quality_reasons",
                    "value": [
                        explain_quality_reason(reason)
                        for reason in quality["reasons"]
                    ],
                },
            ])
            if asks_quality:
                claims.append({
                    "source": "CURRENT_CASE_RECORD",
                    "field": "quality_metrics",
                    "value": quality["metrics"],
                })

    if asks_score or not (asks_quality or asks_decision or asks_review):
        if assessment.get("inference_performed") is True:
            claims.extend([
                {
                    "source": "CURRENT_CASE_RECORD",
                    "field": "raw_score",
                    "value": assessment.get("raw_score"),
                },
                {
                    "source": "CURRENT_CASE_RECORD",
                    "field": "calibrated_score",
                    "value": assessment.get("calibrated_score"),
                },
            ])
        else:
            claims.append({
                "source": "CURRENT_CASE_RECORD",
                "field": "score_status",
                "value": "Unavailable; model inference was blocked.",
            })

    if asks_review:
        review = record.get("review")
        claims.append({
            "source": "CURRENT_CASE_RECORD",
            "field": "review_status",
            "value": (
                review.get("status")
                if review
                else assessment.get("review_status", "PENDING")
            ),
        })
        claims.append({
            "source": "CURRENT_CASE_RECORD",
            "field": "human_review_required",
            "value": assessment.get("human_review_required", True),
        })

    return {
        "status": "CURRENT_CASE_RECORD",
        "answerable": True,
        "case_id": assessment.get("case_id"),
        "released_claims": claims,
        "blocked_claims": [],
        "retrieved_sources": ["CURRENT_CASE_RECORD"],
    }
