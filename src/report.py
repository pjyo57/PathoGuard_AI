from pydantic import BaseModel, Field

from src.schemas import (
    DecisionPolicy,
    DecisionResult,
    DecisionStatus,
)

from src.decision import assess_prediction
from src.rag.retriever import HybridRetriever


CLASS_QUERIES = {
    "NC": "Gleason grading applies to prostate carcinoma",
    "G3": "Gleason pattern 3 individually distinguishable glands",
    "G4": "Gleason pattern 4 cribriform fused glomeruloid glands",
    "G5": "Gleason pattern 5 solid tumor comedonecrosis",
}


class EvidenceItem(BaseModel):
    id: str
    source_id: str
    title: str
    url: str
    topic: str
    text: str
    retrieval_score: float


class AssessmentReport(BaseModel):
    decision: DecisionResult
    evidence: list[EvidenceItem] = Field(
        default_factory=list
    )
    summary: str
    evidence_status: str
    retrieval_method: str
    generation_method: str = "deterministic_template"
    limitations: list[str] = Field(
        default_factory=list
    )


def generate_report(
    payload: dict,
    policy: DecisionPolicy,
    retriever: HybridRetriever,
    method: str = "bm25",
) -> AssessmentReport:

    decision = assess_prediction(payload, policy)

    limitations = [
        "Research prototype, not a clinical diagnosis.",
        "Retrieved literature provides general context.",
        "Literature does not verify the uploaded image.",
        "Patch predictions cannot establish a patient-level Gleason score.",
        "Human review remains mandatory.",
    ]

    if decision.status == DecisionStatus.INVALID_INPUT:

        return AssessmentReport(
            decision=decision,
            summary="Invalid model output. Assessment stopped.",
            evidence_status="NOT_APPLICABLE",
            retrieval_method=method,
            limitations=limitations,
        )

    if decision.status == DecisionStatus.REVIEW_REQUIRED:

        summary = (
            "The system abstains from issuing a provisional "
            "classification. Priority human review is required. "
            "The classifier's candidate output is "
            f"{decision.predicted_class}, but the reliability "
            "checks did not all pass."
        )

        query = (
            "Expert interpretation uncertainty "
            "prostate carcinoma grading different patterns"
        )

        allowed_topics = {
            "UNCERTAINTY",
            "MIXED_PATTERNS",
            "G3_G4",
        }

    else:

        summary = (
            f"The classifier proposes {decision.predicted_class} "
            f"with a maximum predicted probability of "
            f"{decision.confidence:.1%}. "
            "Configured reliability checks passed. "
            "This remains a provisional research output "
            "pending human review."
        )

        query = CLASS_QUERIES[
            decision.predicted_class
        ]

        allowed_topics = {
            decision.predicted_class
        }

    retrieved = retriever.search(
        query,
        top_k=len(retriever.documents),
        method=method,
    )

    evidence = []

    for item in retrieved:

        if item["topic"] not in allowed_topics:
            continue

        # Current NC passage is not evidence of benign tissue.
        if (
            decision.status == DecisionStatus.PROVISIONAL
            and decision.predicted_class == "NC"
        ):
            continue

        evidence.append(
            EvidenceItem.model_validate(item)
        )

        if len(evidence) == 3:
            break

    if evidence:

        evidence_status = "AVAILABLE"

        references = ", ".join(
            f"[{item.id}]" for item in evidence
        )

        summary += (
            " General literature context is available "
            f"in {references}."
        )

    else:

        evidence_status = "INSUFFICIENT"

        summary += (
            " Relevant supporting literature was not found "
            "in the current knowledge base."
        )

    return AssessmentReport(
        decision=decision,
        evidence=evidence,
        summary=summary,
        evidence_status=evidence_status,
        retrieval_method=method,
        limitations=limitations,
    )
