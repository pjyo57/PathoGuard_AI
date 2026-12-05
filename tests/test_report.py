import pytest

from src.report import generate_report
from src.schemas import DecisionPolicy, DecisionStatus
from src.rag.retriever import HybridRetriever


POLICY = DecisionPolicy(
    confidence_threshold=0.80,
    entropy_threshold=0.60,
)


@pytest.fixture(scope="module")
def retriever():
    return HybridRetriever()


def payload(probs):
    return {
        "case_id": "synthetic-test",
        "model_version": "synthetic-v1",
        "probabilities": dict(zip(
            ["NC", "G3", "G4", "G5"],
            probs,
        )),
        "image_quality_ok": True,
    }


def test_provisional_report(retriever):

    report = generate_report(
        payload([0.02, 0.03, 0.90, 0.05]),
        POLICY,
        retriever,
    )

    assert report.decision.status == DecisionStatus.PROVISIONAL
    assert report.decision.predicted_class == "G4"
    assert report.evidence_status == "AVAILABLE"
    assert report.evidence
    assert all(e.topic == "G4" for e in report.evidence)


def test_abstained_report(retriever):

    report = generate_report(
        payload([0.20, 0.25, 0.35, 0.20]),
        POLICY,
        retriever,
    )

    assert report.decision.status == DecisionStatus.REVIEW_REQUIRED
    assert "abstains" in report.summary
    assert report.decision.human_review_required


def test_invalid_report(retriever):

    report = generate_report(
        payload([0.5, 0.5, 0.5, 0.5]),
        POLICY,
        retriever,
    )

    assert report.decision.status == DecisionStatus.INVALID_INPUT
    assert report.evidence == []


def test_citation_integrity(retriever):

    report = generate_report(
        payload([0.02, 0.03, 0.90, 0.05]),
        POLICY,
        retriever,
    )

    known = {
        doc["id"]: doc
        for doc in retriever.documents
    }

    for evidence in report.evidence:
        assert evidence.id in known
        assert evidence.url == known[evidence.id]["url"]
        assert evidence.text == known[evidence.id]["text"]
        assert f"[{evidence.id}]" in report.summary


def test_insufficient_nc_evidence():
    retriever = HybridRetriever(excluded_topics=frozenset({"NC"}))

    report = generate_report(
        payload([0.95, 0.02, 0.02, 0.01]),
        POLICY,
        retriever,
    )

    assert report.evidence_status == "INSUFFICIENT"
    assert report.evidence == []


def test_unconfigured_policy(retriever):

    report = generate_report(
        payload([0.02, 0.03, 0.90, 0.05]),
        DecisionPolicy(),
        retriever,
    )

    assert report.decision.status == DecisionStatus.REVIEW_REQUIRED


def test_mandatory_review(retriever):

    report = generate_report(
        payload([0.02, 0.03, 0.90, 0.05]),
        POLICY,
        retriever,
    )

    assert report.decision.human_review_required
    assert report.decision.review_status == "PENDING"
    assert report.limitations


def test_nc_report_with_benign_literature(retriever):
    report = generate_report(
        payload([0.95, 0.02, 0.02, 0.01]),
        POLICY,
        retriever,
    )

    assert report.decision.status == DecisionStatus.PROVISIONAL
    assert report.evidence_status == "AVAILABLE"
    assert {item.id for item in report.evidence} == {"E009", "E011"}
