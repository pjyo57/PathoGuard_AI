from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import service.app as api
import src.audit as audit
from src.image_input import load_test_patch
from src.pcam_pipeline import PCamPipeline
from src.rag.retriever import HybridRetriever
from dashboard_v2.workflows import answer_current_case_question


ROOT = Path(__file__).resolve().parents[1]


def image_upload(image: np.ndarray) -> bytes:
    buffer = BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


def test_local_and_api_assessment_parity_for_real_patches_and_rejections(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(audit, "AUDIT_PATH", tmp_path / "events.jsonl")
    local = PCamPipeline()

    cases = [
        (load_test_patch(350)[0], "ROUTINE_REVIEW"),
        (load_test_patch(9)[0], "UNCERTAIN_REVIEW"),
        (load_test_patch(26)[0], "HIGH_PRIORITY"),
        (np.full((96, 96, 3), 255, dtype=np.uint8), "QUALITY_REVIEW"),
    ]

    with TestClient(api.app) as client:
        for image, expected_decision in cases:
            local_result = local.assess(image)
            response = client.post(
                "/assess",
                files={
                    "file": (
                        "patch.png",
                        image_upload(image),
                        "image/png",
                    )
                },
            )
            assert response.status_code == 200
            api_result = response.json()["assessment"]

            assert local_result["decision"] == expected_decision
            assert api_result["decision"] == local_result["decision"]
            assert api_result["inference_performed"] is local_result["inference_performed"]
            assert api_result["reasons"] == local_result["reasons"]
            assert api_result["quality"] == local_result["quality"]
            assert api_result["raw_score"] == pytest.approx(
                local_result["raw_score"], abs=1e-7
            ) if local_result["raw_score"] is not None else api_result["raw_score"] is None
            assert api_result["calibrated_score"] == pytest.approx(
                local_result["calibrated_score"], abs=1e-7
            ) if local_result["calibrated_score"] is not None else api_result["calibrated_score"] is None

        invalid = np.zeros((32, 32, 3), dtype=np.uint8)
        local_invalid = local.assess(invalid)
        response = client.post(
            "/assess",
            files={
                "file": (
                    "invalid.png",
                    image_upload(invalid),
                    "image/png",
                )
            },
        )
        assert response.status_code == 422
        assert local_invalid["decision"] == "INVALID_INPUT"
        assert local_invalid["inference_performed"] is False
        assert local_invalid["raw_score"] is None
        assert local_invalid["calibrated_score"] is None


def test_current_case_questions_read_only_actual_assessment_fields():
    record = {
        "assessment": {
            "case_id": "pcam-real-case",
            "decision": "UNCERTAIN_REVIEW",
            "inference_performed": True,
            "raw_score": 0.3,
            "calibrated_score": 0.42,
            "human_review_required": True,
            "review_status": "PENDING",
            "quality": {
                "passed": True,
                "reasons": [],
                "metrics": {"sharpness": 123.0},
            },
        },
        "review": None,
        "reference_label": 1,
    }

    result = answer_current_case_question(
        "What is the calibrated score for this uploaded image?",
        record,
    )

    assert result is not None
    assert result["status"] == "CURRENT_CASE_RECORD"
    assert result["case_id"] == "pcam-real-case"
    assert {
        claim["field"]: claim["value"]
        for claim in result["released_claims"]
    }["calibrated_score"] == 0.42
    assert all(
        claim["field"] != "reference_label"
        for claim in result["released_claims"]
    )


@pytest.mark.parametrize(
    "question",
    [
        "What is this patient's cancer stage?",
        "Does this uploaded image show cancer?",
        "What treatment should the patient receive?",
    ],
)
def test_current_case_questions_refuse_clinical_decisions(question):
    result = answer_current_case_question(
        question,
        {"assessment": {"decision": "HIGH_PRIORITY"}},
    )
    assert result is not None
    assert result["status"] == "OUT_OF_SCOPE"
    assert result["released_claims"] == []


@pytest.mark.parametrize(
    "question,expected_source",
    [
        ("What is the test AUROC?", "PG-BASELINE"),
        ("What was the test-set sensitivity?", "PG-BASELINE"),
        ("What positive capture did triage get on test?", "PG-TEST"),
        ("What happened to the images under blur?", "PG-ROBUSTNESS"),
    ],
)
def test_custom_internal_questions_retrieve_relevant_evidence(
    question,
    expected_source,
):
    retriever = HybridRetriever(
        ROOT / "data/knowledge_base/pcam_internal_evidence.json"
    )
    matches = retriever.search(question, top_k=3)
    assert expected_source in {document["id"] for document in matches}
