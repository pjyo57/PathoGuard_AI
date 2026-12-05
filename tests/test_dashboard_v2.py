from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

import src.audit as audit
from src.api_client import PathoGuardAPIClient
from src.rag.evidence_assistant import EvidenceAssistant


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(
        audit,
        "AUDIT_PATH",
        tmp_path / "events.jsonl",
    )
    test_app = AppTest.from_file(
        str(ROOT / "dashboard_v2" / "app.py"),
        default_timeout=120,
    )
    test_app.run()
    assert not test_app.exception
    return test_app


def test_v2_loads(app):
    assert not app.exception
    nav = next(item for item in app.radio if item.label == "Workspace")
    assert "Architecture" not in nav.options
    assert nav.options == [
        "Overview",
        "Patch Assessment",
        "Evidence Assistant",
        "Model Assurance",
        "Human Review",
        "Operations",
    ]


@pytest.mark.parametrize(
    "scenario,decision,inference,score",
    [
        ("Routine review — patch 350", "ROUTINE_REVIEW", True, 0.01396747),
        ("Uncertain review — patch 9", "UNCERTAIN_REVIEW", True, 0.03934652),
        ("High priority — patch 26", "HIGH_PRIORITY", True, 0.90386599),
        ("Quality failure — blank image", "QUALITY_REVIEW", False, None),
        ("Invalid contract — 32 × 32 image", "INVALID_INPUT", False, None),
    ],
)
def test_v2_curated_assessment(
    app,
    scenario,
    decision,
    inference,
    score,
):
    nav = next(
        item for item in app.radio
        if item.label == "Workspace"
    )
    nav.set_value("Patch Assessment").run()

    selector = next(
        item for item in app.selectbox
        if item.label == "Demonstration scenario"
    )
    selector.select(scenario).run()

    button = next(
        item for item in app.button
        if item.label == "Run assessment"
    )
    button.click().run()

    assert not app.exception
    record = app.session_state["pcam_v2_assessment"]
    assessment = record["assessment"]
    assert assessment["decision"] == decision
    assert assessment["inference_performed"] is inference
    assert assessment["human_review_required"] is True
    assert assessment["clinical_validation"] is False
    review_metric = next(
        item for item in app.metric
        if item.label == "Review status"
    )
    assert review_metric.value == "Pending"
    action_caption = next(
        item for item in app.caption
        if item.value.startswith("Recommended action:")
    )
    expected_action = {
        "ROUTINE_REVIEW": "Standard review",
        "UNCERTAIN_REVIEW": "Detailed review",
        "HIGH_PRIORITY": "Priority review",
        "QUALITY_REVIEW": "Replace image",
        "INVALID_INPUT": "Correct input",
    }[decision]
    assert action_caption.value == f"Recommended action: {expected_action}"
    if decision in {"QUALITY_REVIEW", "INVALID_INPUT"}:
        assert not any(
            item.label in {"Raw model score", "Calibrated score"}
            for item in app.metric
        )
        assert any(
            item.value == "Verified rejection record"
            for item in app.subheader
        )
    else:
        assert any(item.label == "Calibrated score" for item in app.metric)
    if score is None:
        assert assessment["calibrated_score"] is None
    else:
        assert assessment["calibrated_score"] == pytest.approx(score, abs=1e-4)


def test_v2_sidebar_returns_to_patch_assessment(app):
    nav = next(item for item in app.radio if item.label == "Workspace")

    nav.set_value("Evidence Assistant").run()
    assert any(item.label == "Evidence source" for item in app.radio)

    nav = next(item for item in app.radio if item.label == "Workspace")
    nav.set_value("Patch Assessment").run()
    assert any(item.label == "Source" for item in app.radio)
    assert any(item.label == "Run assessment" for item in app.button)


def test_v2_warns_when_selected_input_changes(app):
    nav = next(item for item in app.radio if item.label == "Workspace")
    nav.set_value("Patch Assessment").run()

    selector = next(
        item for item in app.selectbox
        if item.label == "Demonstration scenario"
    )
    selector.select("Routine review — patch 350").run()
    next(item for item in app.button if item.label == "Run assessment").click().run()

    selector = next(
        item for item in app.selectbox
        if item.label == "Demonstration scenario"
    )
    selector.select("Uncertain review — patch 9").run()

    assert any(
        "result shown belongs to Routine review" in item.value
        for item in app.warning
    )


def test_v2_current_case_question_uses_custom_text(app):
    nav = next(item for item in app.radio if item.label == "Workspace")
    nav.set_value("Patch Assessment").run()

    scenario = next(
        item for item in app.selectbox
        if item.label == "Demonstration scenario"
    )
    scenario.select("High priority — patch 26").run()
    next(item for item in app.button if item.label == "Run assessment").click().run()
    expected_score = app.session_state["pcam_v2_assessment"]["assessment"][
        "calibrated_score"
    ]

    nav = next(item for item in app.radio if item.label == "Workspace")
    nav.set_value("Evidence Assistant").run()
    question = next(item for item in app.text_area if item.label == "Ask a question")
    custom_question = "What is the calibrated score for this uploaded image?"
    question.set_value(custom_question).run()
    next(item for item in app.button if item.label == "Retrieve and verify").click().run()

    answer = app.session_state["v2_evidence_result"]["result"]
    assert answer["status"] == "CURRENT_CASE_RECORD"
    claim = next(
        claim for claim in answer["released_claims"]
        if claim["field"] == "calibrated_score"
    )
    assert claim["value"] == pytest.approx(expected_score)


def test_v2_example_question_selection_updates_editable_text(app):
    nav = next(item for item in app.radio if item.label == "Workspace")
    nav.set_value("Evidence Assistant").run()

    example = next(item for item in app.selectbox if item.label == "Example question")
    selected = "What is the selected low threshold?"
    example.select(selected).run()
    question = next(item for item in app.text_area if item.label == "Ask a question")
    assert question.value == selected

    custom = "How did the quality gate behave under blur?"
    question.set_value(custom).run()
    question = next(item for item in app.text_area if item.label == "Ask a question")
    assert question.value == custom


def test_v2_unverified_custom_query_shows_retrieved_passages(
    app,
    monkeypatch,
):
    def unverified_answer(self, question, mode="internal", top_k=3):
        return {
            "status": "INSUFFICIENT_EVIDENCE",
            "answerable": False,
            "released_claims": [],
            "blocked_claims": [],
            "retrieved_sources": [],
        }

    monkeypatch.setattr(EvidenceAssistant, "answer", unverified_answer)
    next(
        item for item in app.radio
        if item.label == "Workspace"
    ).set_value("Evidence Assistant").run()
    question = next(item for item in app.text_area if item.label == "Ask a question")
    question.set_value("What was the test-set sensitivity?").run()
    next(item for item in app.button if item.label == "Retrieve and verify").click().run()

    assert any(item.value == "Could not verify an answer" for item in app.subheader)
    assert any("Related retrieved evidence" in item.value for item in app.markdown)
    assert any("PG-BASELINE" in item.label for item in app.expander)


def test_v2_api_contract_rejection_has_no_success_report(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(audit, "AUDIT_PATH", tmp_path / "events.jsonl")
    monkeypatch.setenv("PATHOGUARD_BACKEND", "api")

    class HealthResponse:
        def raise_for_status(self):
            return None

    monkeypatch.setattr(httpx, "get", lambda *args, **kwargs: HealthResponse())

    def reject_assessment(self, image):
        request = httpx.Request("POST", "http://test/assess")
        response = httpx.Response(
            422,
            json={"detail": "Expected a valid 96x96 RGB PNG or JPEG image"},
            request=request,
        )
        raise httpx.HTTPStatusError(
            "Contract rejected",
            request=request,
            response=response,
        )

    monkeypatch.setattr(PathoGuardAPIClient, "assess", reject_assessment)
    app = AppTest.from_file(
        str(ROOT / "dashboard_v2" / "app.py"),
        default_timeout=120,
    ).run()
    assert not app.exception

    next(item for item in app.radio if item.label == "Workspace").set_value(
        "Patch Assessment"
    ).run()
    next(
        item for item in app.selectbox
        if item.label == "Demonstration scenario"
    ).select("Invalid contract — 32 × 32 image").run()
    next(item for item in app.button if item.label == "Run assessment").click().run()

    assert app.session_state.get("pcam_v2_assessment") is None
    assert app.session_state["pcam_v2_input_rejection"]["reason"].startswith("Expected")
    assert any("Invalid input — inference blocked" in item.value for item in app.warning)
    assert not any(
        item.label in {"Raw model score", "Calibrated score"}
        for item in app.metric
    )
    assert not any(
        item.value in {"Verified technical assessment record", "Verified rejection record"}
        for item in app.subheader
    )


def test_v2_review_acknowledgement_updates_case_status(app):
    nav = next(item for item in app.radio if item.label == "Workspace")
    nav.set_value("Patch Assessment").run()
    next(item for item in app.button if item.label == "Run assessment").click().run()

    nav = next(item for item in app.radio if item.label == "Workspace")
    nav.set_value("Human Review").run()
    confirmation = next(item for item in app.checkbox)
    confirmation.check()
    next(
        item for item in app.button
        if item.label == "Acknowledge: Standard review"
    ).click().run()

    assert app.session_state["pcam_v2_assessment"]["review"]["status"] == "ACKNOWLEDGED"

    nav = next(item for item in app.radio if item.label == "Workspace")
    nav.set_value("Patch Assessment").run()
    review_status = next(
        item for item in app.metric
        if item.label == "Review status"
    )
    assert review_status.value == "Acknowledged"
