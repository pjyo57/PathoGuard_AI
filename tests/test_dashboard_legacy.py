import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

from src import audit


ROOT = Path(__file__).resolve().parents[1]


def test_dashboard_synthetic_workflow(tmp_path, monkeypatch):
    path = tmp_path / "events.jsonl"
    monkeypatch.setattr(audit, "AUDIT_PATH", path)
    app = AppTest.from_file(str(ROOT / "dashboard" / "legacy_app.py"), default_timeout=30)
    app.run()
    assert not app.exception

    metrics = json.loads((ROOT / "reports" / "retrieval_metrics.json").read_text())
    assert app.dataframe[0].value.loc["bm25", "mrr_at_3"] == metrics["bm25"]["mrr_at_3"]
    assert app.dataframe[1].value.loc["bm25", "MRR@3"] < 1.0
    assert "Mandatory human review" in app.get("graphviz_chart")[0].proto.spec

    scenarios = [
        ("Uncertain prediction", "REVIEW_REQUIRED", "LOW_CONFIDENCE"),
        ("Ambiguous prediction", "REVIEW_REQUIRED", "AMBIGUOUS_PREDICTION"),
        ("Poor image quality", "REVIEW_REQUIRED", "IMAGE_QUALITY_FAILED_OR_UNVERIFIED"),
        ("Insufficient NC evidence", "PROVISIONAL", "CONFIGURED_CHECKS_PASSED"),
        ("NC with benign literature", "PROVISIONAL", "CONFIGURED_CHECKS_PASSED"),
        ("Confident G4 prediction", "PROVISIONAL", "CONFIGURED_CHECKS_PASSED"),
    ]
    for scenario, status, reason in scenarios:
        app.selectbox(key="demo_scenario").set_value(scenario)
        app.button(key="run_assessment").click().run()
        assert not app.exception
        report = app.session_state["assessment"]["report"]
        assert report["decision"]["status"] == status
        assert reason in report["decision"]["reasons"]
        assert app.get("download_button")[0].proto.url
        if scenario == "Poor image quality":
            assert report["decision"]["confidence"] == 0.90
        if scenario == "Insufficient NC evidence":
            assert report["evidence_status"] == "INSUFFICIENT"
            assert any("Relevant evidence is unavailable" in box.value for box in app.warning)

        if scenario == "NC with benign literature":
            assert report["evidence_status"] == "AVAILABLE"

    assessment = app.session_state["assessment"]
    original_decision = assessment["report"]["decision"].copy()
    assert assessment["report"]["evidence"][0]["id"] == "E002"
    assert len(audit.read_events()) == len(scenarios)

    next(button for button in app.button if button.label == "Record review").click().run()
    assert any("Confirmation is required" in box.value for box in app.error)
    assert len(audit.read_events()) == len(scenarios)

    app.radio[0].set_value("Request further review")
    app.checkbox[0].check()
    next(button for button in app.button if button.label == "Record review").click().run()
    assert not app.exception
    assert app.session_state["assessment"]["report"]["decision"] == original_decision
    events = audit.read_events()
    assert len(events) == len(scenarios) + 1
    assert events[-1]["event_type"] == "human_review"
    assert events[-1]["data"]["assessment_event_id"] == events[-2]["event_id"]
    assert events[-1]["data"]["action"] == "Request further review"
    assert any("Simulated review action recorded" in box.value for box in app.success)
    assert not any(box.value == "Human review pending" for box in app.info)
    assert app.get("download_button")[0].proto.url

    restarted = AppTest.from_file(str(ROOT / "dashboard" / "legacy_app.py"), default_timeout=30).run()
    assert not restarted.exception
    assert any(metric.label == "Recorded events" and metric.value == str(len(events))
               for metric in restarted.metric)
