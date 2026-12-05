from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import src.audit as audit


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def app(tmp_path, monkeypatch):

    monkeypatch.setattr(
        audit,
        "AUDIT_PATH",
        tmp_path / "events.jsonl"
    )

    app = AppTest.from_file(
        str(ROOT / "dashboard" / "app.py"),
        default_timeout=120
    )

    app.run()

    assert not app.exception

    return app


def test_dashboard_loads(app):

    assert not app.exception

    assert any(
        "PathoGuard AI" in title.value
        for title in app.title
    )

    assert len(app.tabs) == 6


@pytest.mark.parametrize(
    "scenario,expected,expected_inference,score",
    [
        (
            "Routine review — patch 350",
            "ROUTINE_REVIEW",
            True,
            0.01396747
        ),
        (
            "Uncertain review — patch 9",
            "UNCERTAIN_REVIEW",
            True,
            0.03934652
        ),
        (
            "High priority — patch 26",
            "HIGH_PRIORITY",
            True,
            0.90386599
        ),
        (
            "Quality failure — blank image",
            "QUALITY_REVIEW",
            False,
            None
        ),
        (
            "Invalid contract — 32 × 32 image",
            "INVALID_INPUT",
            False,
            None
        )
    ]
)
def test_real_assessment(
    app,
    scenario,
    expected,
    expected_inference,
    score
):

    selector = next(
        item for item in app.selectbox
        if item.label == "Demonstration scenario"
    )

    selector.select(scenario).run()

    button = next(
        item for item in app.button
        if item.label == "Run real assessment"
    )

    button.click().run()

    assert not app.exception

    record = app.session_state["pcam_assessment"]

    assessment = record["assessment"]
    report = record["report"]

    assert assessment["decision"] == expected

    assert (
        assessment["inference_performed"]
        is expected_inference
    )

    assert assessment["human_review_required"] is True
    assert assessment["clinical_validation"] is False

    if score is None:

        assert assessment["calibrated_score"] is None

    else:

        assert assessment["calibrated_score"] == (
            pytest.approx(score, abs=1e-4)
        )

    assert report["grounding_summary"]["blocked"] == 0

    assert report["human_review_required"] is True

    events = audit.read_events()

    assert any(
        event["event_type"] == "PCAM_ASSESSMENT"
        and event["data"]["case_id"] == assessment["case_id"]
        for event in events
    )

    assert any(
        event["event_type"] == "PCAM_REPORT"
        and event["data"]["case_id"] == assessment["case_id"]
        for event in events
    )
