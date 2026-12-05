import json
from uuid import UUID

from src.audit import log_event, read_events


def test_missing_audit_file(tmp_path):
    assert read_events(tmp_path / "missing.jsonl") == []


def test_assessment_round_trip(tmp_path):
    path = tmp_path / "audit" / "events.jsonl"
    data = {"case_id": "demo-1", "decision": {"status": "PROVISIONAL"}}

    event = log_event("assessment", data, path)

    assert read_events(path) == [event]
    assert event["event_type"] == "assessment"
    assert event["data"] == data
    assert event["timestamp"].endswith("+00:00")


def test_events_append_with_unique_ids(tmp_path):
    path = tmp_path / "events.jsonl"
    assessment = log_event("assessment", {"case_id": "demo-1"}, path)
    review = log_event(
        "human_review",
        {"assessment_event_id": assessment["event_id"]},
        path,
    )

    assert read_events(path) == [assessment, review]
    assert [json.loads(line) for line in path.read_text().splitlines()] == [
        assessment,
        review,
    ]
    assert len({UUID(event["event_id"]) for event in (assessment, review)}) == 2
