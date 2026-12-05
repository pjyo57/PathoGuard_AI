from unittest.mock import Mock

import pytest

from src.rag.evidence_assistant import (
    EvidenceAssistant
)


@pytest.fixture
def assistant(monkeypatch):

    monkeypatch.setattr(
        "src.rag.evidence_assistant.log_event",
        lambda *args, **kwargs: None
    )

    internal = Mock()
    scientific = Mock()

    internal.answer.return_value = {
        "status": "VERIFIED",
        "answerable": True,
        "released_claims": [
            {
                "source": "PG-BASELINE",
                "field": "auroc",
                "value": 0.959755
            }
        ]
    }

    scientific.answer.return_value = {
        "status": "VERIFIED",
        "answerable": True,
        "released_claims": [
            {
                "source": "SCI-CAL-02",
                "statement":
                    "Temperature scaling uses one parameter."
            }
        ]
    }

    return EvidenceAssistant(
        internal=internal,
        scientific=scientific
    )


def test_internal_routing(assistant):

    result = assistant.answer(
        "What is the test AUROC?",
        mode="internal"
    )

    assert result["status"] == "VERIFIED"
    assert result["mode"] == "internal"

    assistant._internal.answer.assert_called_once()

    assistant._scientific.answer.assert_not_called()


def test_scientific_routing(assistant):

    result = assistant.answer(
        "What is temperature scaling?",
        mode="scientific"
    )

    assert result["status"] == "VERIFIED"
    assert result["mode"] == "scientific"

    assistant._scientific.answer.assert_called_once()

    assistant._internal.answer.assert_not_called()


def test_invalid_mode(assistant):

    result = assistant.answer(
        "Test",
        mode="unknown"
    )

    assert result["status"] == "INVALID_MODE"


@pytest.mark.parametrize(
    "question",
    ["", "   ", None, "a" * 2001]
)
def test_invalid_question(assistant, question):

    result = assistant.answer(question)

    assert result["status"] == "INVALID_QUESTION"


@pytest.mark.parametrize(
    "top_k",
    [0, -1, 9, True, "3"]
)
def test_invalid_top_k(assistant, top_k):

    result = assistant.answer(
        "Test",
        top_k=top_k
    )

    assert result["status"] == "INVALID_TOP_K"


def test_engine_failure(assistant):

    assistant._internal.answer.side_effect = (
        RuntimeError("Simulated API failure")
    )

    result = assistant.answer("Test")

    assert result["status"] == (
        "EVIDENCE_UNAVAILABLE"
    )

    assert not result["answerable"]
    assert result["released_claims"] == []


def test_safety_flags(assistant):

    assistant._internal.answer.return_value.update({
        "clinical_validation": True,
        "human_review_required": False
    })

    result = assistant.answer("Test")

    assert result["clinical_validation"] is False
    assert result["human_review_required"] is True


def test_refusal_preserved(assistant):

    assistant._internal.answer.return_value = {
        "status": "INSUFFICIENT_EVIDENCE",
        "answerable": False,
        "released_claims": []
    }

    result = assistant.answer("Test")

    assert not result["answerable"]

    assert result["status"] == (
        "INSUFFICIENT_EVIDENCE"
    )
