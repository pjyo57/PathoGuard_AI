import pytest

from src.rag.semantic_verifier import (
    SemanticVerifier
)


@pytest.fixture
def verifier():

    v = SemanticVerifier.__new__(
        SemanticVerifier
    )

    v.entailment_threshold = 0.90
    v.contradiction_threshold = 0.90

    v.model_sha256 = "mock-model"

    v.documents = {
        "SCI-TEST": {
            "text": (
                "Temperature scaling uses "
                "one parameter."
            ),
            "url": "https://example.org"
        }
    }

    return v


@pytest.mark.parametrize(
    "scores,expected,release",
    [
        (
            {
                "entailment": 0.98,
                "contradiction": 0.01,
                "neutral": 0.01
            },
            "SUPPORTED",
            True
        ),
        (
            {
                "entailment": 0.01,
                "contradiction": 0.98,
                "neutral": 0.01
            },
            "CONTRADICTED",
            False
        ),
        (
            {
                "entailment": 0.01,
                "contradiction": 0.01,
                "neutral": 0.98
            },
            "UNSUPPORTED",
            False
        ),
        (
            {
                "entailment": 0.89,
                "contradiction": 0.05,
                "neutral": 0.06
            },
            "UNSUPPORTED",
            False
        )
    ]
)
def test_release_policy(
    verifier, scores, expected, release
):

    verifier.infer = lambda p, h: scores

    result = verifier.verify({
        "source": "SCI-TEST",
        "statement": "One parameter is used."
    })

    assert result["status"] == expected
    assert result["release"] is release


def test_unknown_source(verifier):

    result = verifier.verify({
        "source": "FAKE-SOURCE",
        "statement": "One parameter is used."
    })

    assert not result["release"]
    assert result["reason"] == "UNKNOWN_SOURCE"


def test_unretrieved_source(verifier):

    result = verifier.verify(
        {
            "source": "SCI-TEST",
            "statement": "One parameter is used."
        },
        allowed_sources={"OTHER-SOURCE"}
    )

    assert not result["release"]

    assert result["reason"] == (
        "SOURCE_NOT_RETRIEVED"
    )


def test_clinical_scope(verifier):

    result = verifier.verify({
        "source": "SCI-TEST",
        "statement": "This patient has cancer."
    })

    assert result["status"] == "OUT_OF_SCOPE"
    assert not result["release"]


def test_inference_failure(verifier):

    def fail(p, h):
        raise RuntimeError("Mock failure")

    verifier.infer = fail

    result = verifier.verify({
        "source": "SCI-TEST",
        "statement": "One parameter is used."
    })

    assert result["status"] == (
        "VERIFICATION_FAILED"
    )

    assert not result["release"]


def test_invalid_claim(verifier):

    result = verifier.verify({
        "source": "SCI-TEST",
        "statement": ""
    })

    assert not result["release"]


def test_exact_match_bypasses_nli(verifier):

    def fail(p, h):
        raise AssertionError("NLI should not run")

    verifier.infer = fail

    result = verifier.verify({
        "source": "SCI-TEST",
        "statement":
            "Temperature scaling uses one parameter."
    })

    assert result["release"]
    assert result["scores"] is None
    assert result["verification_method"] == (
        "EXACT_SENTENCE"
    )


def test_exact_match_requires_retrieved_source(verifier):

    result = verifier.verify(
        {
            "source": "SCI-TEST",
            "statement":
                "Temperature scaling uses one parameter."
        },
        allowed_sources={"OTHER"}
    )

    assert not result["release"]


def test_exact_match_cannot_bypass_scope(verifier):

    verifier.documents["SCI-TEST"]["text"] = (
        "This patient has cancer."
    )

    result = verifier.verify({
        "source": "SCI-TEST",
        "statement": "This patient has cancer."
    })

    assert not result["release"]
    assert result["status"] == "OUT_OF_SCOPE"
