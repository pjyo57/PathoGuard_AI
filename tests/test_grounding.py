import pytest

from src.grounding import ClaimVerifier


@pytest.fixture
def verifier():
    return ClaimVerifier()


@pytest.mark.parametrize(
    "source,field,value,expected",
    [
        ("PG-BASELINE", "auroc", 0.959755,
         "SUPPORTED"),

        ("PG-BASELINE", "accuracy", 0.997,
         "CONTRADICTED"),

        ("PG-TEST", "policies.3.positive_capture",
         0.997, "SUPPORTED"),

        ("PG-TEST", "policies.3.missed_positive",
         3, "SUPPORTED"),

        ("PG-TEST", "policies.3.cost_reduction_pct",
         88.64930640058408, "SUPPORTED"),

        ("PG-SCOPE", "clinical_approval",
         True, "CONTRADICTED"),

        ("PG-SCOPE", "human_review_required",
         False, "CONTRADICTED"),

        ("FAKE-SOURCE", "accuracy",
         0.99, "UNSUPPORTED"),

        ("CASE", "cancer_stage",
         "Stage II", "OUT_OF_SCOPE")
    ]
)
def test_claims(
    verifier, source, field, value, expected
):
    result = verifier.verify({
        "source": source,
        "field": field,
        "value": value
    })

    assert result["status"] == expected

    assert result["release"] == (
        expected == "SUPPORTED"
    )


def test_missing_case_score(verifier):
    result = verifier.verify(
        {
            "source": "CASE",
            "field": "calibrated_score",
            "value": 0.95
        },
        {"calibrated_score": None}
    )

    assert result["status"] == "UNSUPPORTED"
    assert not result["release"]
