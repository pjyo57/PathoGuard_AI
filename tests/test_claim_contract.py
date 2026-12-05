import pytest

from src.rag.claim_contract import (
    normalize_field_path,
    normalize_claim
)


@pytest.mark.parametrize(
    "original,expected",
    [
        ("auroc", "auroc"),
        ("data.accuracy", "accuracy"),
        ("data.temperature", "temperature"),
        (
            "data.selected_policy.low_threshold",
            "selected_policy.low_threshold"
        ),
        (
            "data.policies.3.positive_capture",
            "policies.3.positive_capture"
        ),
        (
            "data.policies[3].missed_positive",
            "policies.3.missed_positive"
        ),
        (
            "policies[3].cost_reduction_pct",
            "policies.3.cost_reduction_pct"
        ),
        (" data.triage_flip_rate ", "triage_flip_rate")
    ]
)
def test_normalize_path(original, expected):

    assert normalize_field_path(original) == expected


@pytest.mark.parametrize(
    "field",
    [
        "",
        "data.",
        "policies[-1].accuracy",
        "policies..accuracy",
        "policies[abc].accuracy",
        "../accuracy"
    ]
)
def test_invalid_paths(field):

    with pytest.raises(ValueError):
        normalize_field_path(field)


def test_claim_value_and_source_unchanged():

    claim = {
        "source": "PG-TEST",
        "field": "data.policies[3].positive_capture",
        "value": 0.997
    }

    result = normalize_claim(claim)

    assert result["source"] == claim["source"]
    assert result["value"] == claim["value"]

    assert result["field"] == (
        "policies.3.positive_capture"
    )

    assert claim["field"] == (
        "data.policies[3].positive_capture"
    )
