import pytest

from src.rag.exact_evidence import (
    exact_sentence_match
)


@pytest.mark.parametrize(
    "premise,claim,expected",
    [
        (
            "Temperature scaling uses one parameter.",
            "Temperature scaling uses one parameter.",
            True
        ),
        (
            "Calibration is useful. Models can be overconfident.",
            "Models can be overconfident.",
            True
        ),
        (
            "Temperature scaling uses one parameter.",
            "Temperature scaling uses ten parameters.",
            False
        ),
        (
            "Temperature scaling does not improve survival.",
            "Temperature scaling improves survival.",
            False
        ),
        (
            "There is no evidence that the model is safe.",
            "the model is safe.",
            False
        ),
        (
            "The model achieved 90% accuracy.",
            "The model achieved 99% accuracy.",
            False
        ),
        (
            "The model uses   one parameter.",
            "The model uses one parameter.",
            True
        ),
        (
            "Some evidence exists.",
            "",
            False
        )
    ]
)
def test_exact_matching(
    premise, claim, expected
):

    assert exact_sentence_match(
        premise, claim
    ) is expected
