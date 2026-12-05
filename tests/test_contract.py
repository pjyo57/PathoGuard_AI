import numpy as np
import pytest
import torch

from src.preprocessing import (
    preprocess,
    validate_tensor
)

from src.triage import TriageEngine


def test_valid_image():

    image = np.zeros(
        (96, 96, 3),
        dtype=np.uint8
    )

    x = preprocess(image)

    assert x.shape == (1, 3, 224, 224)
    assert x.dtype == torch.float32
    assert validate_tensor(x)


def test_invalid_channels():

    with pytest.raises(ValueError):
        preprocess(
            np.zeros(
                (96, 96, 4),
                dtype=np.uint8
            )
        )


def test_invalid_dtype():

    with pytest.raises(ValueError):
        preprocess(
            np.zeros(
                (96, 96, 3),
                dtype=np.float32
            )
        )


def test_invalid_dimensions():

    with pytest.raises(ValueError):
        preprocess(
            np.zeros(
                (128, 128, 3),
                dtype=np.uint8
            )
        )


def test_normalization_skew():

    x = torch.full(
        (1, 3, 224, 224),
        -2.0
    )

    with pytest.raises(ValueError):
        validate_tensor(x)


def test_nan_tensor():

    x = torch.full(
        (1, 3, 224, 224),
        float("nan")
    )

    with pytest.raises(ValueError):
        validate_tensor(x)


def test_triage_boundaries():

    engine = TriageEngine()

    assert engine.route(0.0) == "ROUTINE_REVIEW"

    assert engine.route(engine.low) == "ROUTINE_REVIEW"

    assert engine.route(0.3) == "UNCERTAIN_REVIEW"

    assert engine.route(engine.high) == "HIGH_PRIORITY"

    assert engine.route(1.0) == "HIGH_PRIORITY"


@pytest.mark.parametrize(
    "score",
    [-0.1, 1.1, float("nan"), float("inf")]
)
def test_invalid_score(score):

    with pytest.raises(ValueError):
        TriageEngine().route(score)
