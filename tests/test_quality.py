import numpy as np
import pytest

from src.quality import QualityGate, quality_metrics


@pytest.mark.parametrize("value", [0, 255])
def test_blank_image(value):
    image = np.full(
        (96, 96, 3),
        value,
        dtype=np.uint8
    )

    result = QualityGate().assess(image)

    assert not result["passed"]
    assert result["reasons"]


def test_invalid_shape():
    with pytest.raises(ValueError):
        quality_metrics(
            np.zeros((96, 96), dtype=np.uint8)
        )


def test_invalid_dtype():
    with pytest.raises(ValueError):
        quality_metrics(
            np.zeros((96, 96, 3), dtype=np.float32)
        )


def test_metrics_finite():
    rng = np.random.default_rng(42)

    image = rng.integers(
        0, 256,
        size=(96, 96, 3),
        dtype=np.uint8
    )

    metrics = quality_metrics(image)

    assert all(
        np.isfinite(v)
        for v in metrics.values()
    )
