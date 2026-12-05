import numpy as np
import pytest

from src.drift import (
    FEATURES,
    extract_features,
    fit_reference,
    detect_drift,
    population_stability_index,
)


def make_features(seed=42, shift=0):
    rng = np.random.default_rng(seed)

    return {
        name: rng.normal(
            100 + shift,
            10,
            size=1000
        )
        for name in FEATURES
    }


def test_identical_distribution():
    features = make_features()

    profile = fit_reference(features)

    result = detect_drift(
        profile, features
    )

    assert result["status"] == "STABLE"
    assert not result["drifted_features"]


def test_large_distribution_shift():
    profile = fit_reference(
        make_features()
    )

    result = detect_drift(
        profile,
        make_features(seed=43, shift=50)
    )

    assert result["status"] == "DRIFT"
    assert len(result["drifted_features"]) == 7


def test_single_feature_shift():
    features = make_features()

    profile = fit_reference(features)

    current = {
        name: values.copy()
        for name, values in features.items()
    }

    current["brightness"] += 50

    result = detect_drift(profile, current)

    assert result["status"] == "DRIFT"

    assert result["drifted_features"] == [
        "brightness"
    ]


def test_small_batch_rejected():
    features = make_features()

    profile = fit_reference(features)

    current = {
        name: values[:10]
        for name, values in features.items()
    }

    with pytest.raises(ValueError):
        detect_drift(profile, current)


def test_nonfinite_values_rejected():
    features = make_features()

    features["brightness"][0] = np.nan

    with pytest.raises(ValueError):
        fit_reference(features)


def test_psi_identical_counts():
    assert population_stability_index(
        [10, 20, 30],
        [10, 20, 30]
    ) == pytest.approx(0)


def test_psi_zero_bins():
    value = population_stability_index(
        [100, 0],
        [0, 100]
    )

    assert np.isfinite(value)
    assert value > 0


def test_feature_extraction():
    image = np.full(
        (96, 96, 3),
        128,
        dtype=np.uint8
    )

    features = extract_features(image)

    assert set(features) == set(FEATURES)

    assert features["brightness"] == 128
    assert features["red_mean"] == 128
    assert features["green_mean"] == 128
    assert features["blue_mean"] == 128
    assert features["sharpness"] == 0


def test_no_automatic_policy_change():
    features = make_features()

    result = detect_drift(
        fit_reference(features),
        features
    )

    assert result["automatic_policy_change"] is False
    assert result["clinical_validation"] is False
