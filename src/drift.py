import numpy as np
from scipy.stats import ks_2samp

from src.quality import quality_metrics


VERSION = "pcam-drift-v1"

FEATURES = (
    "sharpness",
    "contrast",
    "brightness",
    "tissue_fraction",
    "red_mean",
    "green_mean",
    "blue_mean",
)

MIN_BATCH_SIZE = 100


def extract_features(image):
    metrics = quality_metrics(image)

    means = image.mean(axis=(0, 1))

    metrics.update({
        "red_mean": float(means[0]),
        "green_mean": float(means[1]),
        "blue_mean": float(means[2]),
    })

    return metrics


def feature_matrix(images):
    rows = [
        extract_features(image)
        for image in images
    ]

    return {
        feature: np.asarray(
            [row[feature] for row in rows],
            dtype=np.float64
        )
        for feature in FEATURES
    }


def validate_values(values):
    values = np.asarray(
        values, dtype=np.float64
    )

    if values.ndim != 1:
        raise ValueError("Expected 1D feature values")

    if len(values) < MIN_BATCH_SIZE:
        raise ValueError("Insufficient batch size")

    if not np.isfinite(values).all():
        raise ValueError("Non-finite feature values")

    return values


def fit_reference(features):
    profile = {
        "version": VERSION,
        "clinical_validation": False,
        "features": {},
    }

    for name in FEATURES:
        values = validate_values(features[name])

        cuts = np.unique(
            np.quantile(
                values,
                np.arange(0.1, 1.0, 0.1)
            )
        )

        edges = np.r_[-np.inf, cuts, np.inf]

        counts = np.histogram(
            values, bins=edges
        )[0]

        profile["features"][name] = {
            "values": values.tolist(),
            "cuts": cuts.tolist(),
            "counts": counts.tolist(),
            "mean": float(values.mean()),
            "std": float(values.std()),
        }

    return profile


def population_stability_index(
    reference_counts,
    current_counts
):
    p = np.asarray(
        reference_counts, dtype=float
    ) + 0.5

    q = np.asarray(
        current_counts, dtype=float
    ) + 0.5

    p /= p.sum()
    q /= q.sum()

    return float(
        np.sum((q - p) * np.log(q / p))
    )


def detect_drift(profile, features):
    results = {}

    for name in FEATURES:
        ref = profile["features"][name]

        reference = validate_values(
            ref["values"]
        )

        current = validate_values(
            features[name]
        )

        edges = np.r_[
            -np.inf,
            ref["cuts"],
            np.inf
        ]

        counts = np.histogram(
            current, bins=edges
        )[0]

        psi = population_stability_index(
            ref["counts"], counts
        )

        ks = ks_2samp(
            reference,
            current,
            alternative="two-sided",
            method="auto"
        )

        adjusted_p = min(
            1.0,
            float(ks.pvalue) * len(FEATURES)
        )

        if psi >= 0.25 and adjusted_p < 0.05:
            status = "DRIFT"

        elif psi >= 0.10 or adjusted_p < 0.05:
            status = "WARNING"

        else:
            status = "STABLE"

        results[name] = {
            "psi": psi,
            "ks_statistic": float(ks.statistic),
            "p_value": float(ks.pvalue),
            "adjusted_p_value": adjusted_p,
            "reference_mean": ref["mean"],
            "current_mean": float(current.mean()),
            "status": status,
        }

    statuses = [
        item["status"]
        for item in results.values()
    ]

    if "DRIFT" in statuses:
        overall = "DRIFT"
    elif "WARNING" in statuses:
        overall = "WARNING"
    else:
        overall = "STABLE"

    return {
        "version": VERSION,
        "status": overall,
        "reference_samples": len(
            profile["features"]["brightness"]["values"]
        ),
        "current_samples": len(features["brightness"]),
        "drifted_features": [
            name for name, item in results.items()
            if item["status"] == "DRIFT"
        ],
        "warning_features": [
            name for name, item in results.items()
            if item["status"] == "WARNING"
        ],
        "features": results,
        "clinical_validation": False,
        "automatic_policy_change": False,
    }
