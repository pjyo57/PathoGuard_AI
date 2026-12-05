import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from scipy.optimize import minimize_scalar
from scipy.special import softmax

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    log_loss,
    brier_score_loss,
    roc_auc_score
)
from sklearn.calibration import calibration_curve


ROOT = Path(__file__).resolve().parents[1]

OUT = ROOT / "artifacts/calibration"
OUT.mkdir(parents=True, exist_ok=True)

data = np.load(
    ROOT / "artifacts/baseline/valid_2000_predictions.npz"
)

logits = data["logits"].astype(np.float64)
y = data["labels"]
indices = data["indices"]

fit_idx, policy_idx = train_test_split(
    np.arange(len(y)),
    test_size=0.5,
    random_state=42,
    stratify=y
)


def probabilities(z, temperature=1.0):
    return softmax(
        z / temperature,
        axis=1
    )[:, 1]


def ece(y, p, bins=15):

    edges = np.linspace(0, 1, bins + 1)
    result = 0.0

    for i in range(bins):

        mask = (
            (p >= edges[i]) &
            (p < edges[i + 1])
        )

        if i == bins - 1:
            mask |= (p == 1)

        if mask.any():

            result += (
                mask.mean() *
                abs(y[mask].mean() - p[mask].mean())
            )

    return float(result)


def objective(log_temperature):

    temperature = np.exp(log_temperature)

    p = probabilities(
        logits[fit_idx],
        temperature
    )

    return log_loss(y[fit_idx], p)


result = minimize_scalar(
    objective,
    bounds=(-3, 3),
    method="bounded"
)

assert result.success

temperature = float(np.exp(result.x))

y_policy = y[policy_idx]

p_before = probabilities(logits[policy_idx])

p_after = probabilities(
    logits[policy_idx],
    temperature
)


def metrics(y, p):

    return {
        "nll": float(log_loss(y, p)),
        "brier_score": float(
            brier_score_loss(y, p)
        ),
        "ece": ece(y, p),
        "auroc": float(roc_auc_score(y, p))
    }


report = {
    "method": "temperature_scaling",
    "temperature": temperature,
    "fit_samples": len(fit_idx),
    "policy_samples": len(policy_idx),
    "seed": 42,
    "before": metrics(y_policy, p_before),
    "after": metrics(y_policy, p_after)
}

with open(OUT / "calibration.json", "w") as f:
    json.dump(report, f, indent=2)

np.savez_compressed(
    OUT / "policy_predictions.npz",
    labels=y_policy,
    indices=indices[policy_idx],
    logits=logits[policy_idx],
    probabilities=p_after,
    original_probabilities=p_before
)

np.savez_compressed(
    OUT / "calibration_split.npz",
    fit_indices=indices[fit_idx],
    policy_indices=indices[policy_idx]
)

plt.figure(figsize=(7, 6))

plt.plot(
    [0, 1], [0, 1],
    "--",
    label="Perfect calibration"
)

for p, label in [
    (p_before, "Original"),
    (p_after, "Temperature scaled")
]:

    fraction_positive, mean_predicted = (
        calibration_curve(
            y_policy,
            p,
            n_bins=10,
            strategy="uniform"
        )
    )

    plt.plot(
        mean_predicted,
        fraction_positive,
        marker="o",
        label=label
    )

plt.xlabel("Mean predicted positive probability")
plt.ylabel("Observed positive fraction")
plt.title("PathoGuard AI - Reliability Diagram")
plt.legend()
plt.tight_layout()

plt.savefig(
    OUT / "reliability_diagram.png",
    dpi=200
)

plt.close()

print(json.dumps(report, indent=2))
print("\nCalibration experiment completed.")
