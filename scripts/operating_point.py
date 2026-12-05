import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "artifacts/baseline/valid_2000_predictions.npz"
OUT = ROOT / "artifacts/operating_point"

OUT.mkdir(parents=True, exist_ok=True)

data = np.load(DATA)

y = data["labels"]
p = data["probabilities"]

C_FN = 100
C_FP = 5

TARGET_SENSITIVITY = 0.95


def evaluate_threshold(t):

    pred = (p > t).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)

    precision = (
        tp / (tp + fp)
        if tp + fp else 0
    )

    f1 = (
        2 * precision * sensitivity /
        (precision + sensitivity)
        if precision + sensitivity else 0
    )

    cost = C_FN * fn + C_FP * fp

    return {
        "threshold": float(t),
        "accuracy": float((tp + tn) / len(y)),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "precision": float(precision),
        "f1": float(f1),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "flagged_fraction": float((tp + fp) / len(y)),
        "total_cost": int(cost),
        "cost_per_patch": float(cost / len(y)),
    }


thresholds = np.unique(
    np.concatenate([
        np.linspace(0, 1, 1001),
        p.astype(float),
        [0.5]
    ])
)

results = pd.DataFrame([
    evaluate_threshold(t)
    for t in thresholds
])

default = evaluate_threshold(0.5)

f1_optimal = results.loc[
    results["f1"].idxmax()
].to_dict()

cost_optimal = results.loc[
    results["total_cost"].idxmin()
].to_dict()

eligible = results[
    results["sensitivity"] >= TARGET_SENSITIVITY
]

safety_optimal = None

if not eligible.empty:
    safety_optimal = eligible.sort_values(
        ["total_cost", "specificity"],
        ascending=[True, False]
    ).iloc[0].to_dict()

policies = {
    "default_0.5": default,
    "f1_optimal": f1_optimal,
    "cost_optimal": cost_optimal,
    "safety_constrained": safety_optimal
}

report = {
    "split": "valid",
    "samples": len(y),
    "false_negative_cost": C_FN,
    "false_positive_cost": C_FP,
    "target_sensitivity": TARGET_SENSITIVITY,
    "cost_assumption": "illustrative research units",
    "policies": policies
}

with open(OUT / "operating_point.json", "w") as f:
    json.dump(report, f, indent=2)

results.to_csv(
    OUT / "threshold_sweep.csv",
    index=False
)

comparison = pd.DataFrame(policies).T

comparison.to_csv(
    OUT / "policy_comparison.csv"
)

columns = [
    "threshold",
    "accuracy",
    "sensitivity",
    "specificity",
    "f1",
    "fn",
    "fp",
    "cost_per_patch"
]

print("\nPOLICY COMPARISON\n")

print(
    comparison[columns]
    .round(4)
    .to_string()
)

savings = (
    1 - cost_optimal["total_cost"] /
    default["total_cost"]
) * 100

print(f"\nSimulated cost reduction: {savings:.2f}%")

plt.figure(figsize=(9, 5))

plt.plot(
    results["threshold"],
    results["cost_per_patch"],
    label="Cost per patch"
)

plt.axvline(
    0.5,
    linestyle="--",
    label="Default threshold"
)

plt.axvline(
    cost_optimal["threshold"],
    linestyle="--",
    label="Cost-optimal threshold"
)

plt.xlabel("Classification threshold")
plt.ylabel("Simulated cost per patch")
plt.title("PathoGuard AI - Operating Point Optimization")
plt.legend()
plt.tight_layout()

plt.savefig(
    OUT / "threshold_cost.png",
    dpi=200
)

plt.close()

plt.figure(figsize=(9, 5))

plt.plot(
    results["threshold"],
    results["sensitivity"],
    label="Sensitivity"
)

plt.plot(
    results["threshold"],
    results["specificity"],
    label="Specificity"
)

plt.axhline(
    TARGET_SENSITIVITY,
    linestyle="--",
    label="Target sensitivity"
)

plt.xlabel("Classification threshold")
plt.ylabel("Metric")
plt.title("Sensitivity-Specificity Tradeoff")
plt.legend()
plt.tight_layout()

plt.savefig(
    OUT / "sensitivity_specificity.png",
    dpi=200
)

plt.close()

print("\nOperating point experiment completed.")
