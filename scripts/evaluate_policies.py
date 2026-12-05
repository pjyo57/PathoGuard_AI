import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

from sklearn.metrics import (
    confusion_matrix,
    log_loss,
    brier_score_loss,
    roc_auc_score
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/triage"

data = np.load(
    ROOT / "artifacts/baseline/test_2000_predictions.npz"
)

y = data["labels"]
p = data["probabilities"]
logits = data["logits"].astype(np.float64)

with open(
    ROOT / "artifacts/operating_point/operating_point.json"
) as f:
    operating = json.load(f)

with open(
    OUT / "triage_policy.json"
) as f:
    triage = json.load(f)

temperature = triage["temperature"]

p_cal = softmax(
    logits / temperature,
    axis=1
)[:, 1]

C_FN = triage["costs"]["false_negative"]
C_FP = triage["costs"]["false_positive"]
C_REVIEW = triage["costs"]["detailed_review"]

rows = []


def summarize(name, routine, uncertain, urgent):

    missed = int(
        ((y == 1) & routine).sum()
    )

    false_urgent = int(
        ((y == 0) & urgent).sum()
    )

    true_urgent = int(
        ((y == 1) & urgent).sum()
    )

    n_routine = int(routine.sum())
    n_uncertain = int(uncertain.sum())
    n_urgent = int(urgent.sum())

    cost = (
        C_FN * missed +
        C_FP * false_urgent +
        C_REVIEW * n_uncertain
    )

    rows.append({
        "policy": name,
        "routine": n_routine,
        "uncertain": n_uncertain,
        "high_priority": n_urgent,
        "missed_positive": missed,
        "false_high_priority": false_urgent,
        "positive_capture": (
            1 - missed / int((y == 1).sum())
        ),
        "high_priority_precision": (
            true_urgent / n_urgent
            if n_urgent else 0
        ),
        "escalated_fraction": (
            n_uncertain + n_urgent
        ) / len(y),
        "cost_per_patch": cost / len(y)
    })


for name in [
    "default_0.5",
    "f1_optimal",
    "cost_optimal"
]:

    threshold = operating["policies"][name]["threshold"]

    urgent = p > threshold
    routine = ~urgent
    uncertain = np.zeros(len(y), dtype=bool)

    summarize(name, routine, uncertain, urgent)


policy = triage["selected_policy"]

low = policy["low_threshold"]
high = policy["high_threshold"]

routine = p_cal <= low
urgent = p_cal >= high
uncertain = ~(routine | urgent)

summarize(
    "pathoguard_triage",
    routine,
    uncertain,
    urgent
)

df = pd.DataFrame(rows)

baseline_cost = df.iloc[0]["cost_per_patch"]

df["cost_reduction_pct"] = (
    1 - df["cost_per_patch"] / baseline_cost
) * 100

df.to_csv(
    OUT / "test_policy_comparison.csv",
    index=False
)


def ece(y, p, bins=15):

    edges = np.linspace(0, 1, bins + 1)
    result = 0.0

    for i in range(bins):

        mask = (
            (p >= edges[i]) &
            (p < edges[i + 1])
        )

        if i == bins - 1:
            mask |= p == 1

        if mask.any():
            result += mask.mean() * abs(
                y[mask].mean() - p[mask].mean()
            )

    return float(result)


def calibration_metrics(prob):

    return {
        "nll": float(log_loss(y, prob)),
        "brier": float(brier_score_loss(y, prob)),
        "ece": ece(y, prob),
        "auroc": float(roc_auc_score(y, prob))
    }


report = {
    "split": "test",
    "samples": len(y),
    "temperature": temperature,
    "calibration_before": calibration_metrics(p),
    "calibration_after": calibration_metrics(p_cal),
    "policies": df.to_dict(orient="records")
}

with open(OUT / "test_evaluation.json", "w") as f:
    json.dump(report, f, indent=2)

np.savez_compressed(
    OUT / "test_triage_predictions.npz",
    indices=data["indices"],
    labels=y,
    original_probabilities=p,
    calibrated_probabilities=p_cal,
    routine=routine,
    uncertain=uncertain,
    high_priority=urgent
)

print("\nINDEPENDENT TEST POLICY COMPARISON\n")
print(df.round(4).to_string(index=False))

print("\nTEST CALIBRATION\n")
print(json.dumps({
    "before": report["calibration_before"],
    "after": report["calibration_after"]
}, indent=2))

print("\nIndependent policy evaluation completed.")
