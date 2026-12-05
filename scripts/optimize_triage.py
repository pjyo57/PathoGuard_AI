import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/triage"
OUT.mkdir(parents=True, exist_ok=True)

data = np.load(
    ROOT / "artifacts/calibration/policy_predictions.npz"
)

y = data["labels"]
p = data["probabilities"]

with open(
    ROOT / "artifacts/calibration/calibration.json"
) as f:
    calibration = json.load(f)

C_FN = 100
C_FP = 5
C_REVIEW = 2

MIN_CAPTURE = 0.95
MIN_HIGH_PRECISION = 0.90

N = len(y)
N_POS = int((y == 1).sum())


def evaluate(low, high):

    routine = p <= low
    urgent = p >= high
    uncertain = ~(routine | urgent)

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
    n_urgent = int(urgent.sum())
    n_uncertain = int(uncertain.sum())

    capture = 1 - missed / N_POS

    urgent_precision = (
        true_urgent / n_urgent
        if n_urgent else 0.0
    )

    cost = (
        C_FN * missed +
        C_FP * false_urgent +
        C_REVIEW * n_uncertain
    )

    return {
        "low_threshold": float(low),
        "high_threshold": float(high),
        "routine": n_routine,
        "uncertain": n_uncertain,
        "high_priority": n_urgent,
        "missed_positive": missed,
        "false_high_priority": false_urgent,
        "true_high_priority": true_urgent,
        "positive_capture_rate": capture,
        "high_priority_precision": urgent_precision,
        "abstention_rate": n_uncertain / N,
        "escalated_fraction": (
            n_uncertain + n_urgent
        ) / N,
        "total_cost": cost,
        "cost_per_patch": cost / N
    }


results = []

for low in np.linspace(0, 0.5, 101):

    for high in np.linspace(0.5, 1, 101):

        if low >= high:
            continue

        results.append(evaluate(low, high))


df = pd.DataFrame(results)

df.to_csv(
    OUT / "triage_sweep.csv",
    index=False
)

eligible = df[
    (df["positive_capture_rate"] >= MIN_CAPTURE) &
    (df["high_priority_precision"] >= MIN_HIGH_PRECISION) &
    (df["high_priority"] > 0)
]

if eligible.empty:
    raise RuntimeError(
        "No policy satisfies the constraints."
    )

best = eligible.sort_values(
    [
        "total_cost",
        "missed_positive",
        "abstention_rate"
    ]
).iloc[0].to_dict()

report = {
    "policy_version": "pathoguard-triage-v1",
    "selection_split": "validation_policy_subset",
    "samples": N,
    "temperature": calibration["temperature"],
    "costs": {
        "false_negative": C_FN,
        "false_positive": C_FP,
        "detailed_review": C_REVIEW
    },
    "constraints": {
        "minimum_positive_capture": MIN_CAPTURE,
        "minimum_high_priority_precision":
            MIN_HIGH_PRECISION
    },
    "selected_policy": best,
    "human_review_required": True,
    "clinical_validation": False
}

with open(OUT / "triage_policy.json", "w") as f:
    json.dump(report, f, indent=2)

print(json.dumps(report, indent=2))
print("\nTriage policy optimization completed.")
