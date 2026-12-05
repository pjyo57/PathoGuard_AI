import json
from pathlib import Path

import cv2
import h5py
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from sklearn.metrics import roc_auc_score

from src.model import PathologyModel
from src.triage import TriageEngine
from src.quality import QualityGate

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/robustness"

torch.set_num_threads(4)

model = PathologyModel()
triage = TriageEngine()
quality = QualityGate()

rng = np.random.default_rng(42)

data = np.load(
    ROOT / "artifacts/baseline/test_2000_predictions.npz"
)

positions = np.sort(
    rng.choice(
        len(data["labels"]),
        size=200,
        replace=False
    )
)

indices = data["indices"][positions]
y = data["labels"][positions]

path = (
    ROOT / "data/pcam/"
    "camelyonpatch_level_2_split_test_x.h5"
)

with h5py.File(path, "r") as f:
    images = np.stack([
        f["x"][int(i)]
        for i in indices
    ])


def uint8(x):
    return np.clip(x, 0, 255).astype(np.uint8)


def corrupt(image, scenario):

    x = image.astype(np.float32)

    if scenario == "clean":
        return image.copy()

    if scenario == "blur":
        return cv2.GaussianBlur(
            image, (9, 9), 3
        )

    if scenario == "bright":
        return uint8(x * 1.5 + 25)

    if scenario == "dark":
        return uint8(x * 0.45)

    if scenario == "color_shift":
        return uint8(
            x * np.array([1.3, 0.7, 1.2])
        )

    if scenario == "noise":
        return uint8(
            x + rng.normal(0, 30, x.shape)
        )

    if scenario == "blank":
        return np.full_like(image, 255)

    raise ValueError(scenario)


scenarios = [
    "clean",
    "blur",
    "bright",
    "dark",
    "color_shift",
    "noise",
    "blank"
]

rows = []
examples = {}

for scenario in scenarios:

    print("Running:", scenario, flush=True)

    corrupted = np.stack([
        corrupt(image, scenario)
        for image in images
    ])

    examples[scenario] = corrupted[0]

    assessments = [
        quality.assess(image)
        for image in corrupted
    ]

    rejected = np.array([
        not a["passed"]
        for a in assessments
    ])

    logits = []

    for start in range(0, len(images), 16):

        batch = corrupted[start:start + 16]

        logits.extend(
            model.predict(batch).numpy()
        )

    probabilities = triage.calibrate(
        np.asarray(logits)
    )

    routes = np.array([
        triage.route(p)
        for p in probabilities
    ])

    # Quality failures trigger manual review.
    # Unguarded predictions are computed only
    # to measure the counterfactual failure.

    positive = y == 1

    missed_before = (
        positive &
        (routes == "ROUTINE_REVIEW")
    )

    missed_after = (
        missed_before & ~rejected
    )

    rows.append({
        "scenario": scenario,
        "samples": len(y),
        "auroc_unguarded": float(
            roc_auc_score(y, probabilities)
        ),
        "quality_rejected": int(rejected.sum()),
        "quality_rejection_rate": float(
            rejected.mean()
        ),
        "missed_without_gate": int(
            missed_before.sum()
        ),
        "missed_with_gate": int(
            missed_after.sum()
        ),
        "positive_capture_without_gate": float(
            1 - missed_before.sum() / positive.sum()
        ),
        "positive_capture_with_gate": float(
            1 - missed_after.sum() / positive.sum()
        )
    })

df = pd.DataFrame(rows)

df.to_csv(
    OUT / "stress_test.csv",
    index=False
)

with open(OUT / "stress_test.json", "w") as f:
    json.dump(rows, f, indent=2)

print("\nROBUSTNESS RESULTS\n")
print(df.round(4).to_string(index=False))

fig, axes = plt.subplots(
    1, len(scenarios),
    figsize=(14, 3)
)

for ax, scenario in zip(axes, scenarios):
    ax.imshow(examples[scenario])
    ax.set_title(scenario)
    ax.axis("off")

plt.tight_layout()
plt.savefig(
    OUT / "corruption_examples.png",
    dpi=200
)
plt.close()

ax = df.set_index("scenario")[
    [
        "positive_capture_without_gate",
        "positive_capture_with_gate"
    ]
].plot(
    kind="bar",
    figsize=(10, 5),
    rot=20
)

ax.set_ylabel("Positive capture rate")
ax.set_ylim(0, 1.05)
ax.set_title("Effect of Image Quality Gate")

plt.tight_layout()
plt.savefig(
    OUT / "quality_gate_comparison.png",
    dpi=200
)
plt.close()

print("\nStress test completed.")
