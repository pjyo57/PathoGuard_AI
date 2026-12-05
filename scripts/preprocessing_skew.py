import json
from pathlib import Path

import h5py
import numpy as np
import torch

from scipy.special import softmax
from sklearn.metrics import roc_auc_score

from src.model import PathologyModel
from src.preprocessing import preprocess
from src.triage import TriageEngine


ROOT = Path(__file__).resolve().parents[1]

OUT = ROOT / "artifacts/robustness"

OUT.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(4)

model = PathologyModel()
triage = TriageEngine()

baseline = np.load(
    ROOT / "artifacts/baseline/valid_2000_predictions.npz"
)

rng = np.random.default_rng(42)

positions = np.sort(
    rng.choice(
        len(baseline["labels"]),
        size=200,
        replace=False
    )
)

indices = baseline["indices"][positions]
y = baseline["labels"][positions]

reference = baseline["probabilities"][positions]

path = (
    ROOT / "data/pcam/"
    "camelyonpatch_level_2_split_valid_x.h5"
)

with h5py.File(path, "r") as f:
    images = np.stack([
        f["x"][int(i)]
        for i in indices
    ])

mean = torch.tensor(
    [0.485, 0.456, 0.406]
).view(1, 3, 1, 1)

std = torch.tensor(
    [0.229, 0.224, 0.225]
).view(1, 3, 1, 1)

clean_logits = []
skew_logits = []

guard_blocked = False

with torch.inference_mode():

    for start in range(0, len(images), 16):

        batch = images[start:start + 16]

        x = preprocess(batch)

        clean = model.predict_tensor(x)

        incorrect = (x - mean) / std

        try:
            model.predict_tensor(incorrect)
        except ValueError:
            guard_blocked = True

        # Deliberately bypass the contract guard
        # ONLY for this controlled experiment.
        skew = model.model(incorrect)

        clean_logits.extend(clean.numpy())
        skew_logits.extend(skew.numpy())

clean_logits = np.asarray(clean_logits)
skew_logits = np.asarray(skew_logits)

clean_p = softmax(clean_logits, axis=1)[:, 1]
skew_p = softmax(skew_logits, axis=1)[:, 1]

clean_cal = triage.calibrate(clean_logits)
skew_cal = triage.calibrate(skew_logits)

clean_routes = np.array([
    triage.route(p) for p in clean_cal
])

skew_routes = np.array([
    triage.route(p) for p in skew_cal
])

parity_error = float(
    np.max(np.abs(clean_p - reference))
)


def metrics(p, routes):

    positive = y == 1
    routine = routes == "ROUTINE_REVIEW"
    urgent = routes == "HIGH_PRIORITY"

    missed = int((positive & routine).sum())

    return {
        "auroc": float(roc_auc_score(y, p)),
        "missed_positive": missed,
        "positive_capture": float(
            1 - missed / positive.sum()
        ),
        "routine": int(routine.sum()),
        "uncertain": int(
            (routes == "UNCERTAIN_REVIEW").sum()
        ),
        "high_priority": int(urgent.sum())
    }


report = {
    "experiment": "preprocessing_skew",
    "samples": len(y),
    "split": "validation",
    "torch_version": str(torch.__version__),
    "legacy_parity_max_abs_error": parity_error,
    "legacy_parity_pass": parity_error <= 1e-5,
    "clean": metrics(clean_p, clean_routes),
    "incorrect_normalization": metrics(
        skew_p, skew_routes
    ),
    "mean_probability_shift": float(
        np.abs(clean_p - skew_p).mean()
    ),
    "classification_flip_rate": float(
        ((clean_p > 0.5) != (skew_p > 0.5)).mean()
    ),
    "triage_flip_rate": float(
        (clean_routes != skew_routes).mean()
    ),
    "contract_guard_blocked_skew": guard_blocked
}

with open(OUT / "preprocessing_skew.json", "w") as f:
    json.dump(report, f, indent=2)

print(json.dumps(report, indent=2))
