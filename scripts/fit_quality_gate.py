import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from src.quality import quality_metrics

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/robustness"

OUT.mkdir(parents=True, exist_ok=True)

path = (
    ROOT / "data/pcam/"
    "camelyonpatch_level_2_split_valid_x.h5"
)

rng = np.random.default_rng(42)

with h5py.File(path, "r") as f:

    indices = np.sort(
        rng.choice(
            len(f["x"]),
            size=1000,
            replace=False
        )
    )

    rows = [
        quality_metrics(f["x"][int(i)])
        for i in indices
    ]

df = pd.DataFrame(rows)

df.to_csv(
    OUT / "quality_reference.csv",
    index=False
)

thresholds = {
    "min_sharpness": float(
        df["sharpness"].quantile(0.01)
    ),
    "min_contrast": float(
        df["contrast"].quantile(0.01)
    ),
    "min_brightness": float(
        df["brightness"].quantile(0.005)
    ),
    "max_brightness": float(
        df["brightness"].quantile(0.995)
    ),
    "min_tissue": float(
        df["tissue_fraction"].quantile(0.01)
    )
}

report = {
    "version": "quality-gate-v1",
    "reference_split": "validation",
    "samples": len(df),
    "seed": 42,
    "thresholds": thresholds,
    "clinical_validation": False
}

with open(OUT / "quality_policy.json", "w") as f:
    json.dump(report, f, indent=2)

print(json.dumps(report, indent=2))
print("Quality gate fitted.")
