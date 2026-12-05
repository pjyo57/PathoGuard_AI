import json
from pathlib import Path

import h5py
import numpy as np

from src.drift import (
    feature_matrix,
    fit_reference
)


ROOT = Path(__file__).resolve().parents[1]

OUT = ROOT / "artifacts/drift"

DATA = (
    ROOT / "data/pcam/"
    "camelyonpatch_level_2_split_valid_x.h5"
)


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)

    with h5py.File(DATA, "r") as f:
        indices = np.sort(
            rng.choice(
                len(f["x"]),
                size=1000,
                replace=False
            )
        )

        images = np.stack([
            f["x"][int(i)]
            for i in indices
        ])

    features = feature_matrix(images)

    profile = fit_reference(features)

    profile.update({
        "dataset": "PatchCamelyon",
        "reference_split": "validation",
        "seed": 42,
        "samples": len(images),
        "indices": indices.tolist(),
    })

    path = OUT / "reference_profile.json"

    path.write_text(
        json.dumps(
            profile,
            indent=2,
            allow_nan=False
        )
    )

    print("REFERENCE PROFILE")

    for name, item in profile["features"].items():
        print(
            f"{name:18s} "
            f"mean={item['mean']:.4f} "
            f"std={item['std']:.4f}"
        )

    print("Reference samples:", len(images))
    print("Saved:", path)


if __name__ == "__main__":
    main()
