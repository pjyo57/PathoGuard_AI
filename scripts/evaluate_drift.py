import json
from pathlib import Path

import cv2
import h5py
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.drift import (
    FEATURES,
    feature_matrix,
    detect_drift
)

from src.quality import QualityGate


ROOT = Path(__file__).resolve().parents[1]

OUT = ROOT / "artifacts/drift"

DATA = (
    ROOT / "data/pcam/"
    "camelyonpatch_level_2_split_test_x.h5"
)


def corrupt(image, scenario, rng):
    x = image.astype(np.float32)

    if scenario == "clean":
        return image.copy()

    if scenario == "blur":
        return cv2.GaussianBlur(
            image, (9, 9), 3
        )

    if scenario == "bright":
        x = x * 1.5 + 25

    elif scenario == "dark":
        x = x * 0.45

    elif scenario == "color_shift":
        x = x * np.array([1.3, 0.7, 1.2])

    elif scenario == "noise":
        x = x + rng.normal(0, 30, x.shape)

    elif scenario == "blank":
        return np.full_like(image, 255)

    else:
        raise ValueError(scenario)

    return np.clip(x, 0, 255).astype(np.uint8)


def main():
    rng = np.random.default_rng(2026)

    profile = json.loads(
        (OUT / "reference_profile.json").read_text()
    )

    gate = QualityGate()

    with h5py.File(DATA, "r") as f:
        indices = rng.choice(
            len(f["x"]),
            size=1000,
            replace=False
        )

        images = np.stack([
            f["x"][int(i)]
            for i in indices
        ])

    batches = np.split(images, 5)

    results = {}
    rows = []

    def evaluate(name, batch):
        features = feature_matrix(batch)

        result = detect_drift(
            profile, features
        )

        rejection_rate = float(np.mean([
            not gate.assess(image)["passed"]
            for image in batch
        ]))

        result["quality_rejection_rate"] = (
            rejection_rate
        )

        results[name] = result

        rows.append({
            "scenario": name,
            "samples": len(batch),
            "status": result["status"],
            "drifted_features": len(
                result["drifted_features"]
            ),
            "warning_features": len(
                result["warning_features"]
            ),
            "max_psi": max(
                v["psi"]
                for v in result["features"].values()
            ),
            "quality_rejection_rate": rejection_rate,
        })

        print(
            name,
            result["status"],
            result["drifted_features"],
            flush=True
        )

    for i, batch in enumerate(batches):
        evaluate(f"clean_{i+1}", batch)

    base = batches[0]

    scenarios = [
        "blur",
        "bright",
        "dark",
        "color_shift",
        "noise",
        "blank",
    ]

    for scenario in scenarios:
        batch = np.stack([
            corrupt(image, scenario, rng)
            for image in base
        ])

        evaluate(scenario, batch)

    shifted = np.stack([
        corrupt(image, "color_shift", rng)
        for image in base
    ])

    order = rng.permutation(len(base))

    gradual = []

    for fraction in [0, 0.10, 0.25, 0.50, 0.75, 1.0]:
        batch = base.copy()

        n = int(len(batch) * fraction)

        selected = order[:n]

        batch[selected] = shifted[selected]

        name = f"gradual_{int(fraction*100)}"

        evaluate(name, batch)

        gradual.append({
            "corrupted_fraction": fraction,
            "max_psi": rows[-1]["max_psi"],
            "drifted_features": rows[-1]["drifted_features"],
            "status": rows[-1]["status"],
        })

    df = pd.DataFrame(rows)

    df.to_csv(
        OUT / "drift_comparison.csv",
        index=False
    )

    clean = df[df["scenario"].str.startswith("clean_")]

    summary = {
        "reference_samples": profile["samples"],
        "test_indices": indices.tolist(),
        "batch_size": 200,
        "seed": 2026,
        "clean_batches": len(clean),
        "clean_drift_alerts": int(
            (clean["status"] == "DRIFT").sum()
        ),
        "clean_warning_alerts": int(
            (clean["status"] == "WARNING").sum()
        ),
        "clinical_validation": False,
        "results": results,
        "gradual_drift": gradual,
    }

    (OUT / "drift_results.json").write_text(
        json.dumps(
            summary,
            indent=2,
            allow_nan=False
        )
    )

    names = ["clean_1"] + scenarios

    matrix = np.array([
        [
            results[name]["features"][f]["psi"]
            for f in FEATURES
        ]
        for name in names
    ])

    fig, ax = plt.subplots(figsize=(12, 5))

    im = ax.imshow(
        np.log1p(matrix),
        cmap="YlOrRd",
        aspect="auto"
    )

    ax.set_xticks(range(len(FEATURES)))
    ax.set_xticklabels(
        FEATURES,
        rotation=30,
        ha="right"
    )

    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)

    for i in range(len(names)):
        for j in range(len(FEATURES)):
            ax.text(
                j, i,
                f"{matrix[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=9
            )

    fig.colorbar(im, ax=ax, label="log(1 + PSI)")

    ax.set_title(
        "PathoGuard AI — Feature Distribution Drift"
    )

    fig.tight_layout()

    fig.savefig(
        OUT / "drift_heatmap.png",
        dpi=200
    )

    plt.close(fig)

    g = pd.DataFrame(gradual)

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        g["corrupted_fraction"] * 100,
        g["max_psi"],
        marker="o"
    )

    ax.axhline(
        0.10,
        color="orange",
        linestyle="--",
        label="PSI warning threshold"
    )

    ax.axhline(
        0.25,
        color="red",
        linestyle="--",
        label="PSI drift threshold"
    )

    ax.set_xlabel("Colour-shifted patches (%)")
    ax.set_ylabel("Maximum feature PSI")
    ax.set_title("Sensitivity to Gradual Colour Drift")
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        OUT / "gradual_drift.png",
        dpi=200
    )

    plt.close(fig)

    print("\nDRIFT EXPERIMENT RESULTS\n")
    print(df.round(4).to_string(index=False))

    print("\nClean drift alerts:",
          summary["clean_drift_alerts"])

    print("Clean warning alerts:",
          summary["clean_warning_alerts"])

    print("Drift evaluation completed.")


if __name__ == "__main__":
    main()
