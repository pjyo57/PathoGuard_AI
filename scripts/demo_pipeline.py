import json
from pathlib import Path

import h5py
import numpy as np
import torch

from src.pcam_pipeline import PCamPipeline

ROOT = Path(__file__).resolve().parents[1]

torch.set_num_threads(4)

pipeline = PCamPipeline()

data = np.load(
    ROOT / "artifacts/triage/test_triage_predictions.npz"
)

indices = data["indices"]

out = ROOT / "artifacts/integration"
out.mkdir(parents=True, exist_ok=True)

results = []

with h5py.File(
    ROOT / "data/pcam/camelyonpatch_level_2_split_test_x.h5"
) as f:

    images = f["x"]

    for category in [
        "routine",
        "uncertain",
        "high_priority"
    ]:

        positions = np.flatnonzero(data[category])

        for position in positions[:10]:

            idx = int(indices[position])

            result = pipeline.assess(images[idx])

            if result["inference_performed"]:
                break

        else:
            print("No passing example:", category)
            continue

        result["dataset_index"] = idx
        result["reference_label"] = int(
            data["labels"][position]
        )
        result["expected_category"] = category

        results.append(result)

        print(json.dumps(result, indent=2))

blank = np.full(
    (96, 96, 3), 255, dtype=np.uint8
)

results.append(pipeline.assess(blank))

invalid = np.zeros(
    (32, 32, 3), dtype=np.uint8
)

results.append(pipeline.assess(invalid))

with open(out / "demo_results.json", "w") as f:
    json.dump(results, f, indent=2, allow_nan=False)

print("\nINTEGRATION SUMMARY")

for r in results:
    print(
        r["decision"],
        "| score:", r["calibrated_score"],
        "| inference:", r["inference_performed"]
    )
