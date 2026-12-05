import argparse
import hashlib
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn

from torchvision.models import resnet50
from torchvision.transforms import Resize
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    brier_score_loss,
    log_loss,
)
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser()
parser.add_argument(
    "--split",
    choices=["valid", "test"],
    default="valid"
)
parser.add_argument("--samples", type=int, default=100)
parser.add_argument("--batch-size", type=int, default=16)
parser.add_argument("--threads", type=int, default=4)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

torch.manual_seed(args.seed)
torch.set_num_threads(args.threads)

model_path = ROOT / "supplied_model/model.pt"

model = resnet50(weights=None)
model.fc = nn.Linear(2048, 2)

model.load_state_dict(
    torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    ),
    strict=True
)

model.eval()

resize = Resize(224, antialias=True)

prefix = (
    ROOT / "data/pcam" /
    f"camelyonpatch_level_2_split_{args.split}"
)

with h5py.File(str(prefix) + "_y.h5", "r") as f:
    labels = f["y"][:].reshape(-1).astype(int)

indices = np.arange(len(labels))

if args.samples < len(labels):
    indices, _ = train_test_split(
        indices,
        train_size=args.samples,
        stratify=labels,
        random_state=args.seed
    )

indices = np.sort(indices)

y_true = labels[indices]

probabilities = []
all_logits = []

start = time.perf_counter()

with h5py.File(str(prefix) + "_x.h5", "r") as f:
    images = f["x"]

    with torch.inference_mode():

        for offset in tqdm(
            range(0, len(indices), args.batch_size)
        ):
            batch_ids = indices[
                offset:offset + args.batch_size
            ]

            batch = np.stack(
                [images[int(i)] for i in batch_ids]
            )

            batch = torch.from_numpy(batch)
            batch = batch.float() / 255.0
            batch = batch.permute(0, 3, 1, 2)

            batch = resize(batch)

            logits = model(batch)
            probs = torch.softmax(logits, dim=1)

            probabilities.extend(
                probs[:, 1].cpu().numpy()
            )

            all_logits.extend(
                logits.cpu().numpy()
            )

elapsed = time.perf_counter() - start

p = np.asarray(probabilities)
logits = np.asarray(all_logits)

pred = (p > 0.5).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_true, pred, labels=[0, 1]
).ravel()

fingerprint = hashlib.sha256(
    p.astype("<f4").tobytes()
).hexdigest()

metrics = {
    "model": "resnet50",
    "split": args.split,
    "samples": len(indices),
    "seed": args.seed,
    "threshold": 0.5,
    "accuracy": accuracy_score(y_true, pred),
    "auroc": roc_auc_score(y_true, p),
    "precision": precision_score(
        y_true, pred, zero_division=0
    ),
    "sensitivity": recall_score(y_true, pred),
    "specificity": tn / (tn + fp),
    "f1": f1_score(y_true, pred),
    "brier_score": brier_score_loss(y_true, p),
    "log_loss": log_loss(y_true, p),
    "true_negatives": int(tn),
    "false_positives": int(fp),
    "false_negatives": int(fn),
    "true_positives": int(tp),
    "elapsed_seconds": elapsed,
    "images_per_second": len(indices) / elapsed,
    "prediction_fingerprint": fingerprint,
}

out = ROOT / "artifacts/baseline"
out.mkdir(parents=True, exist_ok=True)

name = f"{args.split}_{len(indices)}"

with open(out / f"{name}_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

np.savez_compressed(
    out / f"{name}_predictions.npz",
    indices=indices,
    labels=y_true,
    probabilities=p,
    logits=logits
)

print(json.dumps(metrics, indent=2))
print("\nBaseline evaluation completed.")
