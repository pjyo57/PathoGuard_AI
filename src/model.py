import hashlib
from pathlib import Path

import torch
import torch.nn as nn

from torchvision.models import resnet50

from src.preprocessing import (
    preprocess,
    validate_tensor
)


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "supplied_model/model.pt"

EXPECTED_SHA256 = (
    "6b90cf0c0e1ed08f50f2ca5493c094b"
    "27646d02fc09c9d8046167025362a0186"
)


def model_fingerprint(path=MODEL_PATH):

    digest = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


class PathologyModel:

    def __init__(self, path=MODEL_PATH):

        self.path = Path(path)

        self.fingerprint = model_fingerprint(
            self.path
        )

        if self.fingerprint != EXPECTED_SHA256:
            raise RuntimeError(
                "Unexpected model fingerprint"
            )

        self.model = resnet50(weights=None)

        self.model.fc = nn.Linear(2048, 2)

        state = torch.load(
            self.path,
            map_location="cpu",
            weights_only=True
        )

        self.model.load_state_dict(
            state,
            strict=True
        )

        self.model.eval()

    @torch.inference_mode()
    def predict_tensor(self, x):

        validate_tensor(x)

        return self.model(x)

    @torch.inference_mode()
    def predict(self, images):

        x = preprocess(images)

        return self.predict_tensor(x)
