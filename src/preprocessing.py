import numpy as np
import torch

from torchvision.transforms import Resize


PREPROCESSING_VERSION = "pcam-rgb-resize-v1"

INPUT_SIZE = 224

RESIZE = Resize(
    INPUT_SIZE,
    antialias=True
)


def preprocess(images: np.ndarray):

    images = np.asarray(images)

    if images.ndim == 3:
        images = images[None, ...]

    if images.ndim != 4:
        raise ValueError("Expected NHWC images")

    if images.shape[-1] != 3:
        raise ValueError("Expected RGB images")

    if images.shape[1:3] != (96, 96):
        raise ValueError("Expected 96x96 PCam patches")

    if images.dtype != np.uint8:
        raise ValueError("Expected uint8 image data")

    x = torch.from_numpy(
        np.ascontiguousarray(images)
    ).float() / 255.0

    x = x.permute(0, 3, 1, 2)

    x = RESIZE(x)

    if not torch.isfinite(x).all():
        raise ValueError("Non-finite tensor")

    if x.min() < 0 or x.max() > 1:
        raise ValueError("Invalid pixel range")

    return x


def validate_tensor(x):

    if x.ndim != 4:
        raise ValueError("Expected NCHW tensor")

    if tuple(x.shape[1:]) != (3, 224, 224):
        raise ValueError("Invalid tensor shape")

    if x.dtype != torch.float32:
        raise ValueError("Expected float32")

    if not torch.isfinite(x).all():
        raise ValueError("Non-finite input")

    if x.min() < 0 or x.max() > 1:
        raise ValueError("Preprocessing contract violated")

    return True
