from io import BytesIO
from pathlib import Path

import h5py
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "pcam"

MAX_UPLOAD_BYTES = 2 * 1024 * 1024


def decode_patch(content: bytes):

    if not content or len(content) > MAX_UPLOAD_BYTES:
        raise ValueError("Invalid image file size")

    with Image.open(BytesIO(content)) as image:

        if image.format not in {"PNG", "JPEG"}:
            raise ValueError("Only PNG and JPEG are supported")

        if image.size != (96, 96):
            raise ValueError("Expected a 96 x 96 pixel image")

        if image.mode != "RGB":
            raise ValueError("Expected an RGB image")

        if getattr(image, "n_frames", 1) != 1:
            raise ValueError("Animated images are not supported")

        array = np.asarray(image).copy()

    if array.shape != (96, 96, 3):
        raise ValueError("Invalid image shape")

    if array.dtype != np.uint8:
        raise ValueError("Expected uint8 pixels")

    return array


def load_test_patch(index: int):

    x_path = DATA / "camelyonpatch_level_2_split_test_x.h5"
    y_path = DATA / "camelyonpatch_level_2_split_test_y.h5"

    with h5py.File(x_path, "r") as file:

        dataset = file["x"]

        if type(index) is not int or not 0 <= index < len(dataset):
            raise ValueError("Invalid test patch index")

        image = np.asarray(dataset[index])

    with h5py.File(y_path, "r") as file:
        label = int(np.asarray(file["y"][index]).item())

    return image, label
