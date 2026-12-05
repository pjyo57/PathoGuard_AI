from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from src.image_input import decode_patch


def encode(size=(96, 96), mode="RGB", fmt="PNG"):

    buffer = BytesIO()

    Image.new(mode, size).save(
        buffer,
        format=fmt
    )

    return buffer.getvalue()


def test_valid_rgb_patch():

    result = decode_patch(encode())

    assert result.shape == (96, 96, 3)
    assert result.dtype == np.uint8


def test_valid_jpeg():

    result = decode_patch(encode(fmt="JPEG"))

    assert result.shape == (96, 96, 3)


@pytest.mark.parametrize(
    "size",
    [(32, 32), (224, 224), (96, 95)]
)
def test_wrong_dimensions(size):

    with pytest.raises(ValueError):
        decode_patch(encode(size=size))


@pytest.mark.parametrize("mode", ["L", "RGBA"])
def test_wrong_channels(mode):

    with pytest.raises(ValueError):
        decode_patch(encode(mode=mode))


def test_empty_file():

    with pytest.raises(ValueError):
        decode_patch(b"")


def test_oversized_file():

    with pytest.raises(ValueError):
        decode_patch(b"x" * (2 * 1024 * 1024 + 1))


def test_wrong_format():

    with pytest.raises(ValueError):
        decode_patch(encode(fmt="BMP"))


def test_corrupted_file():

    with pytest.raises(OSError):
        decode_patch(b"not an image")
