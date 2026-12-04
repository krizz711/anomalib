# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for ``ExportableResize``."""

import pytest
import torch
from PIL import Image
from torchvision.transforms.v2 import InterpolationMode, Resize
from torchvision.tv_tensors import Image as ImageTensor
from torchvision.tv_tensors import Mask

from anomalib.data.transforms import ExportableResize
from anomalib.data.transforms.resize import compute_resize_weights

INTERPOLATIONS = [InterpolationMode.BILINEAR, InterpolationMode.BICUBIC]


@pytest.mark.parametrize("interpolation", INTERPOLATIONS)
@pytest.mark.parametrize(("input_size", "output_size"), [(900, 256), (33, 32), (20, 32), (256, 1)])
def test_weights_of_each_output_pixel_sum_to_one(
    input_size: int,
    output_size: int,
    interpolation: InterpolationMode,
) -> None:
    """Resizing must not change the brightness of an image."""
    weights = compute_resize_weights(input_size, output_size, interpolation)

    assert weights.shape == (output_size, input_size)
    torch.testing.assert_close(weights.sum(dim=1), torch.ones(output_size))


@pytest.mark.parametrize("interpolation", INTERPOLATIONS)
@pytest.mark.parametrize(
    ("input_size", "kwargs"),
    [
        pytest.param((90, 120), {"size": (32, 24)}, id="smaller"),
        pytest.param((20, 24), {"size": (32, 64)}, id="larger"),
        pytest.param((90, 20), {"size": (32, 32)}, id="smaller-and-larger"),
        pytest.param((90, 120), {"size": 32}, id="smaller-edge"),
        pytest.param((90, 120), {"size": 32, "max_size": 36}, id="max-size"),
        pytest.param((90, 120), {"size": None, "max_size": 36}, id="larger-edge"),
        pytest.param((32, 32), {"size": (32, 32)}, id="unchanged"),
    ],
)
def test_matches_torchvision(input_size: tuple[int, int], kwargs: dict, interpolation: InterpolationMode) -> None:
    """Float images are resized like in torchvision."""
    image = torch.rand(2, 3, *input_size)

    actual = ExportableResize(interpolation=interpolation, **kwargs)(image)

    torch.testing.assert_close(actual, Resize(interpolation=interpolation, **kwargs)(image), rtol=0, atol=1e-4)


@pytest.mark.parametrize(
    ("inpt", "kwargs"),
    [
        pytest.param(torch.rand(3, 90, 120), {"antialias": False}, id="no-antialias"),
        pytest.param(torch.rand(3, 90, 120), {"interpolation": InterpolationMode.NEAREST}, id="nearest"),
        pytest.param(torch.randint(256, (3, 90, 120), dtype=torch.uint8), {}, id="uint8"),
        pytest.param(ImageTensor(torch.rand(3, 90, 120)), {}, id="image"),
        pytest.param(Mask(torch.randint(2, (90, 120))), {}, id="mask"),
        pytest.param(Image.effect_noise((120, 90), 50), {}, id="pil"),
    ],
)
def test_leaves_everything_else_to_torchvision(inpt: torch.Tensor | Image.Image, kwargs: dict) -> None:
    """Other inputs and settings give exactly the output of torchvision."""
    actual = ExportableResize((32, 24), **kwargs)(inpt)
    expected = Resize((32, 24), **kwargs)(inpt)

    assert type(actual) is type(expected)
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    else:
        assert actual == expected
