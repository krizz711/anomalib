# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Antialiased resize that gives the same result after an export to OpenVINO.

An antialiased resize averages the pixels that it removes when an image gets smaller.
OpenVINO's CPU plugin skips the averaging of an exported ``Resize``, so the model sees a
different image than in PyTorch. The transform in this module computes the resize as two
matrix products instead, which give the same result on the CPU and the GPU.

Example:
    >>> import torch
    >>> from anomalib.data.transforms.resize import ExportableResize
    >>> transform = ExportableResize(size=(256, 256))
    >>> image = torch.rand(3, 900, 900)
    >>> output = transform(image)
    >>> output.shape
    torch.Size([3, 256, 256])
"""

from typing import Any

import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2 import Resize
from torchvision.transforms.v2.functional import is_pure_tensor
from torchvision.transforms.v2.functional._geometry import _check_interpolation, _compute_resized_output_size

# Number of pixels that the filter reaches to each side, counted in pixels of the smaller image.
FILTER_SUPPORT = {InterpolationMode.BILINEAR: 1, InterpolationMode.BICUBIC: 2}


def compute_resize_weights(
    input_size: int,
    output_size: int,
    interpolation: InterpolationMode = InterpolationMode.BILINEAR,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Compute the matrix that resizes one axis of an image with antialiasing.

    The weights are the same as in ``torch.nn.functional.interpolate`` with
    ``antialias=True``.

    Args:
        input_size (int): Number of input pixels along the axis
        output_size (int): Number of output pixels along the axis
        interpolation (InterpolationMode): ``BILINEAR`` or ``BICUBIC``. Defaults to
            ``InterpolationMode.BILINEAR``.
        device (torch.device | None): Device of the matrix. Defaults to ``None``.

    Returns:
        torch.Tensor: Matrix of shape ``[output_size, input_size]``. Each row holds the
            weights of the input pixels for one output pixel.

    Example:
        >>> compute_resize_weights(input_size=4, output_size=2)
        tensor([[0.4286, 0.4286, 0.1429, 0.0000],
                [0.0000, 0.1429, 0.4286, 0.4286]])
    """
    # Distances between pixel centers in steps of 1 / (2 * output_size) input pixels. They are whole numbers, so
    # pixels outside of the filter get a weight of exactly zero, also on devices that compute in 16 bit.
    step = 2 * torch.sym_max(input_size, output_size)
    limit = FILTER_SUPPORT[interpolation] * step
    input_centers = (2 * torch.arange(input_size, device=device) + 1) * output_size
    output_centers = (2 * torch.arange(output_size, device=device) + 1) * input_size
    distance = (input_centers - output_centers.unsqueeze(1)).abs().clamp(max=limit)

    x = distance / step
    if interpolation == InterpolationMode.BICUBIC:
        weights = torch.where(x < 1, (1.5 * x - 2.5) * x * x + 1, ((2.5 - 0.5 * x) * x - 4) * x + 2)
    else:
        weights = 1 - x
    weights = weights * (distance < limit)
    return weights / weights.sum(dim=1, keepdim=True)


class ExportableResize(Resize):
    """Resize transform with OpenVINO export support.

    Takes the same arguments and gives the same result as
    ``torchvision.transforms.v2.Resize``. Bilinear and bicubic resizing with antialiasing
    is computed as two matrix products. Everything else is left to torchvision.

    Example:
        >>> transform = ExportableResize((256, 256))
        >>> image = torch.rand(3, 900, 900)
        >>> output = transform(image)
        >>> output.shape
        torch.Size([3, 256, 256])
    """

    def transform(self, inpt: Any, params: dict[str, Any]) -> Any:  # noqa: ANN401
        """Resize the input.

        Args:
            inpt (Any): Input to resize
            params (dict[str, Any]): Transform parameters (unused)

        Returns:
            Any: Resized output
        """
        interpolation = _check_interpolation(self.interpolation)
        is_float_image = is_pure_tensor(inpt) and inpt.is_floating_point()
        if not (is_float_image and self.antialias and interpolation in FILTER_SUPPORT):
            return super().transform(inpt, params)

        height, width = inpt.shape[-2:]
        new_height, new_width = _compute_resized_output_size((height, width), size=self.size, max_size=self.max_size)
        if (new_height, new_width) == (height, width):
            return inpt
        rows = compute_resize_weights(height, new_height, interpolation, inpt.device).to(inpt.dtype)
        columns = compute_resize_weights(width, new_width, interpolation, inpt.device).to(inpt.dtype)
        # OpenVINO needs the images without a channel axis and the columns first: the CPU plugin can't compile a
        # Normalize behind a matrix product with channels, and the GPU plugin gets (rows @ images) @ columns.T wrong.
        images = inpt.reshape(-1, height, width)
        return (rows @ (images @ columns.T)).reshape(*inpt.shape[:-2], new_height, new_width)
