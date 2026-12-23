"""In-graph input preprocessing for YOLOv10 exports.

Ported from ``PytorchWildlife_Export/model_exporters/input_preprocessing_wrapper.py``
(the reference exporter, written by the same author). The wrapper is exported
to its own tiny ONNX graph and merged in front of the detector, so the
preprocessing becomes part of the shipped graph rather than a caller contract:

1. Cast uint8 -> float32 (if ``allow_uint8``)
2. Transpose NHWC -> NCHW (if ``allow_nhwc``)
3. Divide by 255.0 (if ``allow_denormalized``)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class InputPreprocessingWrapper(nn.Module):
    """Prepend uint8/NHWC/denormalisation steps to a detector graph."""

    def __init__(
        self,
        allow_uint8: bool = False,
        allow_nhwc: bool = False,
        allow_denormalized: bool = False,
    ) -> None:
        """Record which preprocessing steps ``forward`` applies, in order."""
        super().__init__()
        self.allow_uint8 = allow_uint8
        self.allow_nhwc = allow_nhwc
        self.allow_denormalized = allow_denormalized

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the enabled preprocessing steps to ``x``."""
        if self.allow_uint8:
            x = x.float()
        if self.allow_nhwc:
            x = x.permute(0, 3, 1, 2)
        if self.allow_denormalized:
            x = x / 255.0
        return x

    def get_input_shape(self, nchw_shape: tuple[int, int, int, int]) -> tuple[int, ...]:
        """Return the input shape this wrapper expects for an NCHW detector."""
        n, c, h, w = nchw_shape
        if self.allow_nhwc:
            return (n, h, w, c)
        return nchw_shape

    def get_input_dtype(self) -> torch.dtype:
        """Return the input dtype this wrapper expects."""
        return torch.uint8 if self.allow_uint8 else torch.float32

    def make_dummy_input(
        self, nchw_shape: tuple[int, int, int, int], device: torch.device | None = None
    ) -> torch.Tensor:
        """Return a zero dummy input with the wrapper's expected shape/dtype."""
        if device is None:
            device = torch.device("cpu")
        return torch.zeros(
            self.get_input_shape(nchw_shape), dtype=self.get_input_dtype(), device=device
        )
