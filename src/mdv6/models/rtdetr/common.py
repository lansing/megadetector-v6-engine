"""Shared layers for the RT-DETR model definition.

Attribution
-----------
This module is a reimplementation of ``rtdetrv2_pytorch`` by lyuwenyu
(https://github.com/lyuwenyu/RT-DETR, Apache-2.0), as vendored by PyTorch-Wildlife /
CameraTraps (https://github.com/microsoft/CameraTraps, MIT) at commit
``4077ae20faef52f6195e48649035c87f7069d931``, read 2026-12-07.

It is a rewrite for ONNX/TensorRT export, not a copy of the training framework: the
training-only machinery (matchers, criterion, denoising sampling, EMA, YAML object
registry) is deliberately absent. Public attribute names are preserved exactly. That is
not cosmetic: ONNX tensor names are derived from module attribute paths, and the
committed ``H_c`` scale tables are keyed by those names. Renaming ``conv1_1`` or
``res_layers.0.blocks.0.branch2a`` would silently detach the scales.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def get_activation(name: str | None, *, inplace: bool = True) -> nn.Module:
    """Return the activation module named by the RT-DETR configs.

    Args:
        name: One of ``silu``/``swish``, ``relu``, ``leaky_relu``, ``gelu``,
            ``hardsigmoid``, or ``None`` for identity.
        inplace: Value applied to modules that support it.

    Returns:
        A fresh activation module.

    Raises:
        ValueError: The name is not supported.
    """
    if name is None:
        return nn.Identity()
    key = name.lower()
    modules: dict[str, nn.Module] = {
        "silu": nn.SiLU(),
        "swish": nn.SiLU(),
        "relu": nn.ReLU(),
        "leaky_relu": nn.LeakyReLU(),
        "gelu": nn.GELU(),
        "hardsigmoid": nn.Hardsigmoid(),
    }
    try:
        module = modules[key]
    except KeyError:
        raise ValueError(f"unsupported activation {name!r}") from None
    if hasattr(module, "inplace"):
        module.inplace = inplace  # type: ignore[attr-defined]
    return module


class FrozenBatchNorm2d(nn.Module):
    """BatchNorm2d with frozen statistics and affine parameters.

    The buffers are folded into a per-channel scale and bias at forward time, which
    exports as ``Mul`` + ``Add`` rather than a batch-norm op. The checkpoint's
    ``num_batches_tracked`` entries are dropped on load so the state dict matches.

    Args:
        num_features: Number of channels.
        eps: Numerical epsilon, applied before the inverse square root.
    """

    def __init__(self, num_features: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.register_buffer("weight", torch.ones(num_features))
        self.register_buffer("bias", torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))

    def _load_from_state_dict(  # type: ignore[override]
        self,
        state_dict: dict[str, torch.Tensor],
        prefix: str,
        local_metadata: dict[str, object],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        tracked = prefix + "num_batches_tracked"
        state_dict.pop(tracked, None)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the frozen normalisation."""
        w = self.weight.reshape(1, -1, 1, 1)
        b = self.bias.reshape(1, -1, 1, 1)
        rv = self.running_var.reshape(1, -1, 1, 1)
        rm = self.running_mean.reshape(1, -1, 1, 1)
        scale = w * (rv + self.eps).rsqrt()
        bias = b - rm * scale
        return x * scale + bias

    def extra_repr(self) -> str:
        """Show the channel count and epsilon."""
        return f"{self.num_features}, eps={self.eps}"


class ConvNormLayer(nn.Module):
    """Conv2d followed by BatchNorm2d and an optional activation.

    Args:
        ch_in: Input channels.
        ch_out: Output channels.
        kernel_size: Convolution kernel size.
        stride: Convolution stride.
        padding: Explicit padding; defaults to ``(kernel_size - 1) // 2``.
        bias: Whether the convolution has a bias (upstream keeps it off before BatchNorm).
        act: Activation name, or ``None``.
    """

    def __init__(
        self,
        ch_in: int,
        ch_out: int,
        kernel_size: int,
        stride: int,
        padding: int | None = None,
        bias: bool = False,
        act: str | None = None,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            ch_in,
            ch_out,
            kernel_size,
            stride,
            padding=(kernel_size - 1) // 2 if padding is None else padding,
            bias=bias,
        )
        self.norm = nn.BatchNorm2d(ch_out)
        self.act = get_activation(act) if act is not None else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply conv, norm and activation."""
        return self.act(self.norm(self.conv(x)))


def inverse_sigmoid(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Logit of ``x`` with both tails clamped, as used by the box refinement."""
    clamped = x.clip(min=0.0, max=1.0)
    return torch.log(clamped.clip(min=eps) / (1 - clamped).clip(min=eps))


def bias_init_with_prob(prior_prob: float = 0.01) -> float:
    """Return the classification bias that starts at ``prior_prob`` after sigmoid."""
    return float(-math.log((1 - prior_prob) / prior_prob))
