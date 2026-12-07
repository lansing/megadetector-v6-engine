"""PResNet backbone (ResNet-18/101, 'vd' variant) rewritten for ONNX export.

Attribution
-----------
Reimplementation of ``rtdetrv2_pytorch`` (lyuwenyu/RT-DETR, Apache-2.0), as vendored by
PyTorch-Wildlife / CameraTraps at commit ``4077ae20faef52f6195e48649035c87f7069d931``.
Attribute names (``conv1.conv1_1``, ``res_layers.N.blocks.M.branch2a``, ...) are
preserved because ONNX tensor names and the committed H_c scales depend on them.
The pretrained Paddle-weight download upstream performs is removed on purpose: the
checkpoint supplies every weight, and a silent download would make exports
non-reproducible.
"""

from __future__ import annotations

from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

from mdv6.models.rtdetr.common import ConvNormLayer, FrozenBatchNorm2d, get_activation

RESNET_BLOCK_COUNTS: dict[int, list[int]] = {
    18: [2, 2, 2, 2],
    34: [3, 4, 6, 3],
    50: [3, 4, 6, 3],
    101: [3, 4, 23, 3],
}


class BasicBlock(nn.Module):
    """Two 3x3 convs with an optional projection shortcut (ResNet-18/34)."""

    expansion = 1

    def __init__(
        self,
        ch_in: int,
        ch_out: int,
        stride: int,
        shortcut: bool,
        act: str = "relu",
        variant: str = "b",
    ) -> None:
        super().__init__()
        self.shortcut = shortcut
        if not shortcut:
            if variant == "d" and stride == 2:
                self.short = nn.Sequential(
                    OrderedDict(
                        [
                            ("pool", nn.AvgPool2d(2, 2, 0, ceil_mode=True)),
                            ("conv", ConvNormLayer(ch_in, ch_out, 1, 1)),
                        ]
                    )
                )
            else:
                self.short = ConvNormLayer(ch_in, ch_out, 1, stride)

        self.branch2a = ConvNormLayer(ch_in, ch_out, 3, stride, act=act)
        self.branch2b = ConvNormLayer(ch_out, ch_out, 3, 1, act=None)
        self.act = nn.Identity() if act is None else get_activation(act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Residual block forward."""
        out = self.branch2a(x)
        out = self.branch2b(out)
        short = x if self.shortcut else self.short(x)
        return self.act(out + short)


class BottleNeck(nn.Module):
    """1x1 - 3x3 - 1x1 bottleneck with an optional projection shortcut (ResNet-50+)."""

    expansion = 4

    def __init__(
        self,
        ch_in: int,
        ch_out: int,
        stride: int,
        shortcut: bool,
        act: str = "relu",
        variant: str = "b",
    ) -> None:
        super().__init__()
        if variant == "a":
            stride1, stride2 = stride, 1
        else:
            stride1, stride2 = 1, stride

        width = ch_out
        self.branch2a = ConvNormLayer(ch_in, width, 1, stride1, act=act)
        self.branch2b = ConvNormLayer(width, width, 3, stride2, act=act)
        self.branch2c = ConvNormLayer(width, ch_out * self.expansion, 1, 1)

        self.shortcut = shortcut
        if not shortcut:
            if variant == "d" and stride == 2:
                self.short = nn.Sequential(
                    OrderedDict(
                        [
                            ("pool", nn.AvgPool2d(2, 2, 0, ceil_mode=True)),
                            ("conv", ConvNormLayer(ch_in, ch_out * self.expansion, 1, 1)),
                        ]
                    )
                )
            else:
                self.short = ConvNormLayer(ch_in, ch_out * self.expansion, 1, stride)

        self.act = nn.Identity() if act is None else get_activation(act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Residual block forward."""
        out = self.branch2c(self.branch2b(self.branch2a(x)))
        short = x if self.shortcut else self.short(x)
        return self.act(out + short)


class Blocks(nn.Module):
    """One ResNet stage: ``count`` blocks, the first one strided except for stage 2."""

    def __init__(
        self,
        block: type[BasicBlock | BottleNeck],
        ch_in: int,
        ch_out: int,
        count: int,
        stage_num: int,
        act: str = "relu",
        variant: str = "b",
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList()
        for i in range(count):
            self.blocks.append(
                block(
                    ch_in,
                    ch_out,
                    stride=2 if i == 0 and stage_num != 2 else 1,
                    shortcut=i != 0,
                    variant=variant,
                    act=act,
                )
            )
            if i == 0:
                ch_in = ch_out * block.expansion

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the stage."""
        out = x
        for block in self.blocks:
            out = block(out)
        return out


class PResNet(nn.Module):
    """ResNet backbone used by both RT-DETR variants.

    Args:
        depth: 18, 34, 50 or 101.
        variant: ResNet variant; the 'vd' config uses ``d``.
        num_stages: Number of residual stages to build.
        return_idx: Stage indices whose outputs are returned (0-based over built stages).
        act: Activation name inside conv blocks.
        freeze_at: Freeze parameters up to and including this stage index; -1 disables.
        freeze_norm: Replace every BatchNorm2d with :class:`FrozenBatchNorm2d`.
        pretrained: Rejected when true; weights always come from the checkpoint.
    """

    def __init__(
        self,
        depth: int,
        variant: str = "d",
        num_stages: int = 4,
        return_idx: list[int] | None = None,
        act: str = "relu",
        freeze_at: int = -1,
        freeze_norm: bool = True,
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        if pretrained:
            raise ValueError(
                "PResNet(pretrained=True) is not supported: the MegaDetector checkpoint "
                "supplies the weights and a download would break reproducibility"
            )
        if depth not in RESNET_BLOCK_COUNTS:
            raise ValueError(f"unsupported ResNet depth {depth}")

        block_nums = RESNET_BLOCK_COUNTS[depth]
        ch_in = 64
        if variant in {"c", "d"}:
            conv_def: list[tuple[int, int, int, int, str]] = [
                (3, ch_in // 2, 3, 2, "conv1_1"),
                (ch_in // 2, ch_in // 2, 3, 1, "conv1_2"),
                (ch_in // 2, ch_in, 3, 1, "conv1_3"),
            ]
        else:
            conv_def = [(3, ch_in, 7, 2, "conv1_1")]

        self.conv1 = nn.Sequential(
            OrderedDict(
                (name, ConvNormLayer(cin, cout, k, s, act=act))
                for cin, cout, k, s, name in conv_def
            )
        )

        ch_out_list = [64, 128, 256, 512]
        block: type[BasicBlock | BottleNeck] = BottleNeck if depth >= 50 else BasicBlock
        out_channels = [block.expansion * v for v in ch_out_list]
        out_strides = [4, 8, 16, 32]

        self.res_layers = nn.ModuleList()
        for i in range(num_stages):
            self.res_layers.append(
                Blocks(block, ch_in, ch_out_list[i], block_nums[i], i + 2, act=act, variant=variant)
            )
            ch_in = out_channels[i]

        self.return_idx = return_idx if return_idx is not None else [0, 1, 2, 3]
        self.out_channels = [out_channels[i] for i in self.return_idx]
        self.out_strides = [out_strides[i] for i in self.return_idx]

        if freeze_at >= 0:
            self._freeze_parameters(self.conv1)
            for i in range(min(freeze_at, num_stages)):
                self._freeze_parameters(self.res_layers[i])
        if freeze_norm:
            self._freeze_norm(self)

    @staticmethod
    def _freeze_parameters(module: nn.Module) -> None:
        for parameter in module.parameters():
            parameter.requires_grad = False

    def _freeze_norm(self, module: nn.Module) -> nn.Module:
        """Recursively swap BatchNorm2d for FrozenBatchNorm2d, preserving buffers."""
        if isinstance(module, nn.BatchNorm2d):
            return FrozenBatchNorm2d(module.num_features)
        for name, child in module.named_children():
            frozen = self._freeze_norm(child)
            if frozen is not child:
                setattr(module, name, frozen)
        return module

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Return the feature maps at ``return_idx``."""
        conv1 = self.conv1(x)
        x = F.max_pool2d(conv1, kernel_size=3, stride=2, padding=1)
        outs: list[torch.Tensor] = []
        for idx, stage in enumerate(self.res_layers):
            x = stage(x)
            if idx in self.return_idx:
                outs.append(x)
        return outs
