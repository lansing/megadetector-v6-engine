"""Build the RT-DETR module from a config and load a MegaDetector checkpoint.

The ONNX naming contract depends on this file in one specific way: the model wrapper
exposes ``backbone``, ``encoder`` and ``decoder`` attributes, and the checkpoint's
state-dict keys are exactly ``backbone.*``, ``encoder.*``, ``decoder.*``. Loading is
strict, so any rename in the rewrite fails here before it can silently detach the
committed scale tables.

Deliberate deviations from upstream, both required by MegaDetector v6:

* ``PResNet(pretrained=False)`` is forced. The shipped configs set ``pretrained: True``,
  which would download Paddle backbone weights at build time.
* ``torch.load(weights_only=False)`` is required: the checkpoints are full training
  dicts (optimizer, EMA, scaler), not tensor bundles.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import yaml

from mdv6.models.rtdetr.backbone import PResNet
from mdv6.models.rtdetr.decoder import RTDETRTransformerv2
from mdv6.models.rtdetr.hybrid_encoder import HybridEncoder

CONFIG_DIR = Path(__file__).resolve().parent / "configs"
CONFIG_FILES: dict[str, str] = {"rtdetr-c": "c.yml", "rtdetr-e": "e.yml"}


class RTDETR(nn.Module):
    """The deployed RT-DETR assembly: backbone -> encoder -> decoder."""

    def __init__(self, backbone: nn.Module, encoder: nn.Module, decoder: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone
        self.decoder = decoder
        self.encoder = encoder

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run the full detector and return the decoder's prediction dict."""
        features = self.backbone(x)
        features = self.encoder(features)
        return self.decoder(features)  # type: ignore[no-any-return]

    def deploy(self) -> RTDETR:
        """Eval mode plus re-parameterisation fusion, exactly as upstream."""
        self.eval()
        for module in self.modules():
            if hasattr(module, "convert_to_deploy"):
                module.convert_to_deploy()  # type: ignore[operator]
        return self


def config_path(model_key: str) -> Path:
    """Return the config file for a registry model key.

    Raises:
        KeyError: The model has no RT-DETR config (YOLO placeholders, unknown keys).
    """
    return CONFIG_DIR / CONFIG_FILES[model_key]


def load_config(path: Path) -> dict[str, Any]:
    """Load a merged RT-DETR config file.

    Raises:
        ValueError: A required section is missing.
    """
    with path.open("rb") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    for section in ("backbone", "encoder", "decoder"):
        if section not in cfg:
            raise ValueError(f"{path}: missing '{section}' section")
    return cfg


def build_model(cfg: Mapping[str, Any]) -> RTDETR:
    """Instantiate the module tree described by ``cfg``."""
    backbone_cfg = dict(cfg["backbone"])
    backbone_cfg["pretrained"] = False
    eval_spatial_size = cfg.get("eval_spatial_size")
    backbone = PResNet(**backbone_cfg)
    encoder = HybridEncoder(eval_spatial_size=eval_spatial_size, **cfg["encoder"])
    decoder = RTDETRTransformerv2(
        num_classes=cfg["num_classes"],
        eval_spatial_size=eval_spatial_size,
        **cfg["decoder"],
    )
    return RTDETR(backbone, encoder, decoder)


def load_checkpoint(model: nn.Module, checkpoint_path: Path) -> nn.Module:
    """Load MegaDetector weights into ``model`` strictly (EMA weights preferred).

    Args:
        model: Freshly built module with the upstream attribute names.
        checkpoint_path: ``.pth`` file as published on Zenodo.

    Returns:
        The same module, weights loaded.

    Raises:
        KeyError: The checkpoint has neither ``ema.module`` nor ``model``.
        RuntimeError: Strict load failed, i.e. the rewrite drifted from upstream names.
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "ema" in checkpoint:
        state = checkpoint["ema"]["module"]
    elif "model" in checkpoint:
        state = checkpoint["model"]
    else:
        raise KeyError(
            f"{checkpoint_path}: expected an 'ema.module' or 'model' state dict, "
            f"found keys {sorted(checkpoint)}"
        )
    model.load_state_dict(state, strict=True)
    return model


def build_deployed_model(model_key: str, checkpoint_path: Path, *, input_size: int = 640) -> RTDETR:
    """Build, load and deploy the model for a registry key.

    Args:
        model_key: ``rtdetr-c`` or ``rtdetr-e``.
        checkpoint_path: Verified checkpoint in the cache.
        input_size: Square export side. The encoder position embeddings and
            decoder anchors are precomputed for the config's eval size
            (640); non-640 exports rebuild both for the requested side.

    Returns:
        An eval-mode model with RepVgg branches fused, ready for ONNX export.
    """
    cfg = load_config(config_path(model_key))
    model = build_model(cfg)
    load_checkpoint(model, checkpoint_path)
    deployed = model.deploy()
    if input_size != cfg.get("eval_spatial_size", [640, 640])[0]:
        deployed.encoder.eval_spatial_size = [input_size, input_size]
        deployed.encoder._reset_parameters()
        deployed.decoder.eval_spatial_size = [input_size, input_size]
        anchors, valid_mask = deployed.decoder._generate_anchors()
        deployed.decoder.register_buffer("anchors", anchors)
        deployed.decoder.register_buffer("valid_mask", valid_mask)
    return deployed
