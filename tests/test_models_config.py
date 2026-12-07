"""Config integrity and module construction for the RT-DETR rewrite."""

from __future__ import annotations

from pathlib import Path

import pytest

from mdv6.models.rtdetr.build import build_model, config_path, load_config


def test_configs_exist_for_both_variants() -> None:
    for key, depth, hidden, layers in (
        ("rtdetr-c", 18, 256, 3),
        ("rtdetr-e", 101, 384, 6),
    ):
        cfg = load_config(config_path(key))
        assert cfg["backbone"]["depth"] == depth
        assert cfg["encoder"]["hidden_dim"] == hidden
        assert cfg["decoder"]["num_layers"] == layers
        assert cfg["num_classes"] == 3
        assert cfg["eval_spatial_size"] == [640, 640]
        assert cfg["backbone"]["pretrained"] is False


def test_c_variant_folds_into_the_expected_channels() -> None:
    cfg = load_config(config_path("rtdetr-c"))
    assert cfg["encoder"]["in_channels"] == [128, 256, 512]
    assert cfg["encoder"]["expansion"] == 0.5
    assert cfg["decoder"]["feat_channels"] == [256, 256, 256]
    assert cfg["backbone"]["freeze_norm"] is False


def test_e_variant_folds_into_the_expected_channels() -> None:
    cfg = load_config(config_path("rtdetr-e"))
    assert cfg["encoder"]["in_channels"] == [512, 1024, 2048]
    assert cfg["encoder"]["dim_feedforward"] == 2048
    assert cfg["decoder"]["feat_channels"] == [384, 384, 384]
    assert cfg["backbone"]["freeze_norm"] is True


def test_missing_section_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "broken.yml"
    path.write_text("backbone: {}\nencoder: {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="decoder"):
        load_config(path)


@pytest.mark.parametrize("model_key", ["rtdetr-c", "rtdetr-e"])
def test_model_forward_produces_the_raw_contract(model_key: str) -> None:
    torch = pytest.importorskip("torch")
    cfg = load_config(config_path(model_key))
    model = build_model(cfg).eval()
    with torch.no_grad():
        out = model(torch.zeros(1, 3, 640, 640))
    assert out["pred_logits"].shape == (1, 300, 3)
    assert out["pred_boxes"].shape == (1, 300, 4)
    assert float(out["pred_boxes"].min()) >= 0.0
    assert float(out["pred_boxes"].max()) <= 1.0


def test_pretrained_download_is_refused() -> None:
    from mdv6.models.rtdetr.backbone import PResNet

    with pytest.raises(ValueError, match="pretrained"):
        PResNet(depth=18, pretrained=True)
