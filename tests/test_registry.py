"""Registry invariants: pins, placeholders, and lookup errors."""

from __future__ import annotations

import re

import pytest

from mdv6.errors import NotImplementedYet, UnknownModelError
from mdv6.registry import REGISTRY, get_spec, model_keys, require_implemented

HEX64 = re.compile(r"^[0-9a-f]{64}$")


def test_expected_models_are_registered() -> None:
    assert model_keys() == ["rtdetr-c", "rtdetr-e", "yolov9-c", "yolov10-c", "yolov10-e"]


def test_rtdetr_variants_are_implemented_and_pinned() -> None:
    for key in ("rtdetr-c", "rtdetr-e"):
        spec = get_spec(key)
        assert spec.implemented is True
        assert HEX64.match(spec.sha256), key
        assert spec.size_bytes > 100_000_000
        assert spec.family == "rtdetr"
        assert spec.licence == "Apache-2.0"


def test_checkpoint_urls_are_zenodo_and_carry_the_filename() -> None:
    for key, spec in REGISTRY.items():
        assert spec.url.startswith("https://zenodo.org/records/15398270/files/")
        assert spec.filename in spec.url
        assert spec.url.endswith("?download=1"), key


def test_placeholders_are_marked_not_implemented() -> None:
    spec = get_spec("yolov9-c")
    assert spec.implemented is False
    assert spec.blocked_by


def test_yolov10_c_is_implemented_with_a_verified_pin() -> None:
    # implemented=True enables fetch + the fp32 export preset only; the
    # quantize/build/format adapters stay gated in the CLI (see docs/yolov10.md).
    spec = get_spec("yolov10-c")
    assert spec.implemented is True
    assert spec.sha256
    assert spec.licence == "AGPL-3.0"
    assert spec.sides == (320, 448, 640)


def test_get_spec_unknown_lists_choices() -> None:
    with pytest.raises(UnknownModelError) as excinfo:
        get_spec("rtdetr-x")
    assert "rtdetr-x" in str(excinfo.value)
    assert "rtdetr-c" in str(excinfo.value)


def test_require_implemented_passes_for_rtdetr() -> None:
    require_implemented(get_spec("rtdetr-c"))


def test_require_implemented_rejects_placeholder() -> None:
    with pytest.raises(NotImplementedYet, match="registered but not implemented"):
        require_implemented(get_spec("yolov9-c"))


def test_sizes_are_in_mib() -> None:
    assert 300 < get_spec("rtdetr-c").size_mib < 320
    assert 1160 < get_spec("rtdetr-e").size_mib < 1180
