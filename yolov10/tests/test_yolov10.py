"""YOLOv10-C FP32 export preset: registry pin, CLI gating, graph contract."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import pytest
from mdv6 import paths
from mdv6.cli import build_parser
from mdv6.errors import UsageError, VerificationError
from mdv6.registry import get_spec
from onnx import TensorProto, helper, numpy_helper

from mdv6_yolov10.exporter import export_yolov10_c, yolov10_artifact_name
from mdv6_yolov10.merge import merge_onnx_models
from mdv6_yolov10.preprocess import InputPreprocessingWrapper
from mdv6_yolov10.validate import validate_yolov10_graph

SIDE = 320


def _cached_checkpoint() -> Path:
    return paths.checkpoints_dir() / "MDV6-yolov10-c.pt"


def _needs_checkpoint() -> pytest.MarkDecorator:
    return pytest.mark.skipif(
        not _cached_checkpoint().is_file(),
        reason="verified yolov10-c checkpoint not in the mdv6 cache",
    )


def _tiny_graph(side: int = SIDE, *, dtype: int = TensorProto.UINT8) -> onnx.ModelProto:
    """Minimal uint8 NHWC -> float32 [1,300,6] graph with one raw initializer."""
    weight = numpy_helper.from_array(np.zeros((4,), dtype="float32"), "w")
    graph = helper.make_graph(
        [
            helper.make_node("Cast", ["x"], ["xf"], to=TensorProto.FLOAT),
            helper.make_node("Transpose", ["xf"], ["xn"], perm=[0, 3, 1, 2]),
            helper.make_node("Div", ["xn", "w"], ["y"]),
        ],
        "tiny",
        [helper.make_tensor_value_info("x", dtype, [1, side, side, 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 300, 6])],
        [weight],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])


def test_registry_pin_is_verified_and_agpl() -> None:
    spec = get_spec("yolov10-c")
    assert spec.family == "yolov10"
    assert spec.filename == "MDV6-yolov10-c.pt"
    assert spec.sha256 == ("21ee78a2d4887128e2a4920937d3295b493f44d788d13e1a635378c16dd74ef7")
    assert spec.md5 == "1ecc38fbe462320ea33bf3c57e9e1561"
    assert spec.size_bytes == 5_752_051
    assert spec.licence == "AGPL-3.0"
    assert spec.implemented is True
    assert spec.sides == (320, 448, 640)


def test_artifact_name_carries_side_and_preset() -> None:
    assert yolov10_artifact_name("yolov10-c", 448) == (
        "mdv6-yolov10-c_fp32_uint8-nhwc_det_448.onnx"
    )
    assert yolov10_artifact_name("yolov10-c", 320, input_mode="fp32-nchw") == (
        "mdv6-yolov10-c_fp32_fp32-nchw_det_320.onnx"
    )


def test_validate_accepts_fp32_nchw_graph() -> None:
    model = _tiny_graph(dtype=TensorProto.FLOAT)
    model.graph.input[0].type.tensor_type.shape.dim[1].dim_value = 3
    model.graph.input[0].type.tensor_type.shape.dim[3].dim_value = SIDE
    summary = validate_yolov10_graph(model, side=SIDE, input_mode="fp32-nchw")
    assert summary["input"]["shape"] == [1, 3, SIDE, SIDE]
    assert summary["input"]["mode"] == "fp32-nchw"


def test_validate_rejects_nchw_graph_as_uint8_nhwc() -> None:
    with pytest.raises(VerificationError, match="dtype"):
        validate_yolov10_graph(_tiny_graph(dtype=TensorProto.FLOAT), side=SIDE)


def test_cli_export_requires_side() -> None:
    args = build_parser().parse_args(["export", "--model", "yolov10-c", "--precision", "fp32"])
    with pytest.raises(UsageError, match="requires --side"):
        args.handler(args)


def test_cli_export_rejects_fp16_before_loading_torch() -> None:
    args = build_parser().parse_args(
        ["export", "--model", "yolov10-c", "--precision", "fp16", "--side", "320"]
    )
    with pytest.raises(UsageError, match="fp32 only"):
        args.handler(args)


def test_cli_export_rejects_unsupported_side_at_parse_time() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(
            ["export", "--model", "yolov10-c", "--precision", "fp32", "--side", "512"]
        )


def test_importing_cli_pulls_no_torch_or_ultralytics() -> None:
    code = (
        "import sys; import mdv6.cli; "
        "assert 'torch' not in sys.modules, 'torch imported'; "
        "assert 'ultralytics' not in sys.modules, 'ultralytics imported'"
    )
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)


def test_validate_accepts_preset_graph() -> None:
    summary = validate_yolov10_graph(_tiny_graph(), side=SIDE)
    assert summary["input"]["shape"] == [1, SIDE, SIDE, 3]
    assert summary["output"]["shape"] == [1, 300, 6]
    assert summary["opset"] == 18


def test_validate_rejects_wrong_input_dtype() -> None:
    with pytest.raises(VerificationError, match="dtype"):
        validate_yolov10_graph(_tiny_graph(dtype=TensorProto.FLOAT), side=SIDE)


def test_validate_rejects_dynamic_dimensions() -> None:
    model = _tiny_graph()
    dim = model.graph.input[0].type.tensor_type.shape.dim[1]
    dim.ClearField("dim_value")
    dim.dim_param = "H"
    with pytest.raises(VerificationError, match="shape"):
        validate_yolov10_graph(model, side=SIDE)


def test_validate_rejects_non_raw_initializer() -> None:
    model = _tiny_graph()
    model.graph.initializer[0].ClearField("raw_data")
    model.graph.initializer[0].float_data.extend([0.0, 0.0, 0.0, 0.0])
    with pytest.raises(VerificationError, match="raw_data"):
        validate_yolov10_graph(model, side=SIDE)


def test_validate_rejects_external_data() -> None:
    model = _tiny_graph()
    model.graph.initializer[0].data_location = TensorProto.EXTERNAL
    with pytest.raises(VerificationError, match="external data"):
        validate_yolov10_graph(model, side=SIDE)


def test_validate_rejects_wrong_side() -> None:
    with pytest.raises(VerificationError, match="shape"):
        validate_yolov10_graph(_tiny_graph(320), side=640)


def test_preprocessing_wrapper() -> None:
    import torch

    wrapper = InputPreprocessingWrapper(allow_uint8=True, allow_nhwc=True, allow_denormalized=True)
    dummy = wrapper.make_dummy_input((1, 3, 4, 5))
    assert tuple(dummy.shape) == (1, 4, 5, 3)
    assert dummy.dtype == torch.uint8
    out = wrapper(torch.full((1, 4, 5, 3), 255, dtype=torch.uint8))
    assert tuple(out.shape) == (1, 3, 4, 5)
    assert out.dtype == torch.float32
    assert float(out.max()) == pytest.approx(1.0)


def test_merge_preserves_prefixes(tmp_path: Path) -> None:
    first = helper.make_model(
        helper.make_graph(
            [helper.make_node("Cast", ["x"], ["xf"], to=TensorProto.FLOAT, name="Cast")],
            "pre",
            [helper.make_tensor_value_info("x", TensorProto.UINT8, [1, 2, 2, 3])],
            [helper.make_tensor_value_info("xf", TensorProto.FLOAT, [1, 2, 2, 3])],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )
    second = helper.make_model(
        helper.make_graph(
            [helper.make_node("Identity", ["xf"], ["y"], name="Identity")],
            "det",
            [helper.make_tensor_value_info("xf", TensorProto.FLOAT, [1, 2, 2, 3])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 2, 3])],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )
    first_path = tmp_path / "pre.onnx"
    second_path = tmp_path / "det.onnx"
    onnx.save(first, str(first_path))
    onnx.save(second, str(second_path))
    merged = merge_onnx_models(first_path, second_path, prefix1="Preprocessor", prefix2="YOLO")
    # onnx.compose concatenates the prefix with the (plain) node name; the
    # qualified artifacts show "Preprocessor/Cast" because Ultralytics node
    # names already carry the leading slash. What matters is order + prefix.
    assert [node.op_type for node in merged.graph.node] == ["Cast", "Identity"]
    assert all(
        node.name.startswith("Preprocessor") or node.name.startswith("YOLO")
        for node in merged.graph.node
    )
    assert merged.graph.input[0].name.startswith("Preprocessor")


@_needs_checkpoint()
@pytest.mark.acceptance
def test_end_to_end_export_320(tmp_path: Path) -> None:
    """Real export, only when the checkpoint and AGPL extra are present."""
    pytest.importorskip("ultralytics")
    spec = get_spec("yolov10-c")
    output = tmp_path / "mdv6-yolov10-c_fp32_uint8-nhwc_det_320.onnx"
    export_yolov10_c(
        _cached_checkpoint(),
        output,
        side=320,
        expected_sha256=spec.sha256,
        expected_size=spec.size_bytes,
    )
    model = onnx.load(str(output), load_external_data=False)
    summary = validate_yolov10_graph(model, side=320)
    assert summary["node_count"] == 312
    assert summary["initializer_count"] == 191
    meta = {prop.key: prop.value for prop in model.metadata_props}
    assert meta["mdv6.checkpoint.sha256"].startswith("21ee78a2")
    assert meta["mdv6.max_det"] == "300"
    assert meta["names"] == "{0: 'animal', 1: 'person', 2: 'vehicle'}"
    assert (tmp_path / (output.stem + ".contract.json")).is_file()


def _stub_ultralytics(monkeypatch: pytest.MonkeyPatch, calls: list[object]) -> None:
    """Install a fake ultralytics module whose YOLO records construction."""
    import types

    fake = types.ModuleType("ultralytics")

    class _FakeYOLO:
        def __init__(self, *args: object, **kwargs: object) -> None:
            calls.append(args)

    fake.YOLO = _FakeYOLO  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ultralytics", fake)


def test_unverified_checkpoint_never_reaches_the_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[object] = []
    _stub_ultralytics(monkeypatch, calls)
    spec = get_spec("yolov10-c")
    bad = tmp_path / "MDV6-yolov10-c.pt"
    bad.write_bytes(b"x" * spec.size_bytes)  # right size, wrong bytes
    with pytest.raises(VerificationError, match="sha256"):
        export_yolov10_c(
            bad,
            tmp_path / "out.onnx",
            side=320,
            expected_sha256=spec.sha256,
            expected_size=spec.size_bytes,
        )
    assert calls == []
    assert not (tmp_path / "out.onnx").exists()


def test_truncated_checkpoint_is_rejected_before_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[object] = []
    _stub_ultralytics(monkeypatch, calls)
    spec = get_spec("yolov10-c")
    bad = tmp_path / "MDV6-yolov10-c.pt"
    bad.write_bytes(b"ab")
    with pytest.raises(VerificationError, match="size"):
        export_yolov10_c(
            bad,
            tmp_path / "out.onnx",
            side=320,
            expected_sha256=spec.sha256,
            expected_size=spec.size_bytes,
        )
    assert calls == []


@_needs_checkpoint()
@pytest.mark.acceptance
def test_failed_validation_preserves_existing_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A validator failure must not replace a good ONNX/sidecar pair."""
    pytest.importorskip("ultralytics")
    import mdv6_yolov10.validate as validate_module

    spec = get_spec("yolov10-c")
    output = tmp_path / "mdv6-yolov10-c_fp32_uint8-nhwc_det_320.onnx"
    output.write_bytes(b"previous good onnx")
    sidecar = output.with_name(output.stem + ".contract.json")
    sidecar.write_text('{"previous": true}', encoding="utf-8")

    def _boom(*args: object, **kwargs: object) -> object:
        raise VerificationError("injected validation failure")

    monkeypatch.setattr(validate_module, "validate_yolov10_graph", _boom)
    with pytest.raises(VerificationError, match="injected"):
        export_yolov10_c(
            _cached_checkpoint(),
            output,
            side=320,
            expected_sha256=spec.sha256,
            expected_size=spec.size_bytes,
        )
    assert output.read_bytes() == b"previous good onnx"
    assert sidecar.read_text(encoding="utf-8") == '{"previous": true}'
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([output.name, sidecar.name])


@_needs_checkpoint()
@pytest.mark.acceptance
def test_failed_simplification_is_an_export_failure(tmp_path: Path) -> None:
    pytest.importorskip("ultralytics")
    import onnxslim

    original = onnxslim.slim
    onnxslim.slim = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
    try:
        spec = get_spec("yolov10-c")
        with pytest.raises(VerificationError, match="simplification failed"):
            export_yolov10_c(
                _cached_checkpoint(),
                tmp_path / "out.onnx",
                side=320,
                expected_sha256=spec.sha256,
                expected_size=spec.size_bytes,
            )
        assert not (tmp_path / "out.onnx").exists()
    finally:
        onnxslim.slim = original


@_needs_checkpoint()
@pytest.mark.acceptance
def test_export_does_not_write_next_to_the_checkpoint(tmp_path: Path) -> None:
    """The checkpoint directory stays untouched, even read-only."""
    pytest.importorskip("ultralytics")
    cache = tmp_path / "cache"
    cache.mkdir()
    checkpoint = cache / "MDV6-yolov10-c.pt"
    shutil.copyfile(_cached_checkpoint(), checkpoint)
    sentinel = cache / "MDV6-yolov10-c.onnx"
    sentinel.write_bytes(b"sentinel")
    cache.chmod(0o555)
    try:
        spec = get_spec("yolov10-c")
        export_yolov10_c(
            checkpoint,
            tmp_path / "out.onnx",
            side=320,
            expected_sha256=spec.sha256,
            expected_size=spec.size_bytes,
        )
    finally:
        cache.chmod(0o755)
    assert sentinel.read_bytes() == b"sentinel"
    assert sorted(p.name for p in cache.iterdir()) == sorted([checkpoint.name, sentinel.name])


def test_canonicalise_preproc_flags_follow_preset() -> None:
    # _canonicalise reads ultralytics.__version__; the CI yolov10 job
    # installs ultralytics --no-deps, so its cv2 dependency is absent.
    pytest.importorskip("ultralytics")
    from mdv6_yolov10.exporter import _canonicalise

    def props_for(input_mode: str) -> dict[str, str]:
        model = onnx.helper.make_model(
            onnx.helper.make_graph([], "g", [], [], []),
            opset_imports=[onnx.helper.make_opsetid("", 18)],
        )
        _canonicalise(
            model,
            "MDV6-yolov10-c.pt",
            "ab" * 32,
            320,
            300,
            False,
            input_mode=input_mode,
        )
        return {p.key: p.value for p in model.metadata_props}

    assert props_for("uint8-nhwc")["mdv6.preproc"] == ("uint8=1,nhwc=1,denorm=1,simplify=0")
    assert props_for("fp32-nchw")["mdv6.preproc"] == ("uint8=0,nhwc=0,denorm=0,simplify=0")
