"""YOLOv10-C FP32 export preset: registry pin, CLI gating, graph contract."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from mdv6.cli import build_parser
from mdv6.errors import UsageError, VerificationError
from mdv6.registry import get_spec
from mdv6_yolov10.exporter import yolov10_artifact_name
from mdv6_yolov10.merge import merge_onnx_models
from mdv6_yolov10.preprocess import InputPreprocessingWrapper
from mdv6_yolov10.validate import validate_yolov10_graph

SIDE = 320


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
        "yolov10-c_fp32_448_denorm_nhwc_uint8input.onnx"
    )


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


@pytest.mark.skipif(
    not Path.home().joinpath(".cache/mdv6/checkpoints/MDV6-yolov10-c.pt").is_file(),
    reason="verified yolov10-c checkpoint not in the mdv6 cache",
)
def test_end_to_end_export_320(tmp_path: Path) -> None:
    """Real export, only when the checkpoint and AGPL extra are present."""
    pytest.importorskip("ultralytics")
    from mdv6 import paths
    from mdv6_yolov10 import export_yolov10_c

    output = tmp_path / "yolov10-c_fp32_320_denorm_nhwc_uint8input.onnx"
    export_yolov10_c(paths.checkpoints_dir() / "MDV6-yolov10-c.pt", output, side=320)
    model = onnx.load(str(output), load_external_data=False)
    summary = validate_yolov10_graph(model, side=320)
    assert summary["node_count"] == 312
    assert summary["initializer_count"] == 191
    meta = {prop.key: prop.value for prop in model.metadata_props}
    assert meta["mdv6.checkpoint.sha256"].startswith("21ee78a2")
    assert meta["mdv6.max_det"] == "300"
    assert meta["names"] == "{0: 'animal', 1: 'person', 2: 'vehicle'}"
