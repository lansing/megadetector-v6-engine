"""YOLOv10 fp16/INT8 quantization tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from mdv6.errors import UsageError
from mdv6.quant.yolov10 import convert_to_fp16, quantize_int8, quantized_name


def _conv_graph(side: int = 320) -> onnx.ModelProto:
    """uint8 NHWC -> Conv -> float32 [1,300,6] graph with a real weight."""
    weight = numpy_helper.from_array(
        np.random.default_rng(0).normal(size=(300, 3, 1, 1)).astype("float32"), "w"
    )
    graph = helper.make_graph(
        [
            helper.make_node("Cast", ["x"], ["xf"], to=TensorProto.FLOAT),
            helper.make_node("Transpose", ["xf"], ["xn"], perm=[0, 3, 1, 2]),
            helper.make_node("Conv", ["xn", "w"], ["y"], kernel_shape=[1, 1]),
            helper.make_node("Reshape", ["y", "shape"], ["out"]),
        ],
        "conv",
        [
            helper.make_tensor_value_info("x", TensorProto.UINT8, [1, side, side, 3]),
            helper.make_tensor_value_info("shape", TensorProto.INT64, [2]),
        ],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 300, 6])],
        [
            weight,
            numpy_helper.from_array(np.array([1, 300 * 6], dtype="int64"), "shape"),
        ],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])


def test_fp16_conversion_preserves_io_and_checker(tmp_path: Path) -> None:
    src = tmp_path / "src.onnx"
    onnx.save(_conv_graph(), str(src))
    out = convert_to_fp16(src, tmp_path / "fp16.onnx")
    model = onnx.load(str(out), load_external_data=False)
    onnx.checker.check_model(model)
    assert model.graph.input[0].type.tensor_type.elem_type == TensorProto.UINT8
    assert model.graph.output[0].type.tensor_type.elem_type == TensorProto.FLOAT
    assert any(t.data_type == TensorProto.FLOAT16 for t in model.graph.initializer)


def test_quantized_name_replaces_precision_marker() -> None:
    assert quantized_name(Path("mdv6-yolov10-c_fp32_uint8-nhwc_det_320.onnx"), "fp16").name == (
        "mdv6-yolov10-c_fp16_uint8-nhwc_det_320.onnx"
    )
    with pytest.raises(UsageError, match="pass -o explicitly"):
        quantized_name(Path("legacy.onnx"), "fp16")


def test_int8_requires_calibration_images(tmp_path: Path) -> None:
    src = tmp_path / "src.onnx"
    onnx.save(_conv_graph(), str(src))
    with pytest.raises(UsageError, match="no calibration images"):
        quantize_int8(src, tmp_path / "int8.onnx", side=320, input_mode="uint8-nhwc",
                      calib_dir=tmp_path / "empty")
