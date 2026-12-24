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


def _runnable_graph() -> onnx.ModelProto:
    """Cast -> Transpose -> Conv -> GAP -> Flatten; runs under ORT."""
    weight = numpy_helper.from_array(
        np.random.default_rng(1).normal(size=(4, 3, 1, 1)).astype("float32"), "w"
    )
    graph = helper.make_graph(
        [
            helper.make_node("Cast", ["x"], ["xf"], to=TensorProto.FLOAT),
            helper.make_node("Transpose", ["xf"], ["xn"], perm=[0, 3, 1, 2]),
            helper.make_node("Conv", ["xn", "w"], ["y"], kernel_shape=[1, 1]),
            helper.make_node("GlobalAveragePool", ["y"], ["g"]),
            helper.make_node("Flatten", ["g"], ["out"], axis=1),
        ],
        "runnable",
        [helper.make_tensor_value_info("x", TensorProto.UINT8, [1, 320, 320, 3])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 4])],
        [weight],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])


def _calib_dir(tmp_path: Path) -> Path:
    from PIL import Image

    calib = tmp_path / "calib"
    calib.mkdir()
    Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8)).save(calib / "frame.jpg")
    return calib


def test_int8_failure_preserves_previous_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "src.onnx"
    onnx.save(_runnable_graph(), str(src))
    dest = tmp_path / "int8.onnx"
    dest.write_bytes(b"previous good artifact")

    def boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("injected rewrite failure")

    monkeypatch.setattr("mdv6.quant.yolov10._restore_fp32_biases", boom)
    with pytest.raises(RuntimeError, match="injected rewrite failure"):
        quantize_int8(
            src, dest, side=320, input_mode="uint8-nhwc", calib_dir=_calib_dir(tmp_path)
        )
    assert dest.read_bytes() == b"previous good artifact"
    assert not list(tmp_path.glob(".int8.onnx.*"))  # staging cleaned up


def test_int8_failure_creates_no_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "src.onnx"
    onnx.save(_runnable_graph(), str(src))
    dest = tmp_path / "int8.onnx"

    def boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("injected rewrite failure")

    monkeypatch.setattr("mdv6.quant.yolov10._restore_fp32_biases", boom)
    with pytest.raises(RuntimeError, match="injected rewrite failure"):
        quantize_int8(
            src, dest, side=320, input_mode="uint8-nhwc", calib_dir=_calib_dir(tmp_path)
        )
    assert not dest.exists()
    assert not list(tmp_path.glob(".int8.onnx.*"))


def test_int8_validation_failure_preserves_previous_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "src.onnx"
    onnx.save(_runnable_graph(), str(src))
    dest = tmp_path / "int8.onnx"
    dest.write_bytes(b"previous good artifact")

    def boom(_model: object) -> None:
        raise onnx.checker.ValidationError("injected validation failure")

    monkeypatch.setattr(onnx.checker, "check_model", boom)
    with pytest.raises(Exception, match="failed the checker"):
        quantize_int8(
            src, dest, side=320, input_mode="uint8-nhwc", calib_dir=_calib_dir(tmp_path)
        )
    assert dest.read_bytes() == b"previous good artifact"
    assert not list(tmp_path.glob(".int8.onnx.*"))


def test_fp16_conversion_preserves_model_metadata(tmp_path: Path) -> None:
    model = _conv_graph()
    for key, value in (
        ("mdv6.license", "AGPL-3.0 (weights); see NOTICE"),
        ("mdv6.checkpoint.sha256", "deadbeef" * 8),
        ("mdv6.preproc", "uint8=1,nhwc=1,denorm=1,simplify=0"),
    ):
        entry = model.metadata_props.add()
        entry.key, entry.value = key, value
    src = tmp_path / "src.onnx"
    onnx.save(model, str(src))
    converted = onnx.load(str(convert_to_fp16(src, tmp_path / "fp16.onnx")))
    props = {p.key: p.value for p in converted.metadata_props}
    assert props["mdv6.license"] == "AGPL-3.0 (weights); see NOTICE"
    assert props["mdv6.checkpoint.sha256"] == "deadbeef" * 8
    assert props["mdv6.preproc"] == "uint8=1,nhwc=1,denorm=1,simplify=0"


def test_variant_from_graph_renamed_and_unsupported(tmp_path: Path) -> None:
    from mdv6.cli import _yolov10_variant_from_graph

    renamed = tmp_path / "custom.onnx"  # not a section 6.1 filename
    onnx.save(_conv_graph(), str(renamed))
    assert _yolov10_variant_from_graph(renamed) == (320, "uint8-nhwc")

    graph = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["out"])],
        "nchw",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 448, 448])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 3, 448, 448])],
    )
    nchw = tmp_path / "nchw.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)]), str(nchw))
    assert _yolov10_variant_from_graph(nchw) == (448, "fp32-nchw")

    bad_graph = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["out"])],
        "bad",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 320, 320])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 320, 320])],
    )
    bad = tmp_path / "bad.onnx"
    onnx.save(helper.make_model(bad_graph, opset_imports=[helper.make_opsetid("", 18)]), str(bad))
    with pytest.raises(UsageError, match="unsupported input signature"):
        _yolov10_variant_from_graph(bad)
