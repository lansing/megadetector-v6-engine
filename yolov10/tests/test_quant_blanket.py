"""Blanket INT8 QDQ quantization tests (synthetic graphs, 1 calibration frame)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import pytest
from mdv6.errors import UsageError
from onnx import TensorProto, helper, numpy_helper
from PIL import Image

from mdv6_yolov10.quant import (
    QUANT_PROFILES,
    _select_targets,
    quantize_yolov10_int8,
)


def _weight(shape: tuple[int, ...], seed: int) -> onnx.TensorProto:
    return numpy_helper.from_array(
        np.random.default_rng(seed).normal(size=shape).astype("float32"),
        f"w{seed}",
    )


def _graph() -> onnx.ModelProto:
    """model.0 Conv (excluded) -> Conv -> Add -> MaxPool -> model.23 Conv (excluded)."""
    graph = helper.make_graph(
        [
            helper.make_node("Cast", ["x"], ["xf"], to=TensorProto.FLOAT),
            helper.make_node("Transpose", ["xf"], ["xn"], perm=[0, 3, 1, 2]),
            helper.make_node(
                "Conv", ["xn", "w1"], ["c1"], kernel_shape=[1, 1], name="model.0.conv"
            ),
            helper.make_node(
                "Conv", ["c1", "w2"], ["c2"], kernel_shape=[1, 1], name="model.2.conv"
            ),
            helper.make_node("Add", ["c1", "c2"], ["a1"], name="model.3.add"),
            helper.make_node(
                "MaxPool", ["a1"], ["p1"], kernel_shape=[2, 2], strides=[2, 2], name="model.1.pool"
            ),
            helper.make_node(
                "Conv", ["p1", "w3"], ["head"], kernel_shape=[1, 1], name="model.23.head"
            ),
            helper.make_node("GlobalAveragePool", ["head"], ["g"]),
            helper.make_node("Flatten", ["g"], ["out"], axis=1),
        ],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.UINT8, [1, 320, 320, 3])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 4])],
        [_weight((4, 3, 1, 1), 1), _weight((4, 4, 1, 1), 2), _weight((4, 4, 1, 1), 3)],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])


def _calib_dir(tmp_path: Path) -> Path:
    calib = tmp_path / "calib"
    calib.mkdir()
    Image.fromarray(np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)).save(
        calib / "frame.jpg"
    )
    return calib


def test_profiles_and_exclusions() -> None:
    model = _graph()
    assert [n.name for n in _select_targets(model, QUANT_PROFILES["conv"])] == ["model.2.conv"]
    assert {n.name for n in _select_targets(model, QUANT_PROFILES["blanket"])} == {
        "model.2.conv",
        "model.3.add",
        "model.1.pool",
    }


def test_blanket_wraps_and_excludes(tmp_path: Path) -> None:
    src = tmp_path / "src.onnx"
    onnx.save(_graph(), str(src))
    out = quantize_yolov10_int8(
        src,
        tmp_path / "int8.onnx",
        side=320,
        input_mode="uint8-nhwc",
        calib_dir=_calib_dir(tmp_path),
        max_images=1,
    )
    model = onnx.load(str(out), load_external_data=False)
    onnx.checker.check_model(model)
    # Conv: activation+output Q/DQ (2 Q, 2 DQ) + weight DQ (1 DQ);
    # Add: 2 inputs + output (3 Q, 3 DQ); MaxPool: input+output (2 Q, 2 DQ).
    assert sum(1 for n in model.graph.node if n.op_type == "QuantizeLinear") == 7
    assert sum(1 for n in model.graph.node if n.op_type == "DequantizeLinear") == 8
    wrapped = {
        n.name
        for n in model.graph.node
        if n.op_type in ("QuantizeLinear", "DequantizeLinear") and "model." in n.name
    }
    assert not any(name.startswith(("model.0", "model.23")) for name in wrapped)
    # Per-channel weight quantization: scale has one entry per output channel.
    weight_scale = next(t for t in model.graph.initializer if t.name == "w2__scale")
    assert list(weight_scale.dims) == [4]
    assert weight_scale.data_type == TensorProto.FLOAT
    session = pytest.importorskip("onnxruntime").InferenceSession(
        str(out), providers=["CPUExecutionProvider"]
    )
    result = session.run(None, {"x": np.zeros((1, 320, 320, 3), dtype=np.uint8)})[0]
    assert result.shape == (1, 4)
    assert np.all(np.isfinite(result))


def test_unknown_profile_rejected(tmp_path: Path) -> None:
    src = tmp_path / "src.onnx"
    onnx.save(_graph(), str(src))
    with pytest.raises(UsageError, match="unsupported quant profile"):
        quantize_yolov10_int8(
            src,
            tmp_path / "int8.onnx",
            side=320,
            input_mode="uint8-nhwc",
            calib_dir=_calib_dir(tmp_path),
            profile="everything",
        )
