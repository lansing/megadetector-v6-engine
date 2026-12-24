"""Format-stage tests: det parity, v9 goldens, family identification and gates."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from onnx import TensorProto, helper

from mdv6 import paths
from mdv6.errors import NotImplementedYet, UsageError
from mdv6.format.check import check_format
from mdv6.format.converters import DetToV9Converter, export_converter, looks_formatted
from mdv6.format.families import identify_family
from mdv6.format.input import InputTransform, prepend
from mdv6.format.pipeline import default_output, format_graph

FIXTURES = Path(__file__).resolve().parent / "fixtures"
ARTIFACTS = paths.artifacts_root()
C_RAW = ARTIFACTS / "rtdetr-c_h_c_int8_raw.onnx"
C_DET = ARTIFACTS / "rtdetr-c_h_c_int8_det.onnx"
C_V9 = ARTIFACTS / "rtdetr-c_h_c_int8_v9.onnx"


def synthetic_inputs() -> dict[str, np.ndarray]:
    """The deterministic inputs used when freezing the det reference fixture."""
    rng = np.random.default_rng(1234)
    return {
        "zeros": np.zeros((1, 3, 640, 640), dtype=np.float32),
        "half": np.full((1, 3, 640, 640), 0.5, dtype=np.float32),
        "random": rng.random((1, 3, 640, 640), dtype=np.float32),
    }


def passthrough_graph(dtype: int, shape: list[int]) -> onnx.ModelProto:
    """A one-node graph that copies its input, for testing the preprocessor alone."""
    graph = helper.make_graph(
        [helper.make_node("Identity", ["images"], ["out"], name="copy")],
        "passthrough",
        [helper.make_tensor_value_info("images", dtype, shape)],
        [helper.make_tensor_value_info("out", dtype, shape)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    return model


def tiny_raw_graph() -> onnx.ModelProto:
    """A minimal two-output graph with the RT-DETR signature, for identification tests."""
    graph = helper.make_graph(
        [
            helper.make_node("Identity", ["images"], ["pred_logits"], name="to_logits"),
            helper.make_node("Identity", ["images"], ["pred_boxes"], name="to_boxes"),
        ],
        "raw",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 640, 640])],
        [
            helper.make_tensor_value_info("pred_logits", TensorProto.FLOAT, [1, 300, 3]),
            helper.make_tensor_value_info("pred_boxes", TensorProto.FLOAT, [1, 300, 4]),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    return model


# --- v9 contract ------------------------------------------------------------


def test_v9_converter_matches_the_legacy_golden() -> None:
    golden = json.loads((FIXTURES / "v9_golden.json").read_text())
    det = torch.tensor(golden["det"], dtype=torch.float32)
    expected = torch.tensor(golden["v9"], dtype=torch.float32)
    with torch.no_grad():
        actual = DetToV9Converter()(det[None])
    assert actual.shape == (1, 7, 5)
    assert torch.equal(actual[0], expected)


def test_v9_class_scores_are_zero_except_the_winner() -> None:
    det = torch.tensor(
        [[10.0, 20.0, 30.0, 40.0, 0.9, 2.0], [0.0, 0.0, 10.0, 10.0, 0.4, 0.0]],
        dtype=torch.float32,
    )[None]
    with torch.no_grad():
        out = DetToV9Converter()(det)
    assert out.shape == (1, 7, 2)
    assert out[0, 0, 0].item() == pytest.approx(20.0)
    assert out[0, 1, 0].item() == pytest.approx(30.0)
    assert out[0, 2, 0].item() == pytest.approx(20.0)
    assert out[0, 3, 0].item() == pytest.approx(20.0)
    assert out[0, 4:, 0].tolist() == pytest.approx([0.0, 0.0, 0.9])
    assert out[0, 4:, 1].tolist() == pytest.approx([0.4, 0.0, 0.0])


def test_v9_converter_clamps_out_of_range_class_ids() -> None:
    row = torch.tensor([[1.0, 2.0, 3.0, 4.0, 0.5, 7.0]], dtype=torch.float32)[None]
    with torch.no_grad():
        out = DetToV9Converter()(row)
    assert out[0, 6, 0].item() == pytest.approx(0.5)


def test_v9_converter_only_supports_three_classes() -> None:
    with pytest.raises(NotImplementedError, match="3 classes"):
        DetToV9Converter(num_classes=4)


def test_fp16_converter_export_is_typed(tmp_path: Path) -> None:
    path = tmp_path / "det_fp16.onnx"
    export_converter(path, "det", "float16")
    model = onnx.load(str(path))
    assert model.graph.output[0].type.tensor_type.elem_type == TensorProto.FLOAT16
    assert all(init.data_type == TensorProto.FLOAT16 for init in model.graph.initializer)


# --- family identification --------------------------------------------------


def test_rtdetr_signature_is_identified() -> None:
    assert identify_family(tiny_raw_graph()) == "rtdetr"


@pytest.mark.parametrize("side", [320, 448])
def test_rtdetr_signature_identified_at_other_sides(side: int) -> None:
    model = tiny_raw_graph()
    model.graph.input[0].type.tensor_type.shape.dim[2].dim_value = side
    model.graph.input[0].type.tensor_type.shape.dim[3].dim_value = side
    assert identify_family(model) == "rtdetr"


@pytest.mark.parametrize("dims", [[1, 3, 320], [1, 3, 320, 320, 1], [1, 320, 320], [320, 320]])
def test_rtdetr_signature_rejects_wrong_rank(dims: list[int]) -> None:
    model = tiny_raw_graph()
    input_info = model.graph.input[0]
    del input_info.type.tensor_type.shape.dim[:]
    for value in dims:
        input_info.type.tensor_type.shape.dim.add().dim_value = value
    with pytest.raises(UsageError, match="unrecognised graph family"):
        identify_family(model)


def test_rtdetr_signature_rejects_unsupported_side() -> None:
    model = tiny_raw_graph()
    model.graph.input[0].type.tensor_type.shape.dim[2].dim_value = 224
    model.graph.input[0].type.tensor_type.shape.dim[3].dim_value = 224
    with pytest.raises(UsageError, match="unrecognised graph family"):
        identify_family(model)


def test_det_converter_scales_boxes_by_input_size(tmp_path: Path) -> None:
    """The det converter must rescale normalized boxes by the export side."""
    logits = np.zeros((1, 300, 3), dtype=np.float32)
    logits[:, :, 1] = 10.0
    boxes = np.zeros((1, 300, 4), dtype=np.float32)
    boxes[0, 0] = [0.5, 0.5, 0.25, 0.25]
    for side, expected in (
        (320, [120.0, 120.0, 200.0, 200.0]),
        (640, [240.0, 240.0, 400.0, 400.0]),
    ):
        export_converter(tmp_path / f"det_{side}.onnx", "det", "float32", input_size=side)
        session = ort.InferenceSession(
            str(tmp_path / f"det_{side}.onnx"), providers=["CPUExecutionProvider"]
        )
        result = session.run(None, {"pred_logits": logits, "pred_boxes": boxes})[0]
        np.testing.assert_allclose(result[0, 0, :4], expected)


def test_formatted_graph_is_rejected() -> None:
    model = tiny_raw_graph()
    del model.graph.output[:]
    model.graph.output.append(helper.make_tensor_value_info("det", TensorProto.FLOAT, [1, 300, 6]))
    assert looks_formatted(model) == "det"
    with pytest.raises(UsageError, match="already formatted"):
        identify_family(model)


def test_unknown_signature_fails_closed() -> None:
    model = tiny_raw_graph()
    del model.graph.output[:]
    model.graph.output.append(
        helper.make_tensor_value_info("something", TensorProto.FLOAT, [1, 10])
    )
    with pytest.raises(UsageError, match="unrecognised graph family"):
        identify_family(model)


def test_explicit_family_mismatch_is_rejected() -> None:
    with pytest.raises(UsageError, match="does not match"):
        identify_family(tiny_raw_graph(), "yolov9")


def test_explicit_yolo_family_is_not_implemented() -> None:
    model = tiny_raw_graph()
    del model.graph.output[:]
    model.graph.output.append(helper.make_tensor_value_info("raw", TensorProto.FLOAT, [1, 10]))
    with pytest.raises(NotImplementedYet, match="YOLOv9 graph formatting"):
        identify_family(model, "yolov9")


def test_already_formatted_input_is_rejected_by_pipeline(tmp_path: Path) -> None:
    model = tiny_raw_graph()
    del model.graph.output[:]
    model.graph.output.append(helper.make_tensor_value_info("det", TensorProto.FLOAT, [1, 300, 6]))
    path = tmp_path / "formatted.onnx"
    onnx.save(model, str(path))
    with pytest.raises(UsageError, match="already formatted"):
        format_graph(path, "det")


# --- real-artifact gates (local only) --------------------------------------


def require(path: Path) -> None:
    if not path.exists():
        pytest.skip(f"artifact not built: {path}")


@pytest.mark.parametrize(
    ("model_key", "raw_name", "det_nodes", "v9_nodes"),
    [
        ("rtdetr-c", C_RAW, 984, 1030),
        ("rtdetr-e", ARTIFACTS / "rtdetr-e_h_c_int8_raw.onnx", 2154, 2200),
    ],
)
def test_formatted_graphs_pass_the_gate(
    model_key: str, raw_name: Path, det_nodes: int, v9_nodes: int, tmp_path: Path
) -> None:
    require(raw_name)
    model = onnx.load(str(raw_name))
    q = sum(1 for node in model.graph.node if node.op_type == "QuantizeLinear")
    dq = sum(1 for node in model.graph.node if node.op_type == "DequantizeLinear")
    det = format_graph(raw_name, "det", output=tmp_path / f"{model_key}_det.onnx")
    assert det.nodes == det_nodes
    assert (
        check_format(
            onnx.load(str(det.output)),
            format_name="det",
            dtype="float32",
            model_key=model_key,
            quantized=True,
            q_before=q,
            dq_before=dq,
        )
        == []
    )
    v9 = format_graph(raw_name, "v9", output=tmp_path / f"{model_key}_v9.onnx")
    assert v9.nodes == v9_nodes
    assert (
        check_format(
            onnx.load(str(v9.output)),
            format_name="v9",
            dtype="float32",
            model_key=model_key,
            quantized=True,
            q_before=q,
            dq_before=dq,
        )
        == []
    )


def test_det_output_matches_the_frozen_reference() -> None:
    require(C_DET)
    reference = np.load(FIXTURES / "rtdetr-c_det_reference.npz")
    session = ort.InferenceSession(str(C_DET), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    for label, array in synthetic_inputs().items():
        det = session.run(None, {input_name: array})[0][0]
        assert np.array_equal(det, reference[label]), label


def test_quantized_format_keeps_qdq_and_converter_float() -> None:
    require(C_DET)
    model = onnx.load(str(C_DET))
    assert sum(1 for node in model.graph.node if node.op_type == "QuantizeLinear") == 61
    assert sum(1 for node in model.graph.node if node.op_type == "DequantizeLinear") == 118
    converter_qdq = [
        node.name
        for node in model.graph.node
        if node.op_type in {"QuantizeLinear", "DequantizeLinear"}
        and node.name.startswith("OutputConverter")
    ]
    assert converter_qdq == []


def test_format_sidecar_records_family_and_hashes() -> None:
    require(C_DET)
    payload = json.loads(C_DET.with_name(C_DET.name + ".json").read_text())
    assert payload["format"] == "mdv6-format/2"
    assert payload["graph_input"]["dtype"] == "float32"
    assert payload["input_transform"]["uint8"] is False
    assert payload["family"] == "rtdetr"
    assert payload["output_format"] == "det"
    assert payload["output"]["sha256"]
    assert payload["input"]["sha256"]


def test_format_gate_rejects_a_missing_output() -> None:
    problems = check_format(tiny_raw_graph(), format_name="det", dtype="float32", model_key=None)
    assert any("outputs" in problem for problem in problems)


def test_format_gate_rejects_wrong_shape() -> None:
    model = onnx.load(str(C_DET)) if C_DET.exists() else None
    if model is None:
        pytest.skip("det artifact not built")
    model.graph.output[0].type.tensor_type.shape.dim[1].dim_value = 7
    problems = check_format(model, format_name="det", dtype="float32")
    assert any("shape" in problem for problem in problems)


def test_fp16_build_always_formats_the_requested_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: fp16 + v9 without input wrapping used to build from the raw
    two-output base and land on the same engine path as det."""
    import mdv6.build as build_module
    from mdv6.trt.build import EngineBuild

    captured: dict[str, Path] = {}

    def fake_build_engine(onnx_path: Path, **kwargs: object) -> EngineBuild:
        output = Path(str(kwargs["output"]))
        captured["onnx"] = onnx_path
        captured["output"] = output
        return EngineBuild(
            engine=output,
            sidecar=Path("sidecar.json"),
            layers=Path("layers.json"),
            log=Path("build.log"),
            sha256="0" * 64,
            size_bytes=1,
            trt_version="test",
            gpu_name="test",
            sm=0,
            workspace_mib=2048,
            build_seconds=None,
            wall_seconds=0.0,
        )

    monkeypatch.setattr(build_module, "_ensure_checkpoint", lambda spec, say: Path("ck.pt"))
    monkeypatch.setattr(
        build_module, "_ensure_fp16", lambda spec, artifacts, force, say: (Path("base.onnx"), True)
    )
    monkeypatch.setattr(
        build_module,
        "_ensure_formatted_fp16",
        lambda spec, base, artifacts, format_name, transform, force, say: (
            Path(f"{spec.key}_fp16_{format_name}.onnx"),
            True,
        ),
    )
    monkeypatch.setattr(build_module, "build_engine", fake_build_engine)

    result = build_module.build_model("rtdetr-c", precision="fp16", format_name="v9", profile=False)
    assert captured["onnx"].name == "rtdetr-c_fp16_v9.onnx"
    assert captured["output"].name == "rtdetr-c_fp16_v9.trt"
    assert "format" in result.steps_built


# --- input preprocessing ----------------------------------------------------


def test_input_transform_suffix_shape_and_nodes() -> None:
    both = InputTransform(uint8=True, nhwc=True)
    assert both.enabled
    assert both.suffix == "_uint8_nhwc"
    assert both.input_dtype("float32") == "uint8"
    assert both.input_shape([1, 3, 640, 640]) == [1, 640, 640, 3]
    assert both.node_names() == (
        "PreprocessorCast",
        "PreprocessorTranspose",
        "PreprocessorNormalized",
    )
    assert both.node_count() == 3
    assert InputTransform(nhwc=True).node_names() == ("PreprocessorTranspose",)
    assert InputTransform().suffix == ""


def test_uint8_implies_denormalisation() -> None:
    assert InputTransform(uint8=True).normalise is True
    assert InputTransform(nhwc=True).normalise is False


def test_prepend_wraps_the_input_and_rewires_consumers() -> None:
    wrapped = prepend(
        tiny_raw_graph(), InputTransform(uint8=True, nhwc=True), compute_dtype="float32"
    )
    value = wrapped.graph.input[0]
    assert value.type.tensor_type.elem_type == TensorProto.UINT8
    assert [dim.dim_value for dim in value.type.tensor_type.shape.dim] == [1, 640, 640, 3]
    names = [node.name for node in wrapped.graph.node[:3]]
    assert names == ["PreprocessorCast", "PreprocessorTranspose", "PreprocessorNormalized"]
    consumers = [name for node in wrapped.graph.node[3:] for name in node.input]
    assert "images" not in consumers
    assert "PreprocessorNormalized" in consumers
    onnx.checker.check_model(wrapped)


def test_preprocessor_is_numerically_exact() -> None:
    wrapped = prepend(
        passthrough_graph(TensorProto.FLOAT, [1, 3, 640, 640]),
        InputTransform(uint8=True, nhwc=True),
        compute_dtype="float32",
    )
    session = ort.InferenceSession(wrapped.SerializeToString(), providers=["CPUExecutionProvider"])
    pixels = np.random.default_rng(11).integers(0, 256, size=(1, 640, 640, 3), dtype=np.uint8)
    (actual,) = session.run(None, {session.get_inputs()[0].name: pixels})
    expected = np.ascontiguousarray(pixels.astype(np.float32).transpose(0, 3, 1, 2) / 255.0)
    assert np.array_equal(actual, expected)


def test_format_raw_wraps_the_input_without_touching_the_outputs(tmp_path: Path) -> None:
    source = tmp_path / "raw.onnx"
    onnx.save(tiny_raw_graph(), str(source))
    result = format_graph(
        source,
        "raw",
        output=tmp_path / "raw_uint8.onnx",
        transform=InputTransform(uint8=True),
    )
    model = onnx.load(str(result.output))
    assert [value.name for value in model.graph.output] == ["pred_logits", "pred_boxes"]
    value = model.graph.input[0]
    assert value.type.tensor_type.elem_type == TensorProto.UINT8
    assert [dim.dim_value for dim in value.type.tensor_type.shape.dim] == [1, 3, 640, 640]
    assert result.format_name == "raw"
    assert result.input_dtype == "uint8"
    payload = json.loads(result.sidecar.read_text())
    assert payload["format"] == "mdv6-format/2"
    assert payload["output_format"] == "raw"
    assert payload["input_transform"]["uint8"] is True
    assert payload["input_transform"]["normalise"] is True


def test_format_raw_without_a_transform_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "raw.onnx"
    onnx.save(tiny_raw_graph(), str(source))
    with pytest.raises(UsageError, match="would change nothing"):
        format_graph(source, "raw")


def test_already_wrapped_input_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "raw.onnx"
    onnx.save(tiny_raw_graph(), str(source))
    first = format_graph(
        source, "raw", output=tmp_path / "wrapped.onnx", transform=InputTransform(uint8=True)
    )
    with pytest.raises(UsageError, match="already has a uint8 input"):
        format_graph(first.output, "raw", transform=InputTransform(uint8=True))


def test_gate_rejects_a_missing_preprocessor() -> None:
    model = tiny_raw_graph()
    problems = check_format(
        model,
        format_name="det",
        dtype="float32",
        transform=InputTransform(uint8=True),
        base_dims=[1, 3, 640, 640],
    )
    assert any("preprocessor nodes" in problem for problem in problems)
    assert any("input dtype" in problem for problem in problems)


def _wrapped_raw(transform: InputTransform) -> onnx.ModelProto:
    return prepend(tiny_raw_graph(), transform, compute_dtype="float32")


def test_gate_rejects_wrong_preprocessor_scale() -> None:
    model = _wrapped_raw(InputTransform(uint8=True, nhwc=True))
    # A correctly named chain with the wrong divisor must not pass: names alone
    # do not establish that the graph normalises by 255.
    for tensor in model.graph.initializer:
        if tensor.name == "PreprocessorScale":
            tensor.raw_data = np.array([1.0], dtype=np.float32).tobytes()
    problems = check_format(
        model,
        format_name="raw",
        dtype="float32",
        transform=InputTransform(uint8=True, nhwc=True),
        base_dims=[1, 3, 640, 640],
    )
    assert any("255.0" in problem for problem in problems), problems


def test_gate_rejects_wrong_transpose_perm() -> None:
    model = _wrapped_raw(InputTransform(uint8=True, nhwc=True))
    for node in model.graph.node:
        if node.name == "PreprocessorTranspose":
            node.attribute[0].ints[:] = [0, 1, 2, 3]
    problems = check_format(
        model,
        format_name="raw",
        dtype="float32",
        transform=InputTransform(uint8=True, nhwc=True),
        base_dims=[1, 3, 640, 640],
    )
    assert any("perm [0, 3, 1, 2]" in problem for problem in problems), problems


def test_gate_rejects_wrong_cast_target() -> None:
    model = _wrapped_raw(InputTransform(uint8=True, nhwc=True))
    for node in model.graph.node:
        if node.name == "PreprocessorCast":
            node.attribute[0].i = TensorProto.FLOAT16
    problems = check_format(
        model,
        format_name="raw",
        dtype="float32",
        transform=InputTransform(uint8=True, nhwc=True),
        base_dims=[1, 3, 640, 640],
    )
    assert any("PreprocessorCast targets dtype" in problem for problem in problems), problems


def test_wrapped_format_passes_the_gate(tmp_path: Path) -> None:
    require(C_RAW)
    model = onnx.load(str(C_RAW))
    q = sum(1 for node in model.graph.node if node.op_type == "QuantizeLinear")
    dq = sum(1 for node in model.graph.node if node.op_type == "DequantizeLinear")
    transform = InputTransform(uint8=True, nhwc=True)
    det = format_graph(C_RAW, "det", output=tmp_path / "det_wrapped.onnx", transform=transform)
    assert det.nodes == 984 + transform.node_count()
    assert det.input_dtype == "uint8"
    assert det.input_shape == [1, 640, 640, 3]
    assert (
        check_format(
            onnx.load(str(det.output)),
            format_name="det",
            dtype="float32",
            model_key="rtdetr-c",
            quantized=True,
            q_before=q,
            dq_before=dq,
            transform=transform,
            base_dims=[1, 3, 640, 640],
        )
        == []
    )


def test_uint8_nhwc_input_matches_canonical_float_input(tmp_path: Path) -> None:
    """The whole point of the wrapper: same detections, raw frame as input."""
    require(C_RAW)
    canonical = format_graph(C_RAW, "det", output=tmp_path / "det.onnx")
    wrapped = format_graph(
        C_RAW,
        "det",
        output=tmp_path / "det_uint8_nhwc.onnx",
        transform=InputTransform(uint8=True, nhwc=True),
    )
    pixels = np.random.default_rng(7).integers(0, 256, size=(1, 640, 640, 3), dtype=np.uint8)
    float_nchw = np.ascontiguousarray(pixels.astype(np.float32).transpose(0, 3, 1, 2) / 255.0)

    plain = ort.InferenceSession(str(canonical.output), providers=["CPUExecutionProvider"])
    wrapped_session = ort.InferenceSession(str(wrapped.output), providers=["CPUExecutionProvider"])
    (det_plain,) = plain.run(None, {plain.get_inputs()[0].name: float_nchw})
    (det_wrapped,) = wrapped_session.run(None, {wrapped_session.get_inputs()[0].name: pixels})
    assert np.array_equal(det_plain, det_wrapped)


def test_uint8_nhwc_input_matches_canonical_on_fp32(tmp_path: Path) -> None:
    fp32 = ARTIFACTS / "rtdetr-c_fp32_base.onnx"
    require(fp32)
    canonical = format_graph(fp32, "det", output=tmp_path / "fp32_det.onnx")
    wrapped = format_graph(
        fp32,
        "det",
        output=tmp_path / "fp32_det_uint8_nhwc.onnx",
        transform=InputTransform(uint8=True, nhwc=True),
    )
    pixels = np.random.default_rng(9).integers(0, 256, size=(1, 640, 640, 3), dtype=np.uint8)
    float_nchw = np.ascontiguousarray(pixels.astype(np.float32).transpose(0, 3, 1, 2) / 255.0)

    plain = ort.InferenceSession(str(canonical.output), providers=["CPUExecutionProvider"])
    wrapped_session = ort.InferenceSession(str(wrapped.output), providers=["CPUExecutionProvider"])
    (det_plain,) = plain.run(None, {plain.get_inputs()[0].name: float_nchw})
    (det_wrapped,) = wrapped_session.run(None, {wrapped_session.get_inputs()[0].name: pixels})
    assert np.allclose(det_plain, det_wrapped, atol=1e-5, rtol=0)


def test_default_output_names_carry_the_transform_suffix() -> None:
    source = Path("rtdetr-c_h_c_int8_raw.onnx")
    assert (
        default_output(source, "v9", InputTransform(uint8=True, nhwc=True)).name
        == "rtdetr-c_h_c_int8_v9_uint8_nhwc.onnx"
    )
    assert (
        default_output(source, "raw", InputTransform(uint8=True)).name
        == "rtdetr-c_h_c_int8_raw_uint8.onnx"
    )
    assert (
        default_output(source, "det", InputTransform(nhwc=True)).name
        == "rtdetr-c_h_c_int8_det_nhwc.onnx"
    )


def test_wrapped_raw_format_passes_the_gate(tmp_path: Path) -> None:
    require(C_RAW)
    model = onnx.load(str(C_RAW))
    q = sum(1 for node in model.graph.node if node.op_type == "QuantizeLinear")
    dq = sum(1 for node in model.graph.node if node.op_type == "DequantizeLinear")
    transform = InputTransform(uint8=True)
    result = format_graph(C_RAW, "raw", output=tmp_path / "raw_uint8.onnx", transform=transform)
    assert result.nodes == 951 + transform.node_count()
    assert (
        check_format(
            onnx.load(str(result.output)),
            format_name="raw",
            dtype="float32",
            model_key="rtdetr-c",
            quantized=True,
            q_before=q,
            dq_before=dq,
            transform=transform,
            base_dims=[1, 3, 640, 640],
        )
        == []
    )


def _yolov10_det_graph(side: int = 320, *, uint8: bool = True) -> onnx.ModelProto:
    """Minimal yolov10 det graph: input -> Constant [1,300,6] output."""
    if uint8:
        inp = helper.make_tensor_value_info("images", TensorProto.UINT8, [1, side, side, 3])
    else:
        inp = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, side, side])
    # Ultralytics names the det output "output0"; "det" would look formatted.
    graph = helper.make_graph(
        [
            helper.make_node(
                "Constant",
                [],
                ["output0"],
                value=helper.make_tensor(
                    "output0",
                    TensorProto.FLOAT,
                    [1, 300, 6],
                    np.zeros((1, 300, 6), dtype=np.float32),
                ),
            )
        ],
        "yolov10_det",
        [inp],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 300, 6])],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])


def test_yolov10_det_graph_is_identified() -> None:
    assert identify_family(_yolov10_det_graph()) == "yolov10"
    assert identify_family(_yolov10_det_graph(uint8=False)) == "yolov10"


def test_yolov10_v9_format_produces_expected_output(tmp_path: Path) -> None:
    src = tmp_path / "det.onnx"
    onnx.save(_yolov10_det_graph(), str(src))
    result = format_graph(src, "v9", family="yolov10", output=tmp_path / "v9.onnx")
    assert result.format_name == "v9"
    model = onnx.load(str(result.output))
    outputs = [
        (o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in model.graph.output
    ]
    assert outputs == [("v9", [1, 7, 300])]
    session = ort.InferenceSession(str(result.output), providers=["CPUExecutionProvider"])
    out = session.run(None, {"images": np.zeros((1, 320, 320, 3), dtype=np.uint8)})[0]
    assert out.shape == (1, 7, 300)


def test_yolov10_det_is_a_noop_rejection(tmp_path: Path) -> None:
    src = tmp_path / "det.onnx"
    onnx.save(_yolov10_det_graph(), str(src))
    with pytest.raises(UsageError, match="supports formats"):
        format_graph(src, "det", family="yolov10", output=tmp_path / "out.onnx")


def test_yolov10_input_transforms_are_rejected(tmp_path: Path) -> None:
    src = tmp_path / "det.onnx"
    onnx.save(_yolov10_det_graph(uint8=False), str(src))
    with pytest.raises(UsageError, match="input preset"):
        format_graph(
            src,
            "v9",
            family="yolov10",
            output=tmp_path / "out.onnx",
            transform=InputTransform(uint8=True),
        )


def test_yolov10_v9_sidecar_reports_actual_input_dtype(tmp_path: Path) -> None:
    import json

    for uint8, expected_dtype, expected_shape in (
        (True, "uint8", [1, 320, 320, 3]),
        (False, "float32", [1, 3, 320, 320]),
    ):
        src = tmp_path / f"det_{'uint8' if uint8 else 'nchw'}.onnx"
        onnx.save(_yolov10_det_graph(uint8=uint8), str(src))
        result = format_graph(
            src, "v9", family="yolov10", output=tmp_path / f"v9_{expected_dtype}.onnx"
        )
        assert result.input_dtype == expected_dtype
        assert result.input_shape == expected_shape
        sidecar = json.loads(result.sidecar.read_text())
        assert sidecar["graph_input"]["dtype"] == expected_dtype
        assert sidecar["graph_input"]["shape"] == expected_shape
