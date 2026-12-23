"""In-graph input preprocessing prepended by the format stage.

``export`` and ``quantize`` deliberately stay canonical: float32 NCHW pixels in 0-1.
That is the contract the reference gate, the H_c scale tables and the calibration runs
were all measured on. Input transforms therefore live here, file-to-file, **after**
quantization — the same place the output converters are merged.

The prepended chain is tiny and stays float::

    uint8 NHWC pixels -> Cast(float) -> Transpose(NHWC->NCHW) -> Div(255) -> graph

``uint8`` implies the ``/255`` division. Decoded video frames are 0-255, so a model that
expects 0-1 would otherwise see values 255x too large; there is no useful case for a
uint8 input without normalisation. A float NHWC input (``--input-nhwc`` alone) only gets
the transpose.

The chain sits before the first ``QuantizeLinear``, so the calibrated activation scales
still describe normalised float input, and the nodes themselves are never quantized.
This is what lets an NVR hand over the decoded frame untouched: the cast, transpose and
scale run on the GPU instead of the host CPU.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import onnx
import onnx.numpy_helper as onh
from onnx import helper

from mdv6.errors import UsageError

INPUT_NAME = "images"
NODE_PREFIX = "Preprocessor"
SCALE_INITIALIZER = "PreprocessorScale"

ELEM = {"float32": onnx.TensorProto.FLOAT, "float16": onnx.TensorProto.FLOAT16}


@dataclass(frozen=True, slots=True)
class InputTransform:
    """Requested in-graph input preprocessing.

    Args:
        uint8: Input dtype is ``uint8``; a Cast to float and a ``/255`` division are
            inserted.
        nhwc: Input layout is ``[N, H, W, C]``; a Transpose to NCHW is inserted.
    """

    uint8: bool = False
    nhwc: bool = False

    @property
    def enabled(self) -> bool:
        """True when at least one transform is requested."""
        return self.uint8 or self.nhwc

    @property
    def normalise(self) -> bool:
        """True when the input is divided by 255 (implied by ``uint8``)."""
        return self.uint8

    @property
    def suffix(self) -> str:
        """Filename suffix describing the transforms, e.g. ``_uint8_nhwc``."""
        parts = [name for name in ("uint8", "nhwc") if getattr(self, name)]
        return "".join(f"_{part}" for part in parts)

    def node_names(self) -> tuple[str, ...]:
        """Preprocessor node names, in execution order."""
        names = ["PreprocessorCast"] if self.uint8 else []
        names += ["PreprocessorTranspose"] if self.nhwc else []
        names += ["PreprocessorNormalized"] if self.normalise else []
        return tuple(names)

    def node_count(self) -> int:
        """Number of ONNX nodes the transform adds."""
        return len(self.node_names())

    def input_dtype(self, compute_dtype: str) -> str:
        """Dtype the wrapped graph accepts (``uint8`` or the graph's float dtype)."""
        return "uint8" if self.uint8 else compute_dtype

    def input_shape(self, nchw_dims: Sequence[int]) -> list[int]:
        """Shape the wrapped graph accepts, derived from the canonical NCHW shape."""
        if len(nchw_dims) != 4:
            raise UsageError(f"expected a 4-D NCHW input, got {list(nchw_dims)}")
        n, c, h, w = (int(dim) for dim in nchw_dims)
        return [n, h, w, c] if self.nhwc else [n, c, h, w]

    def describe(self) -> list[str]:
        """Human-readable transform list for CLI output and sidecars."""
        steps: list[str] = []
        if self.uint8:
            steps.append("cast uint8 -> float")
        if self.nhwc:
            steps.append("transpose NHWC -> NCHW")
        if self.normalise:
            steps.append("divide by 255")
        return steps


def nchw_dims(value: onnx.ValueInfoProto) -> list[int]:
    """Return the static dims of a graph input/output, rejecting dynamic shapes."""
    dims: list[int] = []
    for dim in value.type.tensor_type.shape.dim:
        if not dim.HasField("dim_value"):
            raise UsageError(
                f"input {value.name!r} has a dynamic dimension; format needs a static shape"
            )
        dims.append(dim.dim_value)
    return dims


def prepend(
    model: onnx.ModelProto, transform: InputTransform, *, compute_dtype: str
) -> onnx.ModelProto:
    """Insert the input preprocessor in front of ``model``'s single input.

    Args:
        model: Raw or output-formatted graph with one NCHW float input.
        transform: Requested preprocessing.
        compute_dtype: ``float32`` or ``float16``; the dtype the existing graph consumes.

    Returns:
        The graph whose input (same name) now has the requested dtype/layout, or the
        unchanged model when no transform is requested.

    Raises:
        UsageError: The graph does not have exactly one static 4-D NCHW input, or a
            graph output aliases the input tensor.
    """
    if not transform.enabled:
        return model
    if compute_dtype not in ELEM:
        raise UsageError(f"unsupported compute dtype {compute_dtype!r}")
    if len(model.graph.input) != 1:
        raise UsageError(
            f"expected one graph input, found {len(model.graph.input)}; "
            "input transforms wrap a single-image graph"
        )
    dtype_elem = ELEM[compute_dtype]
    input_elem = onnx.TensorProto.UINT8 if transform.uint8 else dtype_elem

    old = model.graph.input[0]
    dims = nchw_dims(old)
    if len(dims) != 4 or dims[1] != 3:
        raise UsageError(f"input {old.name}{dims} is not a 4-D NCHW tensor")
    if any(value.name == old.name for value in model.graph.output):
        raise UsageError(f"graph output aliases the input {old.name!r}; cannot wrap it")

    nodes: list[onnx.NodeProto] = []
    initializers: list[onnx.TensorProto] = []
    source = old.name
    if transform.uint8:
        nodes.append(
            helper.make_node(
                "Cast", [source], ["PreprocessorCast"], to=dtype_elem, name="PreprocessorCast"
            )
        )
        source = "PreprocessorCast"
    if transform.nhwc:
        nodes.append(
            helper.make_node(
                "Transpose",
                [source],
                ["PreprocessorTranspose"],
                perm=[0, 3, 1, 2],
                name="PreprocessorTranspose",
            )
        )
        source = "PreprocessorTranspose"
    if transform.normalise:
        scale = np.array(255.0, dtype=np.float16 if compute_dtype == "float16" else np.float32)
        initializers.append(onh.from_array(scale, name=SCALE_INITIALIZER))
        nodes.append(
            helper.make_node(
                "Div",
                [source, SCALE_INITIALIZER],
                ["PreprocessorNormalized"],
                name="PreprocessorNormalized",
            )
        )
        source = "PreprocessorNormalized"

    for node in model.graph.node:
        for index, value in enumerate(node.input):
            if value == old.name:
                node.input[index] = source

    del model.graph.input[:]
    model.graph.input.append(
        helper.make_tensor_value_info(old.name, input_elem, transform.input_shape(dims))
    )
    for node in reversed(nodes):
        model.graph.node.insert(0, node)
    model.graph.initializer.extend(initializers)

    merged = onnx.shape_inference.infer_shapes(model, data_prop=True)
    onnx.checker.check_model(merged)
    return merged
