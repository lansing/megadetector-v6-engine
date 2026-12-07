"""INT8 quantization as data: the H_c scheme and the vocabulary the rewriter speaks.

A scheme is declarative — op sets, path scopes, placement and grid — so the rewriter stays
scheme-agnostic. v1 ships one scheme (``h_c``); the dataclass admits more without touching
``qdq.py``.

The shipped H_c design (production plan §2), reproduced field for field:

* ``Conv`` everywhere, plus ``Add``/``MaxPool`` **only** under ``/model/backbone/``;
* ``Add`` only when it has two runtime float operands (a residual, not a norm bias);
* the five detection heads excluded;
* int8 storage with zero point 0, per-tensor scales, ``max_abs`` calibration;
* ``region_input`` placement: Q/DQ where a tensor enters the int8 region, so a block's
  norm and activation stay inside the region and TensorRT sees Conv -> act -> Add -> Q.
"""

from __future__ import annotations

from dataclasses import dataclass

HEADS: tuple[str, ...] = (
    "dec_score_head",
    "dec_bbox_head",
    "enc_score_head",
    "enc_bbox_head",
    "query_pos_head",
)
BACKBONE = "/model/backbone/"


@dataclass(frozen=True, slots=True)
class QuantScheme:
    """Declarative description of one INT8 design.

    Args:
        name: Registered name used on the command line and in manifests.
        include_ops: ONNX op types eligible for quantization.
        exclude_paths: Node-name substrings that must stay float32, enforced by the gate.
        include_paths: Optional region scope; an empty tuple means the whole graph, which is
            the H_c design. Only when set does an output crossing that scope boundary get
            its own Q/DQ pair.
        op_include_paths: Per-op scope, e.g. ``Add`` only under ``/model/backbone/``.
        residual_adds_only: Select an ``Add`` only when it has >= 2 runtime float operands.
        placement: ``region_input`` (the shipped design) or ``op_boundary``.
        bits: Grid width; v1 is 8 only.
        zero_point: Stored zero point (0 for symmetric int8).
        weight_layout: ``per_tensor`` only in v1.
        calibrator: ``max_abs`` only in v1.
    """

    name: str
    include_ops: frozenset[str]
    exclude_paths: tuple[str, ...] = ()
    include_paths: tuple[str, ...] = ()
    op_include_paths: tuple[tuple[str, tuple[str, ...]], ...] = ()
    residual_adds_only: bool = False
    placement: str = "region_input"
    bits: int = 8
    zero_point: int = 0
    weight_layout: str = "per_tensor"
    calibrator: str = "max_abs"

    @property
    def levels(self) -> int:
        """Largest positive code on a symmetric grid (127 for int8)."""
        return (1 << (self.bits - 1)) - 1

    @property
    def q_dtype(self) -> str:
        """Element type of the quantized tensors."""
        return "int8"

    def scale_for(self, max_abs: float) -> float:
        """Symmetric scale mapping ``max_abs`` onto the grid."""
        if max_abs <= 0 or max_abs != max_abs:  # zero or NaN
            return 1.0 / self.levels
        return float(max_abs) / float(self.levels)

    def ops_with_paths(self) -> dict[str, tuple[str, ...]]:
        """Per-op scope as a dict for the selector."""
        return dict(self.op_include_paths)


H_C = QuantScheme(
    name="h_c",
    include_ops=frozenset({"Conv", "Add", "MaxPool"}),
    op_include_paths=(("Add", (BACKBONE,)), ("MaxPool", (BACKBONE,))),
    exclude_paths=HEADS,
    residual_adds_only=True,
    placement="region_input",
    bits=8,
    zero_point=0,
    weight_layout="per_tensor",
    calibrator="max_abs",
)

SCHEMES: dict[str, QuantScheme] = {H_C.name: H_C}


def get_scheme(name: str) -> QuantScheme:
    """Look up a registered scheme.

    Raises:
        UnknownSchemeError: The name is not registered.
    """
    from mdv6.errors import UnknownSchemeError

    try:
        return SCHEMES[name]
    except KeyError:
        raise UnknownSchemeError(name, sorted(SCHEMES)) from None
