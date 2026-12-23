"""FP32 static export of ``MDV6-yolov10-c`` to ONNX.

Pipeline (mirrors the reference ``pytorch-wildlife-onnx`` export and the
``amd-mdv6`` tool that produced the qualified artifacts):

1. Ultralytics ``YOLO(.pt)`` -> float32 ONNX, NCHW 0-1 input, opset 18,
   simplified, ``max_det=300``, no NMS.
2. Export the preprocessing wrapper (uint8 cast, NHWC transpose, /255) to a
   tiny ONNX graph and merge it in front of the detector with the
   ``Preprocessor``/``YOLO`` prefixes.
3. Canonicalise metadata (drop Ultralytics' volatile ``date`` stamp, record
   ``mdv6.*`` provenance) and write the result atomically.

Only FP32 is supported. The promoted gfx803 packers read FP32 initializers
and round to FP16 while packing, so an FP16 file is not a drop-in
alternative; FP16/INT8 children are separate, later work.
"""

from __future__ import annotations

import hashlib
import shutil
import tempfile
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

from mdv6.errors import UsageError, VerificationError

if TYPE_CHECKING:
    import onnx

DEFAULT_OPSET = 18
DEFAULT_MAX_DET = 300
SUPPORTED_SIDES = (320, 448, 640)

_CANONICAL_PROPS = (
    "mdv6.tool",
    "mdv6.checkpoint",
    "mdv6.checkpoint.sha256",
    "mdv6.exporter",
    "mdv6.imgsz",
    "mdv6.max_det",
    "mdv6.preproc",
    "mdv6.license",
)


def yolov10_artifact_name(model_key: str, side: int) -> str:
    """Default FP32 artifact filename for one side, e.g. for ``yolov10-c`` at 320.

    The name carries model, precision, side and the in-graph input preset so a
    loop over sides cannot overwrite a previous export.
    """
    return f"{model_key}_fp32_{side}_denorm_nhwc_uint8input.onnx"


def export_yolov10_c(
    checkpoint: Path,
    output: Path,
    *,
    side: int,
    opset: int = DEFAULT_OPSET,
    simplify: bool = True,
    max_det: int = DEFAULT_MAX_DET,
) -> Path:
    """Export ``checkpoint`` to a self-contained FP32 ONNX file.

    Args:
        checkpoint: Verified ``MDV6-yolov10-c.pt`` (fetch it first; this
            function never downloads).
        output: Destination ``.onnx`` path. Written via a sibling temporary
            file and ``os.replace`` only after a successful merge.
        side: Square input side; must be one of :data:`SUPPORTED_SIDES`.
        opset: ONNX opset (18 is what the qualified artifacts use).
        simplify: Pass ``simplify`` through to the Ultralytics exporter.
        max_det: Native top-300 detection head cap.

    Returns:
        ``output``.

    Raises:
        UsageError: Unsupported side, missing checkpoint, or the AGPL
            ``yolov10`` extra (ultralytics/onnxslim) is not installed.
        VerificationError: The exporter produced no usable base graph.
    """
    if side not in SUPPORTED_SIDES:
        raise UsageError(
            f"unsupported side {side}; expected one of {SUPPORTED_SIDES} "
            "for the yolov10-c fp32 preset"
        )
    if not checkpoint.is_file():
        raise UsageError(
            f"checkpoint not cached: {checkpoint}; run 'mdv6 fetch --model yolov10-c' first"
        )

    import onnx
    import torch
    from ultralytics import YOLO  # type: ignore[attr-defined]

    from mdv6_yolov10.merge import merge_onnx_models
    from mdv6_yolov10.preprocess import InputPreprocessingWrapper

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mdv6-yolov10-") as tmp:
        tmp_dir = Path(tmp)
        base_path = tmp_dir / "base.onnx"
        wrapper_path = tmp_dir / "preprocessor.onnx"

        model = YOLO(str(checkpoint))
        model.to("cpu")
        produced = model.export(
            format="onnx",
            imgsz=side,
            batch=1,
            simplify=simplify,
            opset=opset,
            half=False,
            int8=False,
            nms=False,
            max_det=max_det,
            name=base_path.stem,
            exist_ok=True,
        )
        produced_path: Path = Path(str(produced))
        if not produced_path.is_file():
            raise VerificationError(
                f"ultralytics reported {produced_path} but it does not exist"
            )
        if produced_path.resolve() != base_path.resolve():
            shutil.move(str(produced_path), str(base_path))

        wrapper = InputPreprocessingWrapper(
            allow_uint8=True, allow_nhwc=True, allow_denormalized=True
        )
        dummy = wrapper.make_dummy_input((1, 3, side, side))
        torch.onnx.export(
            wrapper,
            args=(dummy,),
            opset_version=opset,
            f=str(wrapper_path),
            dynamo=False,
        )

        merged = merge_onnx_models(wrapper_path, base_path, prefix1="Preprocessor", prefix2="YOLO")
        _canonicalise(merged, checkpoint, side, max_det, simplify)

        staged = output.with_name(output.name + ".part")
        onnx.save(merged, str(staged))
        staged.replace(output)
    return output


def _canonicalise(
    model: onnx.ModelProto,
    checkpoint: Path,
    side: int,
    max_det: int,
    simplify: bool,
) -> None:
    """Replace volatile Ultralytics metadata with deterministic provenance."""
    import ultralytics

    keep = {
        prop.key: prop.value for prop in model.metadata_props if prop.key not in _CANONICAL_PROPS
    }
    keep.pop("date", None)
    del model.metadata_props[:]
    for key, value in keep.items():
        entry = model.metadata_props.add()
        entry.key, entry.value = key, value
    for key, value in (
        ("mdv6.tool", "mdv6_yolov10.exporter"),
        ("mdv6.checkpoint", checkpoint.name),
        ("mdv6.checkpoint.sha256", _sha256(checkpoint)),
        ("mdv6.exporter", f"ultralytics {ultralytics.__version__}"),
        ("mdv6.imgsz", str(side)),
        ("mdv6.max_det", str(max_det)),
        ("mdv6.preproc", f"uint8=1,nhwc=1,denorm=1,simplify={int(simplify)}"),
        ("mdv6.license", "AGPL-3.0 (weights); see NOTICE"),
    ):
        entry = model.metadata_props.add()
        entry.key, entry.value = key, value


def _sha256(path: Path) -> str:
    """Hex SHA256 of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_ultralytics() -> ModuleType:
    """Import ultralytics or raise a UsageError naming the required extra.

    Kept separate from the export body so the CLI can fail with a clean
    message before loading Torch for a real export.
    """
    try:
        import ultralytics
    except ImportError as exc:
        raise UsageError(
            "YOLOv10 export needs the AGPL 'yolov10' extra (ultralytics, onnxslim): "
            "install it with 'uv pip install -e .[yolov10]' or 'pip install .[yolov10]' "
            "and re-run"
        ) from exc
    return ultralytics
