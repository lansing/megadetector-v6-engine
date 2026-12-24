"""FP32 static export of ``MDV6-yolov10-c`` to ONNX.

Pipeline:

1. Copy the cached checkpoint into a private per-run directory and verify
   the *copy's* size and SHA-256 against the registry pin. Only the
   verified snapshot is ever deserialized, and only files created inside
   that job's directory are consumed.
2. Ultralytics ``YOLO(snapshot)`` -> float32 ONNX, NCHW 0-1 input, opset
   18, ``max_det=300``, no NMS, ``simplify=False``.
3. Simplify with ``onnxslim.slim`` explicitly. Ultralytics swallows
   simplifier failures with a warning, so a failed simplification here is
   an export failure, not a warning.
4. Export the preprocessing wrapper (uint8 cast, NHWC transpose, /255) to
   a tiny ONNX graph and merge it in front of the detector with the
   ``Preprocessor``/``YOLO`` prefixes.
5. Canonicalise metadata (drop Ultralytics' volatile ``date`` stamp, record
   ``mdv6.*`` provenance from the verified digest), reopen the staged file
   with external loading disabled, validate it, write the contract
   sidecar, and only then promote both files over the destination.

Only FP32 is supported. The promoted gfx803 packers read FP32 initializers
and round to FP16 while packing, so an FP16 file is not a drop-in
alternative; FP16/INT8 children are separate, later work.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, cast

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


INPUT_MODES = ("uint8-nhwc", "fp32-nchw")


def yolov10_artifact_name(
    model_key: str, side: int, *, input_mode: str = "uint8-nhwc", output: str = "det"
) -> str:
    """Default FP32 artifact filename, following the plan's §6.1 template.

    ``mdv6-yolov10-c_fp32_uint8-nhwc_det_320.onnx``. The name carries arch,
    precision, input mode, output contract and side so a loop over any of
    them cannot overwrite a previous export.
    """
    if input_mode not in INPUT_MODES:
        raise UsageError(f"unsupported input mode {input_mode!r}; expected one of {INPUT_MODES}")
    return f"mdv6-{model_key}_fp32_{input_mode}_{output}_{side}.onnx"


def export_yolov10_c(
    checkpoint: Path,
    output: Path,
    *,
    side: int,
    expected_sha256: str,
    expected_size: int,
    opset: int = DEFAULT_OPSET,
    simplify: bool = True,
    max_det: int = DEFAULT_MAX_DET,
    input_mode: str = "uint8-nhwc",
    model_key: str = "yolov10-c",
) -> Path:
    """Export ``checkpoint`` to a self-contained FP32 ONNX file.

    The cached checkpoint is copied into a private per-run directory and the
    copy is verified (size and SHA-256) before anything loads it. Export
    failure never touches an existing ``output`` or its sidecar: the merged
    graph is validated from a staged file and both files are promoted only
    after validation and contract capture succeed.

    Args:
        checkpoint: Cached ``MDV6-yolov10-c.pt`` (fetch it first; this
            function never downloads).
        output: Destination ``.onnx`` path.
        side: Square input side; must be one of :data:`SUPPORTED_SIDES`.
        expected_sha256: Registry pin for the checkpoint bytes.
        expected_size: Registry pin for the checkpoint byte length.
        opset: ONNX opset (18 is what the qualified artifacts use).
        simplify: Run the explicit onnxslim pass. ``False`` skips it (not
            used by the CLI preset).
        max_det: Native top-300 detection head cap.
        input_mode: ``uint8-nhwc`` (default) merges the uint8/NHWC/``/255``
            preprocessor in front of the base graph; ``fp32-nchw`` ships the
            Ultralytics base graph unmodified (float32 ``[1, 3, S, S]`` in
            ``[0, 1]``, no preprocessor merge).
        model_key: Registry key (``yolov10-c`` or ``yolov10-e``) used in
            error messages; the export itself is checkpoint-agnostic.

    Returns:
        ``output``.

    Raises:
        UsageError: Unsupported side, missing checkpoint, or the AGPL
            ``mdv6-yolov10`` distribution is not installed.
        VerificationError: The checkpoint bytes do not match the pin, the
            exporter produced no usable base graph, simplification failed,
            or the staged graph failed validation.
    """
    if input_mode not in INPUT_MODES:
        raise UsageError(f"unsupported input mode {input_mode!r}; expected one of {INPUT_MODES}")
    if side not in SUPPORTED_SIDES:
        raise UsageError(
            f"unsupported side {side}; expected one of {SUPPORTED_SIDES} "
            f"for the {model_key} fp32 preset"
        )
    if not checkpoint.is_file():
        raise UsageError(
            f"checkpoint not cached: {checkpoint}; run 'mdv6 fetch --model {model_key}' first"
        )
    if not expected_sha256 or expected_size <= 0:
        raise UsageError(f"{model_key} export requires a registry SHA-256/size pin")

    # Ultralytics auto-installs missing requirements; never let it do that.
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".mdv6-yolov10-", dir=output.parent) as tmp:
        job_dir = Path(tmp)
        snapshot = job_dir / checkpoint.name
        shutil.copyfile(checkpoint, snapshot)
        digest = _verify_snapshot(snapshot, expected_sha256, expected_size)

        import onnx
        import torch
        from ultralytics import YOLO  # type: ignore[attr-defined]

        from mdv6_yolov10.merge import merge_onnx_models
        from mdv6_yolov10.preprocess import InputPreprocessingWrapper
        from mdv6_yolov10.validate import validate_yolov10_graph

        before = set(job_dir.iterdir())
        model = YOLO(str(snapshot))
        model.to("cpu")
        produced = model.export(
            format="onnx",
            imgsz=side,
            batch=1,
            simplify=False,
            opset=opset,
            half=False,
            int8=False,
            nms=False,
            max_det=max_det,
            name="base",
            exist_ok=True,
        )
        base_path = _consume_new_onnx(job_dir, before, produced)
        base = onnx.load(str(base_path))
        if simplify:
            base = _simplify(base)

        if input_mode == "fp32-nchw":
            # Ship the base graph unmodified: float32 NCHW input in [0, 1],
            # no preprocessor merge, no second normalisation.
            merged = base
        else:
            wrapper = InputPreprocessingWrapper(
                allow_uint8=True, allow_nhwc=True, allow_denormalized=True
            )
            dummy = wrapper.make_dummy_input((1, 3, side, side))
            wrapper_path = job_dir / "preprocessor.onnx"
            torch.onnx.export(
                wrapper,
                args=(dummy,),
                opset_version=opset,
                f=str(wrapper_path),
                dynamo=False,
            )
            # Merge from the (possibly simplified) in-memory base graph.
            merged = merge_onnx_models(wrapper_path, base, prefix1="Preprocessor", prefix2="YOLO")
        _canonicalise(
            merged,
            checkpoint.name,
            digest,
            side,
            max_det,
            simplify,
            input_mode=input_mode,
        )

        staged = job_dir / output.name
        onnx.save(merged, str(staged))
        # Validate the staged file, not the in-memory proto: this is what
        # gets promoted, and external loading must stay off.
        proto = onnx.load(str(staged), load_external_data=False)
        validate_yolov10_graph(proto, side=side, input_mode=input_mode)
        sidecar_staged = job_dir / (output.stem + ".contract.json")
        from mdv6.export.contract import capture, to_json

        sidecar_staged.write_text(to_json(capture(proto)), encoding="utf-8")

        staged.replace(output)
        sidecar_staged.replace(output.with_name(output.stem + ".contract.json"))
    return output


def _verify_snapshot(snapshot: Path, expected_sha256: str, expected_size: int) -> str:
    """Verify a checkpoint snapshot's size and digest; return the digest."""
    if snapshot.stat().st_size != expected_size:
        raise VerificationError(
            f"checkpoint snapshot size {snapshot.stat().st_size} != registry pin {expected_size}"
        )
    digest = _sha256(snapshot)
    if digest != expected_sha256:
        raise VerificationError(
            f"checkpoint snapshot sha256 {digest} != registry pin {expected_sha256}"
        )
    return digest


def _consume_new_onnx(job_dir: Path, before: set[Path], produced: object) -> Path:
    """Return the one new ONNX file Ultralytics created inside ``job_dir``.

    Ultralytics writes next to the checkpoint it was given (the snapshot),
    not to a caller-chosen path. Only files created during this export and
    inside the job directory are trusted; the returned path is validated
    against that set, so a pre-existing neighbor can never be consumed.
    """
    new_files = sorted(p for p in job_dir.iterdir() if p not in before and p.suffix == ".onnx")
    if len(new_files) != 1:
        raise VerificationError(
            f"expected exactly one new ONNX file in {job_dir}, found {[p.name for p in new_files]}"
        )
    candidate = new_files[0]
    reported = Path(str(produced))
    if reported.resolve() != candidate.resolve():
        raise VerificationError(
            f"ultralytics reported {reported} but the new file in the job directory is {candidate}"
        )
    return candidate


def _simplify(model: onnx.ModelProto) -> onnx.ModelProto:
    """Run onnxslim explicitly; a simplifier failure is an export failure."""
    try:
        import onnxslim
    except ImportError as exc:
        raise UsageError(
            "YOLOv10 export needs onnxslim (part of the mdv6-yolov10 distribution)"
        ) from exc
    try:
        return cast("onnx.ModelProto", onnxslim.slim(model))
    except Exception as exc:  # onnxslim raises a variety of error types
        raise VerificationError(f"onnxslim simplification failed: {exc}") from exc


def _canonicalise(
    model: onnx.ModelProto,
    checkpoint_name: str,
    checkpoint_sha256: str,
    side: int,
    max_det: int,
    simplify: bool,
    *,
    input_mode: str = "uint8-nhwc",
) -> None:
    """Replace volatile Ultralytics metadata with deterministic provenance."""
    import ultralytics

    # The preproc flags describe what the graph itself does. fp32-nchw
    # ships the base graph unmodified: the caller supplies float32
    # NCHW already in [0, 1].
    if input_mode == "fp32-nchw":
        preproc = f"uint8=0,nhwc=0,denorm=0,simplify={int(simplify)}"
    else:
        preproc = f"uint8=1,nhwc=1,denorm=1,simplify={int(simplify)}"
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
        ("mdv6.checkpoint", checkpoint_name),
        ("mdv6.checkpoint.sha256", checkpoint_sha256),
        ("mdv6.exporter", f"ultralytics {ultralytics.__version__}"),
        ("mdv6.imgsz", str(side)),
        ("mdv6.max_det", str(max_det)),
        ("mdv6.preproc", preproc),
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
    """Import ultralytics and onnxslim or raise a UsageError.

    Kept separate from the export body so the CLI can fail with a clean
    message before loading Torch for a real export.
    """
    try:
        import onnxslim  # noqa: F401
        import ultralytics
    except ImportError as exc:
        raise UsageError(
            "YOLOv10 export needs the AGPL mdv6-yolov10 distribution "
            "(ultralytics, onnxslim): install it with 'pip install mdv6-yolov10' "
            "or, from this repository, 'uv pip install -e ./yolov10' and re-run"
        ) from exc
    return ultralytics
