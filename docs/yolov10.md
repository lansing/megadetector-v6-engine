# YOLOv10-C FP32 export

`mdv6 export --model yolov10-c --precision fp32 --side {320,448,640}` exports
the AGPL-3.0 `MDV6-yolov10-c` checkpoint to a self-contained FP32 ONNX graph
with in-graph preprocessing (uint8 NHWC in, `/255` once, float32
`[1, 300, 6]` out: `x1, y1, x2, y2, confidence, class_id` in input pixels;
classes `0=animal, 1=person, 2=vehicle`). Fetch first:

```sh
mdv6 fetch --model yolov10-c
mdv6 export --model yolov10-c --precision fp32 --side 320
```

Default artifact: `yolov10-c_fp32_<side>_denorm_nhwc_uint8input.onnx` plus a
`<stem>.contract.json` structural sidecar. Only FP32 is supported: the
promoted gfx803 packers read FP32 initializers and round to FP16 while
packing, so FP16/INT8 files are not drop-in replacements. `quantize`,
`build`, `format` adapters and `verify` remain gated for this family.

## Licensing split

The implementation is the separate AGPL-3.0 distribution `mdv6-yolov10`
(`yolov10/`, see `yolov10/src/mdv6_yolov10/LICENSE`), depending on the
shared Apache-2.0 `mdv6` package — never the reverse. The `mdv6` wheel
never contains YOLOv10 code, and the `mdv6` package never imports
`mdv6_yolov10` at module level. It uses Ultralytics (AGPL-3.0, pinned
`==8.4.231`) and onnxslim. Exports carry `AGPL-3.0 (weights)` in their
metadata.

The preprocessing wrapper and prefix-preserving merge are ports of
`PytorchWildlife_Export/model_exporters/` (same author); the pipeline
(ultralytics base export → wrapper merge → metadata canonicalisation)
reproduces `amd-mdv6/tools/mdvk/export_yolov10.py`, which produced the
qualified reference artifacts.

## Integrity and atomicity

Export copies the cached checkpoint into a private per-run directory and
verifies the copy's size and SHA-256 against the registry pin before any
code loads it; Ultralytics intermediates stay inside that directory, and
only files created there during the export are consumed. Simplification
runs via `onnxslim.slim` explicitly — a failure is an export error, not a
warning. The merged graph is validated from a staged file (external data
off) and both the ONNX and its contract sidecar are promoted only after
validation succeeds, so a failed export never replaces a good artifact.

## Pinned inputs

| Item | Pin |
|---|---|
| Checkpoint | `MDV6-yolov10-c.pt`, Zenodo 15398270, SHA256 `21ee78a2…74ef7` (size + MD5 match the record), `registry.py` |
| Ultralytics | `8.4.231` |
| Opset | 18 |
| Simplification | onnxslim `==0.1.90` via `simplify=True` (newer onnxslim folds `Split` outputs into `Concat` operands; 0.1.90 reproduces the reference wiring byte-for-byte) |
| Head | native, `max_det=300`, `nms=False`, batch 1 |

## Qualification record

On 2026-12-23, exports of all three sides (torch 2.15.0+cpu, onnx 1.23.2,
onnxruntime 1.32.0, ultralytics 8.4.231, onnxslim 0.1.90) were compared
against the qualified reference artifacts in `amd-mdv6/artifacts/`:

- Nodes, initializers and `value_info` are byte-identical to the
  references; I/O signatures identical. The only difference is the
  `mdv6.tool` metadata string (this package vs the `amd-mdv6` tool).
- ONNX Runtime max absolute output difference `0.0` on a fixed random
  uint8 input for 320, 448 and 640.
- Structural gate: 312 nodes, 191 initializers, uint8 `[1,S,S,3]` →
  float32 `[1,300,6]`, opset 18, all initializers raw float32/int64
  (`mdv6_yolov10.validate`).
Remaining qualification (gfx803 pack parity across fixed320/native/
adaptive routes, representative-image detection comparison) is tracked in
`kernvise/private/docs/MDV6_ONNX_PLAN.md` §1.2 before any publication.
