# Models

v1 implements the RT-DETR family only. YOLOv9 and YOLOv10 are **registered
placeholders**: they appear in the CLI surface and have a `ModelSpec`, but every pipeline
stage refuses them with a specific reason. This document records the intended contract
and what is missing, so the refusal is a design statement rather than a TODO.

## Summary

| family | keys | state | source of truth | output contract |
|---|---|---|---|---|
| RT-DETR | `rtdetr-c`, `rtdetr-e` | implemented | PyTorch rewrite of `rtdetrv2_pytorch`, checkpoint SHA256 | raw `pred_logits`/`pred_boxes`; merged `det` `[1,300,6]` |
| YOLOv9 | `yolov9-c` | registered, not implemented | upstream export, MD5 only | YOLOv9-style `[B,7,N]` |
| YOLOv10 | `yolov10-c` | registered, not implemented | upstream export, MD5 only | native `[B,N,6]`; optional YOLOv9-compatible `[B,7,N]` |

The `format` stage has a family-adapter registry designed for these contracts. Only the
RT-DETR adapter is implemented (formats `det` and `v9`); YOLOv9/v10 adapters are
recognised-but-not-implemented placeholders, and family identification fails closed. This
does not change the fact that neither YOLO family has a source graph or SHA256 pin here.

## RT-DETR (implemented)

- **Weights:** `MDV6-apa-rtdetr-{c,e}.pth` from Zenodo record 15398270, Apache-2.0,
  SHA256-pinned in `registry.py`; downloaded, never committed.
- **Model:** reimplementation of `rtdetrv2_pytorch` (module and state-dict names match
  upstream). The deployed graph fuses RepVgg branches and drops the denoising head.
- **Raw contract:** input `images` `[1,3,640,640]` float32 RGB 0–1; outputs
  `pred_logits` `[1,300,3]` and `pred_boxes` `[1,300,4]` normalized `cx,cy,w,h`.
- **Merged contract:** input `RTDETRimages`, output `det` `[1,300,6]` =
  `[x1,y1,x2,y2,confidence,class_id]` in 640-pixel input space; class ids
  `0=animal, 1=person, 2=vehicle`. Boxes are scaled by the consumer to original pixels.
- **Precision:** fp32 and fp16 raw exports; H_c int8 after quantization. The det
  converter is merged after Q/DQ so it stays float.
- **Gates:** raw FP32 contract (772 / 1655 nodes, node-name set); raw quantized structure
  (951/61/118, 2121/165/301); formatted `det` structure (984 / 2154 nodes); engine
  accuracy gate on the 65-image CCT subset.

## YOLOv9 (registered placeholder)

Registry: `yolov9-c`, `MDV6-yolov9-c.pt`, 640 input, MD5 `4ad43359…`, no SHA256,
`implemented=False`.

Blocked because:

1. **ONNX-only inputs / no PyTorch source graph.** There is no model definition in this
   repository to rewrite, no state-dict mapping to verify, and no reference contract to
   assert. The pipeline's first real gate is meaningless without that.
2. **No SHA256 pin.** Only the published MD5 exists. Fetching under a weak pin would
   break the rule that every downloaded artifact is SHA256-verified.
3. **Different output contract.** The intended layout is YOLOv9-style `[B,7,N]`
   (`xc, yc, w, h, c0, c1, c2`), not `pred_logits`/`pred_boxes`. N is model/head
   dependent and has not been characterised against the shipped artifact here. The
   RT-DETR `det`/`v9` converters are anchored to RT-DETR raw tensor names and cannot be
   applied blind.
4. **Different quantization design.** H_c selects RT-DETR Conv/Add/MaxPool paths and its
   scales are keyed to those tensor names. No equivalent scheme, calibration set or
   structural gate has been validated for YOLOv9.

Unblocking would require: a pinned source or ONNX with SHA256, the exact output tensor
layout and dtype, a structural contract for the base graph, and a quantization scheme
with its own accuracy evidence. None of that is in v1 scope.

## YOLOv10 (registered placeholder)

Registry: `yolov10-c`, `MDV6-yolov10-c.pt`, 640 input, MD5 `1ecc38fb…`, no SHA256,
`implemented=False`.

Same four blockers as YOLOv9, with a contract that is more complicated rather than
simpler:

- the legacy export code documents YOLOv10 detector output as `[B,N,6]`
  (`[x1,y1,x2,y2,confidence,class_id]`);
- a YOLOv9-compatibility mode converts that to `[B,7,N]` (`[xc,yc,w,h,c0,c1,c2]`) for
  consumers such as Frigate that expect YOLOv9 layout;
- the number of proposals N is model/size dependent, and the native vs compatibility
  modes are different contracts.

Implementing this family would need both contracts characterised, pinned weights, and a
family-specific selection/calibration design — not a rename of the RT-DETR path.

## What is deliberately not built

No speculative abstraction beyond `ModelSpec`. The placeholders export a `build()` that
raises `NotImplementedError` with the reason above, so a caller gets the same honest
answer as the CLI. Adding YOLO support later is a new family implementation, not a flag.
