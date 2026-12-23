# mdv6-yolov10 (AGPL-3.0)

FP32 ONNX export of the AGPL-3.0 `MDV6-yolov10-c` checkpoint at 320, 448 and
640, with in-graph uint8 NHWC preprocessing. This is a **separate
distribution** from the Apache-2.0 `mdv6` core package: it depends on `mdv6`
for the registry, fetch verification and export contract helpers, and an
Apache-only install never ships this code or Ultralytics.

```sh
pip install mdv6-yolov10          # or, from this repo: uv pip install -e ./yolov10
mdv6 fetch --model yolov10-c
mdv6 export --model yolov10-c --precision fp32 --side 320
```

See `docs/yolov10.md` in the repository root for the preset, pins and
qualification record. License: AGPL-3.0-or-later (see
`src/mdv6_yolov10/LICENSE`).
