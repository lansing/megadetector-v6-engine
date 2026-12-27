# megadetector-v6-engine

![RT-DETR detections on a driveway still](docs/images/driveway-still-rtdetr640.jpg)

*Still image: Mountain Lions on driveway, Carmel Valley CA; likely an adult female with two juvenile offspring; model: MegaDetector V6 yolov10-e*

ONNX and TensorRT exporter for the excellent MegaDetector V6 models in YOLOv10 and
RT-DETR architectures, in three precisions: original FP32, rounded FP16 and selectively
quantized int8. Supports both compact (-c) and extended (-e) variants of both models,
and supports three input resolutions: 320, 448 and 640 pixels. Default is 640, which is what
most of the examples below will generate.

This project is a rewrite of my earlier [pytorch-wildlife-onnx](https://github.com/lansing/pytorch-wildlife-onnx)

## Published ONNX exports

| Model | FP32 | FP16 | INT8 |
|---|---|---|---|
| RT-DETR Compact (`rtdetr-c`) | [Hugging Face](https://huggingface.co/lansing/MegaDetector-V6-apa-rtdetr-c-ONNX) | [Hugging Face](https://huggingface.co/lansing/MegaDetector-V6-apa-rtdetr-c-ONNX-fp16) | [Hugging Face](https://huggingface.co/lansing/MegaDetector-V6-apa-rtdetr-c-ONNX-int8) |
| RT-DETR Extended (`rtdetr-e`) | [Hugging Face](https://huggingface.co/lansing/MegaDetector-V6-apa-rtdetr-e-ONNX) | [Hugging Face](https://huggingface.co/lansing/MegaDetector-V6-apa-rtdetr-e-ONNX-fp16) | [Hugging Face](https://huggingface.co/lansing/MegaDetector-V6-apa-rtdetr-e-ONNX-int8) |
| YOLOv10 Compact (`yolov10-c`) | [Hugging Face](https://huggingface.co/lansing/MegaDetector-V6-yolov10-c-ONNX) | [Hugging Face](https://huggingface.co/lansing/MegaDetector-V6-yolov10-c-ONNX-fp16) | [Hugging Face](https://huggingface.co/lansing/MegaDetector-V6-yolov10-c-ONNX-int8) |
| YOLOv10 Extended (`yolov10-e`) | [Hugging Face](https://huggingface.co/lansing/MegaDetector-V6-yolov10-e-ONNX) | [Hugging Face](https://huggingface.co/lansing/MegaDetector-V6-yolov10-e-ONNX-fp16) | [Hugging Face](https://huggingface.co/lansing/MegaDetector-V6-yolov10-e-ONNX-int8) |

Each repository contains exports at 320, 448, and 640 pixels. RT-DETR repositories include
`native`, `det`, and `v9` outputs with `fp32-nchw` and `uint8-nhwc` inputs; YOLOv10
repositories include `det` and `v9` outputs with both input presets.

## Requirements

- Python 3.11 (pinned in `.python-version`)
- [uv](https://docs.astral.sh/uv/)
- A CUDA GPU and Docker with the NVIDIA container toolkit only for the TensorRT engine
  stage; everything else is CPU-only

## Quickstart

Commands below use the `rtdetr-c` variant. For `rtdetr-e`, replace the model key; YOLOv10 has different export/quantization arguments (see [docs/yolov10.md](docs/yolov10.md)).

```bash
# Model Fetching
uv sync --extra dev
uv run mdv6 fetch --model rtdetr-c

# FP16 export
uv sync --extra torch
uv run mdv6 export --model rtdetr-c --precision fp16

# FP32 export (required as the input to INT8 quantization)
uv run mdv6 export --model rtdetr-c --precision fp32

# Calibration images (only needed for --scales recompute)
uv run mdv6 fetch-calib

# INT8 quantization with the committed 640px scales
uv run mdv6 quantize --model rtdetr-c --scheme h_c --scales bundled

# Input format: uint8 NHWC input (frigate style) + yolov9 output format
uv run mdv6 format --onnx artifacts/rtdetr-c_h_c_int8_raw.onnx --frigate
# This is equivalent to the above:
uv run mdv6 format --onnx artifacts/rtdetr-c_h_c_int8_raw.onnx \
  --input-uint8 --input-nhwc --format v9

# TensorRT engine build (Frigate-compatible v9/uint8 NHWC)
uv run mdv6 build --model rtdetr-c --precision int8 --frigate
```

Checkpoint cache (model weights) defaults to `~/.cache/mdv6`; override with `MDV6_CACHE_DIR`.
Generated artifacts go to `./artifacts`; override with `MDV6_ARTIFACTS_DIR`.


## Sample workflows

### 1. FP32 ONNX (original weights)

```bash
uv sync --extra torch
uv run mdv6 fetch --model rtdetr-c
uv run mdv6 export --model rtdetr-c --precision fp32
```

### 2. INT8 engine (CUDA required)

```bash
uv sync --extra torch
uv run mdv6 build --model rtdetr-c --precision int8
uv run mdv6 inspect --engine artifacts/rtdetr-c_h_c_int8.trt
```

### 3. FP16 engine (CUDA required)

```bash
uv sync --extra torch
uv run mdv6 build --model rtdetr-c --precision fp16
```

### 4. Output tensor options: `det` or `v9`

```bash
uv sync --extra torch
uv run mdv6 export --model rtdetr-c --precision fp32
uv run mdv6 format --onnx artifacts/rtdetr-c_fp32_base.onnx --format det
uv run mdv6 format --onnx artifacts/rtdetr-c_fp32_base.onnx --format v9
```

`det` is the single-output `[1,300,6]` detection tensor. `v9` is the YOLOv9-compatible
`[1,7,300]` layout (`xc,yc,w,h,c0,c1,c2`).

### 4b. Frigate-ready input (uint8 NHWC, preprocessing in the graph)

`--frigate` is shorthand for `--input-uint8 --input-nhwc --format v9`.

`--input-uint8` and `--input-nhwc` prepend the cast, transpose and `/255` to the graph,
so Frigate can skip the per-frame transpose and normalization step. Better to do that work on GPU.

`--format v9` adds an output translation epilogue to the model which produces classic YOLO-format
output tensors, so Frigate can use these models.

```bash
uv run mdv6 format --onnx artifacts/rtdetr-c_h_c_int8_raw.onnx --frigate
```

Frigate model config:

```yaml
model:
  model_type: yolo-generic
  width: 640
  height: 640
  input_tensor: nhwc
  input_dtype: int
  path: /models/rtdetr-c_h_c_int8_v9_uint8_nhwc.onnx
```

### 4c. 320px export (Frigate-ready)

The default input size is 640. Pass `--side 320` to export a 320px graph, then wrap
it for Frigate with the same `--frigate` preset:

```bash
uv sync --extra torch
uv run mdv6 fetch --model rtdetr-c
uv run mdv6 export --model rtdetr-c --precision fp16 --side 320

uv run mdv6 format --onnx artifacts/rtdetr-c_fp16_base_320.onnx --frigate
```

For an INT8 320px graph, first export a separate FP32 base with
`--precision fp32 --side 320`, then quantize it with `--side 320 --scales recompute`
before running `format --frigate`; bundled scales are 640-only. In the Frigate model
config, use `width: 320` and `height: 320` for this graph.

### 5. Custom calibration images (GPU)

Use your own images for ranges. The command prints per-tensor deviation from the bundled
scales; the engine is then built from that non-bundled graph.

```bash
uv sync --extra torch --extra onnx
uv run mdv6 fetch --model rtdetr-c
uv run mdv6 export --model rtdetr-c --precision fp32
uv run mdv6 quantize --model rtdetr-c --calib-dir ./my-images
uv run mdv6 format --onnx artifacts/rtdetr-c_h_c_int8_raw.onnx --format det
uv run mdv6 engine --onnx artifacts/rtdetr-c_h_c_int8_det.onnx --precision int8
```

### 6. Validate a TensorRT engine (CUDA GPU)

```bash
uv run python scripts/eval_engine_accuracy.py   --engine artifacts/rtdetr-c_h_c_int8.trt   --images-list /tmp/val65.txt   --labels-dir ~/Code/pytorch-wildlife-onnx/data/md_ft/_raw/cct/labels

uv run python scripts/compare_latency.py   --engine artifacts/rtdetr-c_h_c_int8.trt   --engine ~/Code/pytorch-wildlife-onnx/poc/output/qrtdetr/trt/H_c_rtx5090.engine
```

## Repository layout

```
src/mdv6/          package: cli, errors, paths, registry, fetch, build (orchestrator)
src/mdv6/{export,quant,format,trt,models,calib,scales}/   stages and committed data
                   models/yolov9 is a documented placeholder; models/yolov10
                   dispatches to the separate AGPL-3.0 yolov10/ distribution
                   (fp32 export only, see docs/yolov10.md)
tests/             unit tests (CPU, no network)
docker/            CPU export image, pinned TensorRT build image (26.01)
scripts/           authoring and GPU diagnostics (parity, accuracy, latency, engines)
docs/              architecture, pipeline, quantization, formats, reproducibility, engine
```

## Licensing

This package (`mdv6`) is Apache-2.0. The YOLOv10 exporter in `yolov10/` is a separate
AGPL-3.0 distribution (its own `LICENSE`). Weights are downloaded from Zenodo, never
committed: `MDV6-apa-rtdetr-*` are Apache-2.0, `MDV6-yolov10-c` is AGPL-3.0.
Calibration images come from LILA (CDLA-Permissive-1.0, never committed).
See [NOTICE](NOTICE).
