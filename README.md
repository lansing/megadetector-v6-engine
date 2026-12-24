# megadetector-v6-engine

Reproducible export of MegaDetector v6 to ONNX and TensorRT, with the `H_c` int8
quantization (Conv + backbone `Add`/`MaxPool`, per-tensor, zero-point, `region_input`
placement) and an fp16 path. RT-DETR `-c` and `-e` first; YOLOv9 is a registry
placeholder. YOLOv10-C FP32 export lives in the separate AGPL-3.0 distribution
[`yolov10/`](yolov10/) and is invoked through `mdv6 export --model yolov10-c`.

> **Status: stage 6 of 6 — v1 complete for the RT-DETR family.**
> `build` runs fetch → export → quantize → format → engine → profile in one command;
> engines are written with a provenance sidecar, a layer table and a build log, and
> `inspect` audits int8 kernel coverage. `format` is its own stage: `det` and `v9` are
> single-output graphs you can derive from a raw fp32/fp16 or raw quantized graph.
> YOLOv9 remains a registered placeholder with documented blockers (see
> [docs/models.md](docs/models.md)), and engines are per-GPU artifacts (no prebuilt engine
> is shipped).

## Development

Install the repo's commit hook once per clone so unformatted code never
reaches CI:

```sh
git config core.hooksPath .githooks
```

The hook runs `ruff format --check` and `ruff check` on staged Python
files. Run the default tests with `uv run pytest` (full checkpoint-backed
exports are `acceptance`-marked and excluded; CI runs them separately).

## Requirements

- Python 3.11 (pinned in `.python-version`)
- [uv](https://docs.astral.sh/uv/)
- A CUDA GPU and Docker with the NVIDIA container toolkit only for the TensorRT engine
  stage; everything else is CPU-only

## Quickstart

```bash
uv sync --extra dev                      # project + lint/test tooling
uv run mdv6 --help                       # full command surface
uv run mdv6 fetch --model rtdetr-c       # 322 MB, SHA256-verified, cached
uv run mdv6 fetch --model rtdetr-c       # no-op: "already cached"

# needs the torch extra; asserts node-name parity with the reference graph
uv sync --extra torch
uv run mdv6 export --model rtdetr-c --precision fp32

uv run mdv6 fetch-calib                  # 200 open calibration images, SHA256-verified
uv run mdv6 quantize --model rtdetr-c --scheme h_c --scales bundled
uv run mdv6 format --onnx artifacts/rtdetr-c_h_c_int8_raw.onnx --format det

# needs a GPU + Docker (pinned TensorRT container); builds the engine and profiles it
uv run mdv6 build --model rtdetr-c --precision int8

uv run pytest                            # CPU tests, no network
```

The checkpoint cache defaults to `~/.cache/mdv6` and honours `MDV6_CACHE_DIR`.
Generated artifacts go to `./artifacts` and honour `MDV6_ARTIFACTS_DIR`.

## Exit codes

| code | meaning |
|---|---|
| 0 | success |
| 1 | unexpected error |
| 2 | usage error |
| 3 | verification failed (hash, size, graph contract) |
| 4 | network failure |
| 5 | registered but not implemented yet |

## Commands

| command | stage | state |
|---|---|---|
| `fetch` | 1 | implemented |
| `export` | 2 | implemented (canonical raw fp32/fp16) |
| `verify` | 2 | implemented (torch↔ONNX; engine parity via GPU script) |
| `quantize` | 3 | implemented (raw QDQ; bundled / recompute / custom scales) |
| `format` | 6 | implemented (`det`, `v9`, `raw`; input wrapping; family auto-detect) |
| `fetch-calib` | 3 | implemented |
| `engine` | 4 | implemented (int8/fp16, sidecar, optional profile) |
| `build` | 4 | implemented (fetch → export → quantize → format → engine → profile) |
| `inspect` | 4 | implemented (ONNX graph or engine layer audit) |

Stages are pure functions on files and each one owns a structural gate; see
[docs/architecture.md](docs/architecture.md) and [docs/pipeline.md](docs/pipeline.md).

## Sample workflows

All commands below are implemented. Paths are defaults; the cache and artifact roots
honour `MDV6_CACHE_DIR` / `MDV6_ARTIFACTS_DIR`.

### 1. Raw ONNX only (CPU, no GPU)

For consumers that do their own post-processing and only need the two raw outputs.

```bash
uv sync --extra torch
uv run mdv6 fetch --model rtdetr-c
uv run mdv6 export --model rtdetr-c --precision fp32
# -> artifacts/rtdetr-c_fp32_base.onnx (pred_logits, pred_boxes)
uv run mdv6 inspect --onnx artifacts/rtdetr-c_fp32_base.onnx
```

### 2. INT8 engine from the committed scales (GPU, no calibration download)

The default path: fetch the checkpoint, export, quantize with bundled scales, build and
profile one engine.

```bash
uv sync --extra torch
uv run mdv6 build --model rtdetr-c --precision int8
# -> artifacts/rtdetr-c_h_c_int8.trt + .trt.json + .layers.json + .build.log
uv run mdv6 inspect --engine artifacts/rtdetr-c_h_c_int8.trt
```

`build` reuses existing artifacts; `--force` reruns export, quantization and the build.

### 3. FP16 engine (GPU, no calibration)

```bash
uv sync --extra torch
uv run mdv6 build --model rtdetr-c --precision fp16
```

### 4. `det` or `v9` only (no quantization)

```bash
uv sync --extra torch
uv run mdv6 export --model rtdetr-c --precision fp32
uv run mdv6 format --onnx artifacts/rtdetr-c_fp32_base.onnx --format det
uv run mdv6 format --onnx artifacts/rtdetr-c_fp32_base.onnx --format v9
# -> artifacts/rtdetr-c_fp32_base_det.onnx / ..._v9.onnx
```

`det` is the standard `[1,300,6]` detection tensor. `v9` is the YOLOv9-compatible
`[1,7,300]` layout (`xc,yc,w,h,c0,c1,c2`); non-winning class scores are zero, by design.
See [docs/formats.md](docs/formats.md).

### 4b. NVR-ready input (uint8 NHWC, preprocessing in the graph)

By default the model takes float32 NCHW pixels in 0–1. `--input-uint8` and
`--input-nhwc` prepend the cast, transpose and `/255` to the graph, so an NVR can pass the
decoded frame directly and the work runs on the GPU instead of the host CPU:

```bash
uv run mdv6 format --onnx artifacts/rtdetr-c_h_c_int8_raw.onnx --frigate
# -> artifacts/rtdetr-c_h_c_int8_v9_uint8_nhwc.onnx (input uint8 [1,640,640,3])
```

`--frigate` is shorthand for `--input-uint8 --input-nhwc --format v9`. In Frigate:

```yaml
model:
  model_type: yolo-generic
  width: 640
  height: 640
  input_tensor: nhwc
  input_dtype: int
  path: /models/rtdetr-c_h_c_int8_v9_uint8_nhwc.onnx
```

The wrapped graph is bit-identical to the canonical float NCHW graph on the same pixels.
`--format raw` applies input wrapping without changing the outputs.

### 5. Custom calibration images (GPU)

Use your own images for ranges. The command prints per-tensor deviation from the bundled
scales; the engine is then built from that non-bundled graph.

```bash
uv sync --extra onnx
uv run mdv6 fetch --model rtdetr-c
uv run mdv6 export --model rtdetr-c --precision fp32       # needs the torch extra if not done
uv run mdv6 quantize --model rtdetr-c --calib-dir ./my-images
uv run mdv6 format --onnx artifacts/rtdetr-c_h_c_int8_raw.onnx --format det
uv run mdv6 engine --onnx artifacts/rtdetr-c_h_c_int8_det.onnx --precision int8
```

### 6. Reproduce the committed scales (Layer 2)

```bash
uv run mdv6 fetch-calib                      # 200 images, SHA256-verified
uv run mdv6 quantize --model rtdetr-c --scales recompute
uv run mdv6 format --onnx artifacts/rtdetr-c_h_c_int8_raw.onnx --format det
```

This is required to be byte-identical to the bundled scales; a difference is a hard
verification failure, not a tolerance.

### 7. Validate an engine (GPU)

```bash
uv run python scripts/eval_engine_accuracy.py   --engine artifacts/rtdetr-c_h_c_int8.trt   --images-list /tmp/val65.txt   --labels-dir ~/Code/pytorch-wildlife-onnx/data/md_ft/_raw/cct/labels

uv run python scripts/compare_latency.py   --engine artifacts/rtdetr-c_h_c_int8.trt   --engine ~/Code/pytorch-wildlife-onnx/poc/output/qrtdetr/trt/H_c_rtx5090.engine
```

These are diagnostics, not pipeline stages: they need a GPU, and their numbers are
session-scoped.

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
