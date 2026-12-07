# megadetector-v6-engine

Reproducible export of MegaDetector v6 to ONNX and TensorRT, with the `H_c` int8
quantization (Conv + backbone `Add`/`MaxPool`, per-tensor, zero-point, `region_input`
placement) and an fp16 path. RT-DETR `-c` and `-e` first; YOLOv9/v10 are registry
placeholders.

> **Status: stage 5 of 5 — v1 complete for the RT-DETR family.**
> `build` runs fetch → export → quantize → engine → profile in one command; engines are
> written with a provenance sidecar, a layer table and a build log, and `inspect` audits
> int8 kernel coverage. YOLOv9/v10 remain registered placeholders with documented
> blockers (see [docs/models.md](docs/models.md)). A separate output-format step for
> `det`/`v9` is planned as stage 6; today the shipped `det` graph is produced by
> `quantize`, and engines are per-GPU artifacts (no prebuilt engine is shipped).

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
| `export` | 2 | implemented (fp32/fp16, input transforms) |
| `verify` | 2 | implemented (torch↔ONNX; engine parity via GPU script) |
| `quantize` | 3 | implemented (bundled / recompute / custom scales) |
| `fetch-calib` | 3 | implemented |
| `engine` | 4 | implemented (int8/fp16, sidecar, optional profile) |
| `build` | 4 | implemented (fetch → export → quantize → engine → profile) |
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

### 4. Custom calibration images (GPU)

Use your own images for ranges. The command prints per-tensor deviation from the bundled
scales; the engine is then built from that non-bundled graph.

```bash
uv sync --extra onnx
uv run mdv6 fetch --model rtdetr-c
uv run mdv6 export --model rtdetr-c --precision fp32       # needs the torch extra if not done
uv run mdv6 quantize --model rtdetr-c --calib-dir ./my-images
uv run mdv6 engine --onnx artifacts/rtdetr-c_h_c_int8.onnx --precision int8
```

### 5. Reproduce the committed scales (Layer 2)

```bash
uv run mdv6 fetch-calib                      # 200 images, SHA256-verified
uv run mdv6 quantize --model rtdetr-c --scales recompute
```

This is required to be byte-identical to the bundled scales; a difference is a hard
verification failure, not a tolerance.

### 6. Validate an engine (GPU)

```bash
uv run python scripts/eval_engine_accuracy.py   --engine artifacts/rtdetr-c_h_c_int8.trt   --images-list /tmp/val65.txt   --labels-dir ~/Code/pytorch-wildlife-onnx/data/md_ft/_raw/cct/labels

uv run python scripts/compare_latency.py   --engine artifacts/rtdetr-c_h_c_int8.trt   --engine ~/Code/pytorch-wildlife-onnx/poc/output/qrtdetr/trt/H_c_rtx5090.engine
```

These are diagnostics, not pipeline stages: they need a GPU, and their numbers are
session-scoped.

## Repository layout

```
src/mdv6/          package: cli, errors, paths, registry, fetch, build (orchestrator)
src/mdv6/{export,quant,trt,models,calib,scales}/   stages and committed data
                   models/yolov9, models/yolov10 are documented placeholders
tests/             unit tests (CPU, no network)
docker/            CPU export image, pinned TensorRT build image (26.01)
scripts/           authoring and GPU diagnostics (parity, accuracy, latency, engines)
docs/              architecture, pipeline, quantization, reproducibility, engine
```

## Licensing

Code Apache-2.0. Weights are downloaded from Zenodo (Apache-2.0, never committed) and
calibration images from LILA (CDLA-Permissive-1.0, never committed). See [NOTICE](NOTICE).
