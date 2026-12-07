# megadetector-v6-engine

Reproducible export of MegaDetector v6 to ONNX and TensorRT, with the `H_c` int8
quantization (Conv + backbone `Add`/`MaxPool`, per-tensor, zero-point, `region_input`
placement) and an fp16 path. RT-DETR `-c` and `-e` first; YOLOv9/v10 are registry
placeholders.

> **Status: stage 4 of 5 — TensorRT engines, sidecars and accuracy validation.**
> All commands are implemented. `build` runs fetch → export → quantize → engine → profile
> in one command; engines are written with a provenance sidecar, a layer table and a build
> log, and `inspect` audits int8 kernel coverage. On the RTX 5090 the `-c` engine scores
> 0.8203 animal AP50 (55/57) on the 65-image CCT subset and runs in 0.6521 ms — 0.2 % of
> the reference `H_c` engine. Engines are per-GPU artifacts: no prebuilt engine is shipped.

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

## Repository layout

```
src/mdv6/          package: cli, errors, paths, registry, fetch, build (orchestrator)
src/mdv6/{export,quant,trt,models,calib,scales}/   pipeline stages and committed data
tests/             unit tests (CPU, no network)
docker/            CPU export image, pinned TensorRT build image (26.01)
scripts/           authoring and GPU diagnostics (parity, accuracy, latency, engines)
docs/              architecture, pipeline, quantization, reproducibility, engine
```

## Licensing

Code Apache-2.0. Weights are downloaded from Zenodo (Apache-2.0, never committed) and
calibration images from LILA (CDLA-Permissive-1.0, never committed). See [NOTICE](NOTICE).
