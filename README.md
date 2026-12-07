# megadetector-v6-engine

Reproducible export of MegaDetector v6 to ONNX and TensorRT, with the `H_c` int8
quantization (Conv + backbone `Add`/`MaxPool`, per-tensor, zero-point, `region_input`
placement) and an fp16 path. RT-DETR `-c` and `-e` first; YOLOv9/v10 are registry
placeholders.

> **Status: stage 1 of 5 — skeleton + checkpoint fetch.**
> `mdv6 fetch` is implemented and tested. `export`, `quantize`, `fetch-calib`, `engine`,
> `build`, `inspect` and `verify` are registered in the CLI and fail with a one-line
> "not implemented yet" message and exit code 5.

## Requirements

- Python 3.11 (pinned in `.python-version`)
- [uv](https://docs.astral.sh/uv/)
- A CUDA GPU only for the TensorRT engine stage; everything else is CPU-only

## Quickstart

```bash
uv sync --extra dev                      # project + lint/test tooling
uv run mdv6 --help                       # full command surface
uv run mdv6 fetch --model rtdetr-c       # 322 MB, SHA256-verified, cached
uv run mdv6 fetch --model rtdetr-c       # no-op: "already cached"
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

## What each command will do

| command | stage | state |
|---|---|---|
| `fetch` | 1 | implemented |
| `export` | 2 | stub |
| `verify` | 2 | stub |
| `quantize` | 3 | stub |
| `fetch-calib` | 3 | stub |
| `engine` | 4 | stub |
| `build` | 4 | stub |
| `inspect` | 4 | stub |

Stages are pure functions on files and each one owns a structural gate; see
[docs/architecture.md](docs/architecture.md) and [docs/pipeline.md](docs/pipeline.md).

## Repository layout

```
src/mdv6/          package: cli, errors, paths, registry, fetch
tests/             unit tests (CPU, no network)
docker/            CPU export image, pinned TensorRT build image
docs/              architecture and pipeline documentation
```

## Licensing

Code Apache-2.0. Weights are downloaded from Zenodo (Apache-2.0, never committed) and
calibration images from LILA (CDLA-Permissive-1.0, never committed). See [NOTICE](NOTICE).
