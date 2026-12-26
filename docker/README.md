# Docker images

Two images, deliberately separate so the CPU path never pulls a 10 GB GPU base image.

| image | file | use |
|---|---|---|
| `mdv6-export` | `Dockerfile.export` | fetch, export, quantize, verify — CPU only |
| `mdv6-trt` | `Dockerfile.trt` | `mdv6 engine` / `mdv6 build` — pinned TensorRT + CUDA |

`mdv6-export` is published to GHCR on every push to `main` (tagged with the
package version from `pyproject.toml`, the commit SHA, and `latest`):

```bash
docker run --rm ghcr.io/lansing/mdv6-export:0.2.0 --help
# or build it yourself:
docker build -f docker/Dockerfile.export -t mdv6-export .

docker run --rm \
  -v mdv6-cache:/root/.cache/mdv6 \
  -v "$PWD/artifacts:/artifacts" \
  ghcr.io/lansing/mdv6-export:0.2.0 fetch --model rtdetr-c
```

`mdv6-trt` is **not** published: the right TensorRT base depends on the end
user's CUDA/driver stack, so build it locally from `Dockerfile.trt`.

Engine builds additionally need:

```bash
docker run --rm --gpus all \
  -v mdv6-cache:/root/.cache/mdv6 \
  -v "$PWD/artifacts:/artifacts" \
  mdv6-trt engine --onnx /artifacts/rtdetr-c_h_c_int8.onnx --precision int8
```

Or, on the host, one command from a clean checkout:

```bash
uv run mdv6 build --model rtdetr-c --precision int8
```

The TensorRT tag is part of the reproducibility contract: engines record the TRT
version in their sidecar, and latencies are never compared across tags.

Both entrypoints are wired to the implemented stages. Engine builds run through
`mdv6 build`/`mdv6 engine` with the pinned `26.01-py3` image (SM 120 needs it; the
sidecar records the tag and digest). See `docs/engine.md`.
