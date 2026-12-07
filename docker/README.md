# Docker images

Two images, deliberately separate so the CPU path never pulls a 10 GB GPU base image.

| image | file | use |
|---|---|---|
| `mdv6-export` | `Dockerfile.export` | fetch, export, quantize, verify — CPU only |
| `mdv6-trt` | `Dockerfile.trt` | `mdv6 engine` / `mdv6 build` — pinned TensorRT + CUDA |

```bash
docker build -f docker/Dockerfile.export -t mdv6-export .

docker run --rm \
  -v mdv6-cache:/root/.cache/mdv6 \
  -v "$PWD/artifacts:/artifacts" \
  mdv6-export fetch --model rtdetr-c
```

Engine builds additionally need:

```bash
docker run --rm --gpus all \
  -v mdv6-cache:/root/.cache/mdv6 \
  -v "$PWD/artifacts:/artifacts" \
  mdv6-trt engine --onnx /artifacts/rtdetr-c_h_c_int8.onnx --precision int8
```

The TensorRT tag is part of the reproducibility contract: engines record the TRT
version in their sidecar, and latencies are never compared across tags.

Status: skeletons. The entrypoints are correct; the stages they call land in stages 2–4
of the production plan.
