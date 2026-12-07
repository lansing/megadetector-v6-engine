# Reproducibility

Three layers (plus one variant). "Reproducible" means different things to different users;
this document states which claim rests on which layer.

## Layer 1 — instant, offline, exact

```bash
mdv6 fetch --model rtdetr-c
mdv6 export --model rtdetr-c --precision fp32
mdv6 quantize --model rtdetr-c --scheme h_c --scales bundled
mdv6 format --onnx artifacts/rtdetr-c_h_c_int8_raw.onnx --format det
```

* Needs network once for the checkpoint (SHA256-pinned); no GPU, no images.
* `quantize` reads the committed scale artifact and the committed FP32 contract;
  `format` merges the converter after Q/DQ.
* Guarantee: the FP32 graph is structurally (and, with the pinned torch, byte-) identical
  to the reference; the raw quantized graph has exactly the published structure (951/61/118
  and 2121/165/301); the formatted graph has 984/2154 (`det`) or 1030/2200 (`v9`) nodes;
  the same inputs produce the same graph bytes across runs on the same platform family.

This is the default path and the answer for anyone who only wants an engine.

## Layer 2 — recompute the scales from the committed calibration set

```bash
mdv6 fetch-calib                                   # 200 images, per-file, SHA256-verified
mdv6 quantize --model rtdetr-c --scheme h_c --scales recompute
mdv6 format --onnx artifacts/rtdetr-c_h_c_int8_raw.onnx --format det
```

* Guarantee: **byte-identical scales** to the bundled artifact. Enforced by a test and by
  the command itself (a difference raises `VerificationError`, exit 3, and never silently
  ships a second set of numbers).
* Calibration is optional; running it is a reproduction, not an approximation.
* Both layers produce the same quantized graph because the QDQ rewrite is deterministic
  given the scales and the base graph.

## Layer 2b — custom calibration

```bash
mdv6 quantize --model rtdetr-c --scheme h_c --calib-dir ./my-images
```

Exact equality cannot be promised for user images. The command prints the per-tensor
relative deviation against the bundled scales, and the sidecar (`<engine>.onnx.json`) marks
the ranges as non-bundled. This is for production ranges, not for reproducing the shipped
artifact.

## Layer 3 — full rebuild from a bare clone

```bash
git clone … && cd megadetector-v6-engine
uv sync --extra torch
mdv6 build --model rtdetr-c --precision int8
```

Needs network (checkpoint) and a GPU, plus Docker with the NVIDIA container toolkit
(the pinned TensorRT image is the runner). It rebuilds the FP32 contract gate, the raw int8 structural gate, the formatted det graph,
the engine, its sidecar and a five-block latency profile. Measured on a clean artifacts
directory: 31.8 s with a warm checkpoint cache, steps `export, quantize, format, engine`;
51 s including profiling.

## What is pinned, and why

| artifact | pin | check |
|---|---|---|
| checkpoint | SHA256 in `registry.py` | verified on every cache hit and download |
| FP32 graph | node-name/op/IO contract in `src/mdv6/contracts/*.json` | `mdv6 export` asserts it (and currently reproduces the reference bytes) |
| raw quantized graph | 951/61/118 (`-c`), 2121/165/301 (`-e`) | `quant/check.py`, exit 3 on mismatch |
| formatted graph | `det` 984/2154, `v9` 1030/2200; Q/DQ preserved | `format/check.py`, exit 3 on mismatch |
| scales | JSON with base SHA, 200 image hashes | recompute must be identical |
| calibration images | per-file SHA256 manifest | `fetch-calib` fails loudly on any mismatch |
| engine | sidecar with ONNX SHA, engine SHA/size, TRT version/digest, GPU/SM/driver, flags, profile | `mdv6 inspect --engine`; hash/size must match |

torch is pinned to 2.15.0 because ONNX node naming is exporter behaviour; the contract gate
compares names, so a torch upgrade should fail the gate rather than silently re-key the
scales. TensorRT is pinned by container tag and the sidecar records the image digest; an
engine is valid only with its sidecar, on the GPU family it was built for.

## Calibration data reality

The manifest commits **100 animal + 40 empty** WCS images (200 frames), not the plan's
70/10/5/15. Human images are excluded from the WCS data files (privacy), and vehicle
images are absent from the public unzipped mirror. The deviation is stated in the manifest
and in [quantization.md](quantization.md). The set was doubled from 100 when the first
engine accuracy run failed: with 100 frames `max_abs` was outlier-dominated and the engine
scored 0.7869 AP50; with 200 it scored 0.8203 and passed. Images are never committed; users
fetch individual blobs from Azure → GCP → AWS. The AWS mirror is reachable at
`data.source.coop` (the `*.s3.amazonaws.com` hostname fails certificate validation, so it
is not used).

## Accuracy evidence

On 10 real CCT images, torch vs ONNX FP32 agrees to `allclose(atol=1e-4, rtol=1e-5)` with
identical detections (IoU 1.0000). On the 65-image CCT subset the shipped **TensorRT
engines** score 0.8203 (`-c`) and 0.8402 (`-e`) animal AP50 with 55/57 unique animal hits
at 0.25; the prototype's `H_c` engine scores 0.8145/54 under the same harness, and the
prototype's FP32 graph 0.7974. The plan's gate (within 0.01 of 0.8149, ≥51/57) passes.
The `-e` figure moved from 0.8428 in the previous build session; both are the same graph
and within engine-build variance, and the gate is unchanged.

ONNX Runtime is not used as the accuracy gate: a session profile showed only 22
`QLinearConv` nodes and 70 float `Conv` nodes (242 `DequantizeLinear` left in the graph),
so most convolutions ran float after dequantization. ORT remains useful for catching a
broken calibration set cheaply; the engine is the real int8 measurement.

Parity and accuracy are diagnostic scripts, not pipeline stages:
`scripts/parity_check.py` (torch vs ONNX), `scripts/eval_accuracy.py` (ONNX on labelled
data), `scripts/eval_engine_accuracy.py` (engine + optional ONNX parity),
`scripts/compare_latency.py` (paired five-block timing). None runs in CI; all are run by
hand when the model, quantizer, format converter, calibration set or engine recipe
changes. The `det` converter is pinned to frozen reference detections
(`tests/fixtures/rtdetr-{c,e}_det_reference.npz`); `v9` is pinned to a golden fixture
generated from the legacy converter.
