# Reproducibility

Three layers (plus one variant). "Reproducible" means different things to different users;
this document states which claim rests on which layer.

## Layer 1 — instant, offline, exact

```bash
mdv6 fetch --model rtdetr-c
mdv6 export --model rtdetr-c --precision fp32
mdv6 quantize --model rtdetr-c --scheme h_c --scales bundled
```

* Needs network once for the checkpoint (SHA256-pinned); no GPU, no images.
* `quantize` reads the committed scale artifact and the committed FP32 contract.
* Guarantee: the FP32 graph is structurally (and, with the pinned torch, byte-) identical
  to the reference; the quantized graph has exactly the published structure; the same
  inputs produce the same graph bytes across runs on the same platform family.

This is the default path and the answer for anyone who only wants an engine.

## Layer 2 — recompute the scales from the committed calibration set

```bash
mdv6 fetch-calib                                   # 100 images, per-file, SHA256-verified
mdv6 quantize --model rtdetr-c --scheme h_c --scales recompute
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
mdv6 build --model rtdetr-c --precision int8   # stage 4
```

Needs network (checkpoint) and a GPU (engine). Until stage 4 lands, the equivalent is
`fetch → export → quantize` as above.

## What is pinned, and why

| artifact | pin | check |
|---|---|---|
| checkpoint | SHA256 in `registry.py` | verified on every cache hit and download |
| FP32 graph | node-name/op/IO contract in `src/mdv6/contracts/*.json` | `mdv6 export` asserts it (and currently reproduces the reference bytes) |
| quantized graph | 984/61/118 (`-c`), 2154/165/301 (`-e`) | `quant/check.py`, exit 3 on mismatch |
| scales | JSON with base SHA, 100 image hashes | recompute must be identical |
| calibration images | per-file SHA256 manifest | `fetch-calib` fails loudly on any mismatch |
| engine | sidecar with ONNX SHA, TRT version, GPU | stage 4 |

torch is pinned to 2.15.0 because ONNX node naming is exporter behaviour; the contract gate
compares names, so a torch upgrade should fail the gate rather than silently re-key the
scales.

## Calibration data reality

The manifest commits **80 animal + 20 empty** WCS images, not the plan's 70/10/5/15. Human
images are excluded from the WCS data files (privacy), and vehicle images are absent from
the public unzipped mirror. The deviation is stated in the manifest and in
[quantization.md](quantization.md). Images are never committed; users fetch individual
blobs from Azure → GCP → AWS. The AWS mirror is reachable at `data.source.coop` (the
`*.s3.amazonaws.com` hostname fails certificate validation, so it is not used).

## Accuracy evidence

On 10 real CCT images, torch vs ONNX FP32 agrees to `allclose(atol=1e-4, rtol=1e-5)` with
identical detections (IoU 1.0000). On the 65-image CCT subset, the shipped int8 graphs score
0.8220 (`-c`) and 0.8482 (`-e`) animal AP50 with 54/57 and 56/57 unique animal hits at 0.25;
the same scorer gives 0.7974 on the prototype's FP32 graph. The production plan's gate
(within 0.01 of 0.8149, ≥51/57) is met numerically, but it is defined on a TensorRT engine:
the engine re-score is a stage-4 acceptance item.

Parity is a diagnostic script, not a pipeline stage:
`scripts/parity_check.py` (torch vs ONNX) and `scripts/eval_accuracy.py` (labelled data).
Neither runs in CI; both are run by hand when the model, quantizer or calibration set
changes.
