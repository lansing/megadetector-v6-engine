# Engines

TensorRT engines are **per-GPU binaries**. An engine built on an RTX 5090 (SM 120) will
not run on a 2080 Ti (SM 75), and an engine built under one TensorRT version can select
different kernels under another. Nothing in this repository ships a prebuilt engine; v1
builds locally and records provenance so a wrong engine is detectable instead of silently
slow or wrong.

## One command

```bash
mdv6 build --model rtdetr-c --precision int8      # fetch -> export -> quantize -> format det -> engine -> profile
mdv6 build --model rtdetr-c --precision fp16      # no calibration step
```

The int8 path reuses the FP32 export and the committed scales; the fp16 path exports the
float graph and builds with `--fp16` only. Existing artifacts are reused unless `--force`
is passed. Every stage's input is verified before use: checkpoint SHA256, FP32 contract,
raw quantized structural gate + format gate + scale base hash, and the engine sidecar
written last.

`mdv6 engine --onnx PATH --precision {int8,fp16}` builds a given graph without the
pipeline, e.g. a hand-made variant. The shipped pipeline feeds it the `det` graph from
`mdv6 format`; a raw quantized graph also builds, for consumers doing their own
post-processing. `--docker` forces the container, `--no-docker` the
host binary; the default prefers a host `trtexec` and falls back to Docker.

## Build recipe

| flag | value |
|---|---|
| precision | int8 graph: `--int8 --fp16`; fp16 graph: `--fp16` |
| workspace | `--memPoolSize=workspace:2048` (use 512 for small cards) |
| profiling | `--profilingVerbosity=detailed --exportLayerInfo=<engine>.layers.json` |
| container | `nvcr.io/nvidia/tensorrt:26.01-py3` (TensorRT 10.14.1) |

The container tag is part of the result. The plan originally pinned `24.10-py3`, but that
CUDA/TensorRT generation does not target Blackwell SM 120; the prototype's reference
engines were built with 26.01, so 26.01 is the pinned image. The digest, TRT version,
driver, GPU name, SM, flags, workspace and trtexec arguments are all in the sidecar.

## Sidecar contract

Every engine is written together with three siblings:

```
rtdetr-c_h_c_int8.trt              engine
rtdetr-c_h_c_int8.trt.json         sidecar (mdv6-engine/1)
rtdetr-c_h_c_int8.trt.layers.json  trtexec layer table
rtdetr-c_h_c_int8.trt.build.log    full trtexec transcript
```

The sidecar records ONNX SHA256, engine SHA256 and size, model/precision, build flags,
container image + digest, TensorRT version, GPU name/compute capability/SM/driver, build
wall time, and the latency block when profiling ran. `mdv6 inspect --engine` refuses an
engine without a sidecar and warns when the current GPU differs from the recorded one.

## Inspection

`mdv6 inspect --onnx` counts nodes, Q/DQ, quantizers per region and flags quantizers under
excluded paths. `mdv6 inspect --engine` reads the layer table and reports the number that
matters: **convolutions consuming int8 codes**, not writing int8. A fused
`int8 conv -> fp16 residual add` writes FP16 while consuming int8, so output-dtype
classification understates int8 execution; input dtype is the honest metric.

Measured on the 5090 (2026-12-07):

| engine | layers | convs | int8-input convs | int8-output convs | Reformat | Scale |
|---|---|---|---|---|---|---|
| `rtdetr-c_h_c_int8.trt` | 254 | 53 | 53 (100 %) | 25 | 0 | 0 |
| `rtdetr-e_h_c_int8.trt` | 483 | 132 | 132 (100 %) | 108 | 0 | 0 |

All convolutions in the quantized region consume int8 codes; no dequant residue is left
visible on SM 120 (`Reformat`/`Scale` are a Turing relayout cost).

## Latency protocol

`scripts/compare_latency.py` (and `mdv6 build`'s profile step) measure:

* five blocks, engine order reversed each block when comparing two engines;
* `--iterations=1000 --warmUp=1000 --useSpinWait`, loaded from the saved engine;
* metric = **GPU Compute Time median**, not trtexec's `Latency` line;
* report median of the five block medians, min/max, and CoV.

Paired run, 2026-12-07, RTX 5090, TRT 26.01, same session:

| engine | median | min–max | CoV |
|---|---|---|---|
| `rtdetr-c_h_c_int8.trt` | **0.6521 ms** | 0.6512–0.6523 | 0.06 % |
| prototype `H_c_rtx5090.engine` | 0.6533 ms | 0.6533–0.6543 | 0.06 % |

Ratio 1.002× (+0.2 %), inside the acceptance tolerance of 2 %. Engine numbers are only
comparable inside one session: rebuilds of the same graph pick different tactics, and
cross-session AP differences up to ~0.016 have been observed.

## Accuracy

The real int8 measurement is the engine, not ONNX Runtime. On the 65-image CCT subset,
same scorer as the prototype:

| engine | animal AP50 | animal hits @0.25 |
|---|---|---|
| prototype `H_c` int8 (WCS scales) | 0.8145 | 54/57 |
| shipped `rtdetr-c_h_c_int8.trt` (open 200-image scales) | **0.8203** | 55/57 |
| shipped `rtdetr-e_h_c_int8.trt` | **0.8402** | 55/57 |

Gate: within 0.01 AP50 of 0.8149 and at least 51/57 animals → pass. ORT had reported 0.8220
for the same `-c` graph, but ORT only fused 22 of 57 convolutions into `QLinearConv`; the
rest ran as float Conv after DequantizeLinear. Treat ORT as a calibration-set smoke test,
never as an engine accuracy prediction (see `docs/quantization.md`).

## Small cards

`mdv6 engine --workspace-mib 512` builds the `-c` int8 engine successfully on the 5090
(size 27.5 MB). The production plan's 4 GB-card claim was previously proven on an A400;
that hardware was not available for this run, so the 512 MiB flag combination is verified
but the A400 result is cited, not re-measured.

## What makes an engine invalid

* no sidecar, or a sidecar whose engine/ONNX hash or size does not match;
* a GPU/SM mismatch (inspect warns; the engine may still load if TRT supports the target,
  but the latency/accuracy claim no longer applies);
* a sidecar from a different TensorRT version than the one on the host;
* a quantized graph whose raw/format structural gate failed before the build (the build
  never runs).

`mdv6 inspect --engine` and `mdv6 verify` enforce the first.
