# Architecture

`mdv6` turns a MegaDetector v6 checkpoint into a TensorRT engine through a sequence of
file-to-file stages. This document states the invariants; [pipeline.md](pipeline.md)
walks the commands.

## 1. Scope

- **v1 target:** RT-DETR `rtdetr-c` and `rtdetr-e`, int8 `H_c` scheme and fp16.
- **Shipped quantization:** `int8_hybrid_conv_bb_blanket_ri_int8zp` — Conv (all),
  residual-only `Add` and the backbone `MaxPool`, excluding the five detection heads,
  int8 zero-point activations on a per-tensor grid, per-tensor weights, `region_input`
  placement, no backbone folding, `max_abs` calibration, opset 21.
- **Out of scope for v1:** training, fine-tuning, low-bit quantization, a service or
  inference SDK, and claims that an engine is portable between GPUs.

YOLOv9/v10 are registered as `implemented=False`: they exist in the registry and the CLI
so the surface is already shaped for them, and they fail with an explanation instead of
a traceback. Their intended contracts and the specific blockers (no PyTorch source graph,
MD5-only pin, different output contract) are recorded in [models.md](models.md). No
speculative abstraction beyond `ModelSpec` is built for them.

## 2. Design principles

1. **Stages are pure functions on files.** Each stage reads artifacts and writes
   artifacts; it never reaches into another stage's internals. That is what makes
   `--resume`, partial runs and independent tests possible.
2. **The graph is the contract, not the code.** Every stage has a structural gate —
   node counts, dtypes, shapes, hashes — that fails loudly on drift. Silent success is
   the failure mode being engineered out.
3. **Committed scales beat recomputed scales.** The repo ships the derived `H_c` scale
   tables. `--scales bundled` is the default and is bit-identical to `--scales
   recompute` on the committed calibration set.
4. **Quantization is data, not code.** A scheme is a declarative `QuantScheme`; adding
   one must not touch the rewriter.
5. **Everything that costs a GPU is opt-in and labelled.** CPU-only is the default path.
6. **Attribute loudly.** The model definition is a rewrite of `rtdetrv2_pytorch`; the
   weights are MegaDetector's. Both are named in source headers and in `NOTICE`.

## 3. Stage graph

```
 fetch ──checkpoint.pth──▶ export ──base.onnx──▶ quantize ──raw.onnx──▶ format ──det/v9.onnx──▶ engine
   │                        │                    │  ▲                     │                        │
   │                        └── contract.fp32.json│  └── scales/*.json    └── converter + sidecar  └── engine.trt
   │                               (gate)         │     (bundled/recomputed)                        + sidecar
   └── cache/checkpoints/                          └── calib images (optional)
```

| stage | module | consumes | produces | gate |
|---|---|---|---|---|
| fetch | `fetch.py` | registry spec | `cache/checkpoints/<file>` | SHA256 + size |
| export | `export/` | checkpoint | raw ONNX, contract | node-name set, shapes, dtypes |
| quantize | `quant/` | raw ONNX + scheme + scales | raw QDQ ONNX + sidecar | 951/61/118 (`-c`), 2121/165/301 (`-e`), raw two-output IO, no quantizer under an excluded path |
| format | `format/` | raw ONNX (fp32/fp16/QDQ) | `det`/`v9`/`raw` ONNX + sidecar | single output, family-identified, Q/DQ preserved, converters and input preprocessor unquantized |
| engine | `trt/` | formatted or raw ONNX | engine + sidecar + layer table + log | engine loads; sidecar hashes match; 100 % int8-input convolutions |
| verify | `scripts/parity_check.py` | torch/ONNX/engine | report | max abs error, detection-set agreement |

`mdv6 build` is only an orchestrator: it runs the stages in order and skips a stage when
its output already exists and is current, keyed by the input artifact's SHA256.

## 4. Modules

```
src/mdv6/
├── cli.py          argparse-only command surface; all commands registered
├── errors.py       typed exceptions -> stable exit codes
├── paths.py        cache/artifact resolution (env-overridable, no global state)
├── registry.py     ModelSpec registry: pins, sizes, licence, implemented flag
├── fetch.py        Zenodo download, SHA256, atomic cache
├── export/         torch -> ONNX (canonical raw graph), contract capture/assert
├── format/         det/v9 converters, input preprocessor, family adapters, gate, sidecar
├── contracts/      committed structural fingerprints of the reference FP32 graphs
├── parity.py       torch-vs-ONNX numeric and detection-set parity (diagnostic)
├── quant/          scheme, selection, calibration, QDQ, scales, gates, pipeline
├── build.py        one-command orchestrator: fetch -> export -> quantize -> format -> engine -> profile
├── trt/            trtexec runner, build, profiling, sidecars, layer audits
├── models/
│   ├── rtdetr/     the RT-DETR rewrite: common layers, backbone, encoder, decoder
│   ├── yolov9/     placeholder build() with the missing-input explanation
│   └── yolov10/    placeholder build() with the missing-input explanation
├── calib/          manifest.json (200 provider paths + SHA256) — no images in git
└── scales/         committed scale artifacts, derived from that calibration set
```

## 5. Artifact contracts

**Base ONNX.** Input `images` `[1,3,640,640]` float32, outputs `pred_logits`
`[1,300,3]` and `pred_boxes` `[1,300,4]` (normalized cxcywh). The reference FP32 graphs
are 772 nodes (`-c`, SHA256 `d25ec0cf…f810e`) and 1655 nodes (`-e`, SHA256
`e36e744c…6caf`). With torch pinned to 2.15.0 the rewrite reproduces both files **byte
for byte**; the gate itself requires node-name, op and IO equality, not byte equality,
because serialisation details may drift with a torch upgrade. The shipped quantized
graph is a different artifact: input `RTDETRimages`, output `det` `[1,300,6]`, produced
by merging the output converter *after* quantization.

**Raw quantized ONNX.** 951 (`-c`) / 2121 (`-e`) nodes, 61/118 and 165/301 Q/DQ,
opset 21, inputs `images` and outputs `pred_logits`/`pred_boxes`; no converter. The
selected set is 66/170 nodes and 61/165 quantizers are emitted — Q/DQ is per tensor edge,
explained in `quant/qdq.py`.

**Formatted ONNX.** One output: `det` `[1,300,6]` (984/2154 nodes) or `v9` `[1,7,300]`
(1030/2200 nodes). Q/DQ counts are identical to the raw graph; converter nodes are float
and sit after the quantized region. Optional input wrapping (`--input-uint8`,
`--input-nhwc`) prepends a float `Cast`/`Transpose`/`Div` chain before the first
quantizer, so an NVR can pass raw uint8 NHWC frames and the preprocessing runs on the
GPU; it is bit-identical to the canonical float NCHW path. A `mdv6-format/2` sidecar
records input hash, family, format, converter version, the wrapped input contract and
output hash. `det` is numerically pinned to the pre-format reference outputs; `v9` is
pinned to a legacy-converter golden fixture.

**Scales JSON.** Ranges keyed by ONNX tensor name, int8 activations with zero-point,
per-tensor weights, `max_abs` rule. Generated only from the committed calibration set and
byte-identical when recomputed; see [quantization.md](quantization.md).

**Engine sidecar.** Written next to every engine: ONNX SHA256, engine SHA256 and size,
container image and digest, TensorRT version, GPU name/compute capability/SM, driver,
build flags and trtexec arguments, workspace, build timestamp and wall time, and the
latency block when profiling ran. A layer table (``--exportLayerInfo``) and the trtexec
transcript sit beside it. An engine without a sidecar is invalid, because an engine is a
per-GPU artifact and portability is explicitly not claimed. Inspect reports the fraction
of convolutions **consuming** int8 codes; writing int8 is not the metric (a fused
int8-conv/fp16-add writes FP16 while consuming int8).

## 6. Reproducibility layers

| layer | command | needs | guarantee |
|---|---|---|---|
| 1 | `quantize --scales bundled` + `format det` | nothing | byte-stable raw graph and det graph; the default |
| 2 | `fetch-calib` + `--scales recompute` | 200 images, network once | **identical** to layer 1; enforced by test |
| 2b | `--calib-dir DIR` | user images | deviation is printed; engine sidecar is marked non-bundled |
| 3 | `build` from a bare clone | network + GPU | full rebuild of every artifact: raw QDQ, formatted graph, engine + sidecar + profile |

Layers 1 and 2 must agree exactly. Drift there is a bug in the calibrator or an unpinned
dependency, never an acceptable tolerance. `docs/reproducibility.md` (stage 3) maps each
README claim to the layer it rests on.

## 7. Error model

Expected failures raise a subclass of `Mdv6Error` carrying a stable `ExitCode`. The CLI
prints one line on stderr and exits with that code; unexpected exceptions keep their
traceback because they are bugs. The codes are part of the interface and are tested.

## 8. Testing layers

| layer | content | CI |
|---|---|---|
| unit | registry, fetch, paths, CLI parsing, scheme selection, scale round-trip, engine naming, timing parser, sidecar hashes, layer audit, v9 golden, family identification | yes |
| contract | node-name set / shapes vs committed reference (unit tests) | yes |
| contract | real export vs the committed contract (needs torch + checkpoint) | local only |
| parity | torch vs ONNX on a few images | yes (CPU) |
| parity / accuracy | ONNX vs engine, engine AP50 | no — GPU scripts, run by hand |
| build | real engine + sidecar + 5-block profile | no — needs GPU + Docker |
| format | det parity vs frozen reference, v9 vs legacy golden, Q/DQ preservation, uint8 NHWC vs float NCHW equivalence | local artifact tests skipped in CI |
| accuracy | mAP on labelled data | not shipped |

Parity is deliberately a script, not a pipeline stage: the pipeline never blocks on it,
and a human runs it when changing the model rewrite or the quantizer.

## 9. Attribution

`rtdetrv2_pytorch` (Apache-2.0) is reimplemented, not vendored; module and state_dict
names match upstream so published checkpoints and scale tables apply. Weights come from
Zenodo 15398270 (Apache-2.0), downloaded never committed. Calibration images come from
LILA WCS (CDLA-Permissive-1.0), referenced by path and hash, never committed. `NOTICE`
records all of it.
