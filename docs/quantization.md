# Quantization

v1 ships one INT8 design: `H_c` (`int8_hybrid_conv_bb_blanket_ri_int8zp`). It is
declarative data in `src/mdv6/quant/scheme.py`; the rewriter is scheme-agnostic so a
future arm is a new dataclass instance, not a code path.

## The design

| property | value |
|---|---|
| quantized ops | `Conv` everywhere; `Add` and `MaxPool` only under `/model/backbone/` |
| `Add` rule | residual only: at least two runtime float operands |
| excluded paths | `dec_score_head`, `dec_bbox_head`, `enc_score_head`, `enc_bbox_head`, `query_pos_head` |
| placement | `region_input` |
| activation grid | int8, zero point 0, per-tensor |
| weight scales | per-tensor |
| calibrator | `max_abs` |
| opset | 21 |
| selected ops (`-c` / `-e`) | 66 / 170 (57 Conv + 8 Add + 1 MaxPool / 136 + 33 + 1) |
| emitted pairs | 61 Q, 118 DQ / 165 Q, 301 DQ |
| raw quantized graph | 951 / 2121 nodes, inputs `images`, outputs `pred_logits`/`pred_boxes` |
| formatted `det` | 984 / 2154 nodes, output `det` `[1,300,6]` |
| formatted `v9` | 1030 / 2200 nodes, output `v9` `[1,7,300]` |

The DQ count is `Q + Conv weights` (118 = 61 + 57; 301 = 165 + 136). Biases stay float32:
TensorRT's parser rejects INT32 bias and a float bias is valid because both DQ outputs are
float.

### Why 66 selected but 61 quantizers

A Q/DQ pair is emitted per **tensor edge entering the int8 region**, shared by every
consumer — not per selected node. On `-c`, nine selected ops (the stem shortcut conv, five
input projections that read an already-quantized level, three CSP `conv2` branches)
consume only tensors an earlier selected op already quantized, while four residual `Add`s
each consume two fresh tensors: 66 − 9 + 4 = 61. `-e`: 170 selected → 165 edges. This is
documented in `quant/qdq.py` and encoded in the structural gate, not left as an accident.

### Region-input placement

```
producer (fp32) --Q--> int8 --DQ--> fp32 --> Conv -> BN -> SiLU -> Add --> Q ...
```

A pair sits where a tensor *enters* the region or leaves it (a graph output, or a consumer
outside the scheme's scope). A block's norm and activation therefore stay inside the int8
region — the shape TensorRT fuses — and a quantized node's own output is not rounded again
unless it crosses the boundary.

## Scale artifacts

`src/mdv6/scales/rtdetr-{c,e}_h_c_int8.json` (`format: mdv6-scales/1`) contains:

* grid: bits, zero point, activation/weight types and layouts, calibrator;
* `base`: file name and SHA256 of the FP32 graph the scales were derived for;
* `calibration`: kind, manifest hash, and the 200 image paths + SHA256;
* `activation`: tensor name → scale (61 / 165);
* `weight`: initializer name → scale (57 / 136);
* `skipped`: tensors calibration zeroed or found non-finite (empty for both shipped sets).

Keys are ONNX **tensor** names (e.g. `/model/backbone/res_layers.0/blocks.0/act/Relu_output_0`,
`onnx::Conv_2091`), not module paths — which is why the FP32 export gate pins node names,
and why the base graph's SHA is part of the artifact.

## Calibration set

`src/mdv6/calib/manifest.json` commits 200 provider paths, SHA256, provider and licence —
no image bytes. Mirrors in order: Azure, GCP, AWS (`data.source.coop`).

Composition: **100 animal / 40 empty** (50 night, 60 small, 50 large animal; 10 night / 30
day empty), deterministic seed 20261207, one frame per sequence, max 6 per country.

Deviation from the plan's 70/10/5/15: LILA WCS excludes images containing humans from the
data files, and vehicle (motorcycle) images are absent from the unzipped mirror (20/20
sampled paths returned 404). Frames were reallocated, not fabricated; the manifest records
the deviation. Human/vehicle heads are outside the quantized region, so the effect is on
shared backbone ranges only.

**Why 200 and not 100.** The first committed set had 100 frames. Its `max_abs` ranges were
set by single outliers: several activations were 1.4–1.6× the reference ranges, others
0.7×, and the real int8 engine scored 0.7869 AP50 against a 0.8149 gate. A controlled
substitution of the reference scales (capping over-ranges, raising under-ranges, or
replacing all) moved the engine to 0.809–0.823, so the problem was range estimation, not
the graph. Recalibrating on 200 frames gave 0.8203/55 hits; 400 gave 0.8186/55 (within
build noise). The 200-frame set is shipped, the 100-frame set is superseded, and the
round trip `--scales recompute` must reproduce the 200-frame artifacts exactly.

```bash
mdv6 fetch-calib                 # 200 images, SHA256-verified, no-op when warm
mdv6 quantize --model rtdetr-c --scheme h_c --scales bundled
mdv6 format --onnx artifacts/rtdetr-c_h_c_int8_raw.onnx --format det
```

`quantize` emits the raw QDQ graph; `format` owns `det`/`v9`. The converter is never
inside the int8 region.

## Reproducibility

Layers 1 and 2 are required to agree **exactly**:

* `--scales bundled` reads the committed JSON — offline, byte-stable;
* `--scales recompute` calibrates from the committed 200 images and compares the result
  with the committed JSON; any difference raises `VerificationError` (exit 3). A test
  enforces this for both variants.

`--calib-dir DIR` is layer 2b: custom images, per-tensor deviation from bundled printed,
engine sidecar marked non-bundled. Exact equality is not promised there.

## Measured records (2026-12-07, RTX 5090, TensorRT 10.14.1)

| check | `-c` | `-e` |
|---|---|---|
| raw quantized structure | 951 / 61 / 118 | 2121 / 165 / 301 |
| formatted `det` structure | 984 / 61 / 118 | 2154 / 165 / 301 |
| formatted `v9` structure | 1030 / 61 / 118 | 2200 / 165 / 301 |
| recompute vs bundled | identical | identical |
| engine animal AP50 (65-image CCT subset) | **0.8203** | **0.8402** |
| animal hits @0.25 (unique GT) | 55 / 57 | 55 / 57 |
| engine convs consuming int8 | 53 / 53 | 132 / 132 |
| latency (paired, 5 blocks, GPU Compute Time median) | 0.6512 ms | 1.677 ms |
| ORT int8 animal AP50, same graph (old proxy, not a gate) | 0.8220 | 0.8482 |
| prototype FP32 `_640` reference, same scorer | 0.7974 | — |
| activation scale deviation vs prototype WCS (100-frame set) | median 10.2 %, max 59.9 % | median 8.9 %, max 200.2 % |
| weight scales vs prototype | identical | identical |

**ORT is not a faithful int8 proxy.** Profiling the ONNX Runtime session showed 22
`QLinearConv` and 70 float `Conv` nodes, with 242 `DequantizeLinear` nodes left in the
graph: most convolutions ran float after dequantization. ORT is useful as a quick check
that a calibration set is not broken, but only the engine exercises the whole int8 region
(53/53 and 132/132 convolutions consuming int8 on SM 120). The stage-3 log entry that
reported ORT as the accuracy signal is corrected by the stage-4 entry.

Per-tensor deviations from the WCS scales remain large because `max_abs` is outlier
sensitive; the shipped ranges are the 200-frame estimate, not a copy of the reference
ranges, and the engine gate is the evidence that they are adequate on this subset.
