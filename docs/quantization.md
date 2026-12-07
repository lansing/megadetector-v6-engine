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
| merged graph | 984 nodes, input `RTDETRimages`, output `det` `[1,300,6]` / 2154 nodes |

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
* `calibration`: kind, manifest hash, and the 100 image paths + SHA256;
* `activation`: tensor name → scale (61 / 165);
* `weight`: initializer name → scale (57 / 136);
* `skipped`: tensors calibration zeroed or found non-finite (empty for both shipped sets).

Keys are ONNX **tensor** names (e.g. `/model/backbone/res_layers.0/blocks.0/act/Relu_output_0`,
`onnx::Conv_2091`), not module paths — which is why the FP32 export gate pins node names,
and why the base graph's SHA is part of the artifact.

## Calibration set

`src/mdv6/calib/manifest.json` commits 100 provider paths, SHA256, provider and licence —
no image bytes. Mirrors in order: Azure, GCP, AWS (`data.source.coop`).

Composition: **80 animal / 20 empty** (25 night / 30 small / 25 large animal; 5 night / 15
day empty), deterministic seed 20261207, one frame per sequence, max 6 per country.

Deviation from the plan's 70/10/5/15: LILA WCS excludes images containing humans from the
data files, and vehicle (motorcycle) images are absent from the unzipped mirror (20/20
sampled paths returned 404). Frames were reallocated, not fabricated; the manifest records
the deviation. Human/vehicle heads are outside the quantized region, so the effect is on
shared backbone ranges only.

```bash
mdv6 fetch-calib                 # 100 images, SHA256-verified, no-op when warm
mdv6 quantize --model rtdetr-c --scheme h_c --scales bundled
```

## Reproducibility

Layers 1 and 2 are required to agree **exactly**:

* `--scales bundled` reads the committed JSON — offline, byte-stable;
* `--scales recompute` calibrates from the committed 100 images and compares the result
  with the committed JSON; any difference raises `VerificationError` (exit 3). A test
  enforces this for both variants.

`--calib-dir DIR` is layer 2b: custom images, per-tensor deviation from bundled printed,
engine sidecar marked non-bundled. Exact equality is not promised there.

## Measured records (2026-12-07, RTX 5090 host, CPU-only run)

| check | `-c` | `-e` |
|---|---|---|
| bundled structure | 984 / 61 / 118 | 2154 / 165 / 301 |
| recompute vs bundled | identical | identical |
| ORT int8 animal AP50 (65-image CCT subset) | 0.8220 | 0.8482 |
| animal hits @0.25 (unique GT) | 54 / 57 | 56 / 57 |
| prototype FP32 `_640` reference, same scorer | 0.7974 | — |
| activation scale deviation vs prototype WCS scales | median 10.2 %, max 59.9 % | median 8.9 %, max 200.2 % |
| weight scales vs prototype | identical | identical |

The plan's accuracy gate is defined on a TensorRT engine; until stage 4 builds one, the
ONNX Runtime int8 graph is the available measurement. It passes the numeric part of the
gate (within 0.01 AP50 of 0.8149, ≥51/57 animals); the engine re-score is carried forward.
Large per-tensor scale deviations are expected — `max_abs` ranges are set by single frames —
and the accuracy result shows they are not damaging.
