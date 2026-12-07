# Pipeline

End-to-end flow of `mdv6`, command by command, with the artifact each step hands to the
next. Invariants and module responsibilities are in [architecture.md](architecture.md).
Stage numbers refer to `docs/planning/PRODUCTION-PLAN.md` (local-only).

## 0. Orientation

```
mdv6 fetch      checkpoint             cache/checkpoints/MDV6-apa-rtdetr-c.pth
mdv6 export     base ONNX + contract   artifacts/rtdetr-c_fp32_base.onnx
                                       artifacts/rtdetr-c_fp32_contract.json
mdv6 quantize   int8 ONNX + sidecar    artifacts/rtdetr-c_h_c_int8.onnx
                                       artifacts/rtdetr-c_h_c_int8.onnx.json
mdv6 engine     engine + sidecar       artifacts/rtdetr-c_h_c_int8.trt
                                       artifacts/rtdetr-c_h_c_int8.trt.json

mdv6 fetch-calib  calibration images   cache/calib/<lila path>
mdv6 build        all of the above, resumably
mdv6 inspect      audit report (no artifact)
mdv6 verify       parity report (no artifact)
```

Nothing outside `cache/` and the artifact directory is written. Both locations are
env-overridable (`MDV6_CACHE_DIR`, `MDV6_ARTIFACTS_DIR`).

## 1. `mdv6 fetch` — checkpoint (implemented)

```bash
mdv6 fetch --model rtdetr-c [--force] [--cache-dir DIR]
```

- URL: Zenodo record 15398270, `MDV6-apa-rtdetr-{c,e}.pth`, Apache-2.0.
- Pin: SHA256 from `registry.py`, checked after download and on every cache hit.
- Atomic: bytes stream to `<name>.part`, are hashed, then renamed. An interrupted
  download never leaves a file that looks valid.
- Warm cache: re-hashes and returns "already cached" without network access.
- Corrupt cache: detected by size or hash and silently replaced.
- `yolov9-c` / `yolov10-c`: exit 5, one-line explanation (no PyTorch source graph).

## 2. `mdv6 export` — checkpoint to ONNX (stage 2)

```bash
mdv6 export --model rtdetr-c --precision fp32 \
  [--input-uint8] [--input-nhwc] [--input-denorm] [--output raw|det|v9] [-o OUT]
```

Builds the rewritten RT-DETR module, loads the checkpoint strictly, fuses the RepVgg
branches via `deploy()`, and traces to ONNX at opset 21. The result is compared to the
committed contract: node names, op types, IO names/dtypes/shapes. With torch pinned to
2.15.0 the `-c` and `-e` files are byte-identical to the reference (`d25ec0cf…` /
`e36e744c…`), which is stronger than the gate requires.

**Transforms are optional and orthogonal.**

| flag | effect | where |
|---|---|---|
| `--input-uint8` | input `uint8`, cast to float in graph | before the stem conv |
| `--input-nhwc` | input `[1,640,640,3]`, permute in graph | before the stem conv |
| `--input-denorm` | input 0–255 float, `/255` in graph | before the stem conv |
| `--output det` | `[1,300,6]` `[x1,y1,x2,y2,conf,cls]` | merged **after** quantization |
| `--output v9` | `[1,7,300]` `[xc,yc,w,h,c0,c1,c2]` | merged **after** quantization |

Ordering is a hard rule: input transforms are part of the graph that gets quantized but
are never selected (the scheme only selects Conv/Add/MaxPool); output transforms are
merged after quantization so their nodes stay float32. Gate: with every transform
enabled, detections must be identical to the untransformed graph.

**Contract gate.** The export writes a contract file (node-name set, op types, IO names
and shapes) and compares it to the committed reference (`772` nodes, SHA256
`d25ec0cf…f810e`). Node-name-set equality is required; byte equality is not.

## 3. `mdv6 quantize` — H_c QDQ insertion (stage 3)

```bash
mdv6 quantize --model rtdetr-c --scheme h_c \
  [--scales bundled|recompute] [--calib-dir DIR] [-o OUT]
```

Selection, in order and each step logged:

1. include `Conv` everywhere;
2. include `Add` only when it is a residual add on the backbone path;
3. include the backbone `MaxPool`;
4. exclude everything under `dec_score_head`, `dec_bbox_head`, `enc_score_head`,
   `enc_bbox_head`, `query_pos_head`.

Ranges: `max_abs` per tensor. `bundled` reads the committed JSON; `recompute` calibrates
from the manifest and must produce a bit-identical table. `--calib-dir` is the custom
path: it prints per-tensor deviation from bundled ranges and marks the eventual engine
sidecar as non-bundled.

**Graph gate:** 984 nodes, 61 `QuantizeLinear`, 118 `DequantizeLinear` (`-c`);
2154 / 165 / 301 (`-e`). Opset 21, int8 activations with zero-point 0, per-tensor weights,
no quantizer under an excluded path. 66 nodes are selected and 61 quantizers emitted
because Q/DQ is per tensor edge, shared by consumers — see
[quantization.md](quantization.md) for the exact identity.

## 4. `mdv6 engine` — TensorRT build (stage 4)

```bash
mdv6 engine --onnx artifacts/rtdetr-c_h_c_int8.onnx --precision int8 \
  [--workspace-mib 2048] [--docker] [-o OUT]
```

`trtexec --int8 --fp16 --profilingVerbosity=detailed --exportLayerInfo`, run in the
pinned `mdv6-trt` container when `--docker` is given. Workspace defaults: 2048 MiB on
large cards, 512 MiB on 4 GB cards.

Every engine gets a sidecar with ONNX SHA256, engine SHA256, TRT version, GPU name, SM,
driver, flags, timestamp and workspace. Engines are **per-GPU artifacts** and the
sidecar is how a consumer knows which GPU produced one. A missing sidecar makes the
engine invalid.

## 5. `mdv6 build` — orchestrator (stage 4)

```bash
mdv6 build --model rtdetr-c --precision {int8,fp16} [--force] [--workspace-mib N] [-o OUT]
```

fetch → export → quantize → engine. A stage is skipped when its output exists and its
recorded input SHA256 is current; `--force` reruns everything. fp16 requires no
calibration step at all.

## 6. `mdv6 fetch-calib` — calibration images (stage 3)

```bash
mdv6 fetch-calib [--force] [--cache-dir DIR]
```

100 individual images by path from `calib/manifest.json` — never a folder listing and
never an archive. Each entry is SHA256-verified, with mirror fallback Azure → GCP → AWS.
Warm cache is a no-op; a hash mismatch fails loudly (exit 3), because that means the
mirror changed under us.

`scripts/make_calib_manifest.py` is the one-time authoring tool: it downloads the 2.7 MB
class-level annotation JSON, takes a deterministic stratified sample of 100 paths
(~70 animal / 10 human / 5 vehicle / 15 empty, preferring smaller files), fetches those
images and writes path + SHA256 + provider + licence. Once committed the manifest is
immutable.

## 7. `mdv6 inspect` and `mdv6 verify` (stages 2 and 4)

`inspect` audits one artifact without benchmarking: node/layer counts, int8 input/output
share per region, Cast/Reformat counts for an engine, and a GPU-name warning when the
sidecar's GPU does not match the current one.

`scripts/eval_accuracy.py` scores a merged graph on labelled images with the prototype's
COCO-style AP50, for the accuracy gate. `verify` is a parity script, not a pipeline stage: torch vs ONNX (and ONNX vs engine when
`--engine` is given) on N images, reporting max absolute error per output tensor and
detection-set agreement. The pipeline never blocks on it; a human runs it when changing
the model rewrite or the quantizer.

## 8. Failure behaviour

| failure | exit | behaviour |
|---|---|---|
| unknown model / scheme | 2 | usage error lists valid choices |
| not implemented in this build | 5 | one line, no traceback |
| hash / size / graph-structure mismatch | 3 | artifact is rejected, partial files removed |
| network failure after retries | 4 | retried 3× with backoff, then a clear message |
| anything else | 1 | traceback preserved (it is a bug) |
