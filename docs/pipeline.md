# Pipeline

End-to-end flow of `mdv6`, command by command, with the artifact each step hands to the
next. Invariants and module responsibilities are in [architecture.md](architecture.md).
Stage numbers refer to `docs/planning/PRODUCTION-PLAN.md` (local-only).

## 0. Orientation

```
mdv6 fetch      checkpoint             cache/checkpoints/MDV6-apa-rtdetr-c.pth
mdv6 export     base ONNX + contract   artifacts/rtdetr-c_fp32_base.onnx
                                       artifacts/rtdetr-c_fp32_contract.json
mdv6 quantize   raw QDQ + sidecar      artifacts/rtdetr-c_h_c_int8_raw.onnx
                                       artifacts/rtdetr-c_h_c_int8_raw.onnx.json
mdv6 format     det/v9 + sidecar       artifacts/rtdetr-c_h_c_int8_det.onnx
                                       artifacts/rtdetr-c_h_c_int8_det.onnx.json
mdv6 engine     engine + sidecar       artifacts/rtdetr-c_h_c_int8.trt
                                       artifacts/rtdetr-c_h_c_int8.trt.json
                                       artifacts/rtdetr-c_h_c_int8.trt.layers.json
                                       artifacts/rtdetr-c_h_c_int8.trt.build.log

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
mdv6 export --model rtdetr-c --precision fp32 [-o OUT]
```

Builds the rewritten RT-DETR module, loads the checkpoint strictly, fuses the RepVgg
branches via `deploy()`, and traces to ONNX at opset 21. The result is compared to the
committed contract: node names, op types, IO names/dtypes/shapes. With torch pinned to
2.15.0 the `-c` and `-e` files are byte-identical to the reference (`d25ec0cf…` /
`e36e744c…`), which is stronger than the gate requires.

`export` is **raw-only and canonical**: input `images` is float32 NCHW 0–1, outputs are
`pred_logits`/`pred_boxes`. Output formats and input transforms are both separate stages
(`mdv6 format`). Keeping export canonical is what makes the committed contract, the
bundled H_c scales (keyed to the base graph's SHA256) and the calibration runs valid for
every artifact variant.

**Contract gate.** The export writes a contract file (node-name set, op types, IO names
and shapes) and compares it to the committed reference (`772` nodes, SHA256
`d25ec0cf…f810e`). Node-name-set equality is required; byte equality is not.

## 3. `mdv6 quantize` — H_c QDQ insertion, raw output (stage 3)

```bash
mdv6 quantize --model rtdetr-c --scheme h_c \
  [--scales bundled|recompute] [--calib-dir DIR] [-o OUT]
```

`quantize` is **raw-only** after stage 6: the output has `pred_logits`/`pred_boxes` and no
converter. `format` turns that into `det`/`v9`. The name is
`..._h_c_int8_raw.onnx`; scripts that previously treated `..._int8.onnx` as det must add
`mdv6 format --format det`.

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

**Raw graph gate:** 951 nodes, 61 `QuantizeLinear`, 118 `DequantizeLinear` (`-c`);
2121 / 165 / 301 (`-e`). Opset 21, inputs `images`, outputs `pred_logits`/`pred_boxes`,
int8 activations with zero-point 0, per-tensor weights, no quantizer under an excluded
path. 66 nodes are selected and 61 quantizers emitted because Q/DQ is per tensor edge,
shared by consumers — see [quantization.md](quantization.md) for the exact identity.

## 4. `mdv6 format` — output contract and input wrapping (stage 6)

```bash
mdv6 format --onnx artifacts/rtdetr-c_h_c_int8_raw.onnx --format det \
  [--input-uint8] [--input-nhwc] \
  [--family auto|rtdetr|yolov9|yolov10] [-o OUT]

# NVR preset: v9 output, raw uint8 NHWC frames as input
mdv6 format --onnx artifacts/rtdetr-c_h_c_int8_raw.onnx --frigate
```

Accepts raw fp32/fp16 graphs and raw quantized graphs; rejects already formatted
single-output graphs. The family is identified from the IO signature (never the filename)
and dispatched through an adapter. `det` is `[1,300,6]`; `v9` is the YOLOv9-compatible
`[1,7,300]` layout with zero non-winning class scores. Converter nodes are merged after
Q/DQ and stay float.

**Input transforms are optional and applied last.**

| flag | effect | where |
|---|---|---|
| `--input-uint8` | input `uint8`; cast to float and `/255` in graph | before the first Q/DQ |
| `--input-nhwc` | input `[1,640,640,3]`; transpose to NCHW in graph | before the first Q/DQ |
| `--frigate` | preset: `--input-uint8 --input-nhwc --format v9` | — |

`uint8` implies the `/255` division: decoded frames are 0–255 and a model expecting 0–1
would otherwise see values 255× too large. The three nodes (`Cast`, `Transpose`, `Div`)
are prepended to the finished graph, so they sit outside the int8 region and before the
first `QuantizeLinear` — the calibrated activation scales still describe normalised float
input. This is the point of the feature: an NVR can hand over the decoded frame
(`input_dtype: int`, `input_tensor: nhwc`) and the cast, transpose and scale run on the
GPU instead of the host CPU.

`--format raw` wraps the input without changing the outputs; it is only meaningful with
at least one input transform.

Output names are `det`/`v9`; default filenames strip `_raw` and add the format and
transform suffixes, e.g. `..._h_c_int8_v9_uint8_nhwc.onnx` or
`..._h_c_int8_raw_uint8.onnx`. A `mdv6-format/2` sidecar records input hash, family,
format, converter dtype, the wrapped graph input (name/dtype/shape) and output hash. See
[formats.md](formats.md).

**Format gate:** one output with the right name/shape/dtype; Q/DQ counts unchanged; no
quantizer under converter names; the input has the requested dtype/layout and exactly the
expected preprocessor chain at the front of the graph. Quantized counts: `det` 984/2154,
`v9` 1030/2200, plus 0–3 preprocessor nodes. Gate: a uint8 NHWC graph produces bit-identical
`det`/`v9` to the canonical float NCHW graph on the same pixels.

## 5. `mdv6 engine` — TensorRT build (stage 4)

```bash
mdv6 engine --onnx artifacts/rtdetr-c_h_c_int8_det.onnx --precision int8 \
  [--workspace-mib 2048] [--docker|--no-docker] [--profile] [-o OUT]
```

`trtexec --int8 --fp16 --profilingVerbosity=detailed --exportLayerInfo`. The default
runner prefers a host `trtexec` and falls back to Docker; `--docker` forces the pinned
`26.01-py3` container, which is required for Blackwell SM 120. Workspace defaults: 2048
MiB on large cards, 512 MiB on 4 GB cards (the `-c` int8 build succeeds at 512 MiB).

Every engine gets a sidecar with ONNX SHA256, engine SHA256/size, container image and
digest, TRT version, GPU name, compute capability/SM, driver, flags, trtexec arguments,
timestamp and workspace, plus a layer table and build log. Engines are **per-GPU
artifacts** and the sidecar is how a consumer knows which GPU produced one. A missing or
mismatched sidecar makes the engine invalid. `--profile` stores a five-block
GPU-Compute-Time median in the sidecar.

## 6. `mdv6 build` — orchestrator (stage 4)

```bash
mdv6 build --model rtdetr-c --precision {int8,fp16} [--force] [--workspace-mib N] [-o OUT]
```

fetch → export → quantize → format det → engine → profile. A stage is skipped when its output exists
and is valid; `--force` reruns everything. fp16 requires no calibration step at all.
Profiling is on by default (`--no-profile` skips it) and uses five blocks of 1000
iterations with spin-wait, reporting the GPU Compute Time median and CoV. A clean
`--precision int8` run takes about 30 s with a warm checkpoint cache; `fp16` about 25 s.

## 7. `mdv6 fetch-calib` — calibration images (stage 3)

```bash
mdv6 fetch-calib [--force] [--cache-dir DIR]
```

200 individual images by path from `calib/manifest.json` — never a folder listing and
never an archive. Each entry is SHA256-verified, with mirror fallback Azure → GCP → AWS.
Warm cache is a no-op; a hash mismatch fails loudly (exit 3), because that means the
mirror changed under us.

`scripts/make_calib_manifest.py` is the one-time authoring tool: it downloads the 2.7 MB
class-level annotation JSON, lists the blobs that actually exist on the mirror, takes a
deterministic stratified sample (100 animal: 50 night / 60 small / 50 large; 40 empty:
10 night / 30 day; one frame per sequence, max 6 per country, small files preferred),
fetches those images, validates each with Pillow, and writes path + SHA256 + provider +
licence. Human and vehicle frames remain unavailable (WCS privacy exclusion and missing
mirror blobs), so the quota is reallocated and documented. Once committed the manifest is
immutable; superseded sets are replaced, not silently mixed.

## 8. `mdv6 inspect` and `mdv6 verify` (stages 2, 4 and 6)

`inspect` audits one artifact without benchmarking: node/Q-DQ counts and quantizer
placement for an ONNX graph (including formatted single-output graphs); layer counts,
int8-input/output share per region, and
Cast/Reformat/Scale residue for an engine, with a GPU-name warning when the sidecar's GPU
does not match the current one. Int8 **input** share is the reported metric: a fused
int8 conv writing an fp16 residual is still an int8 kernel.

`scripts/eval_accuracy.py` scores a merged ONNX graph on labelled images with the
prototype's COCO-style AP50. `scripts/eval_engine_accuracy.py` runs the engine inside the
TRT container and scores it with the same code; `--onnx` adds output parity. ORT is not a
faithful int8 proxy (it fused only 22 of 57 convolutions), so engine AP is the real
accuracy gate. `scripts/compare_latency.py` does the five-block paired timing.

`verify` is a parity script, not a pipeline stage: torch vs ONNX on N images, reporting
max absolute error per output tensor and detection-set agreement. `verify --engine`
deliberately points at the GPU scripts instead of running Docker from the CLI. The
pipeline never blocks on parity; a human runs it when changing the rewrite or quantizer.

## 9. Failure behaviour

| failure | exit | behaviour |
|---|---|---|
| unknown model / scheme | 2 | usage error lists valid choices |
| not implemented in this build | 5 | one line, no traceback |
| hash / size / graph-structure mismatch | 3 | artifact is rejected, partial files removed |
| network failure after retries | 4 | retried 3× with backoff, then a clear message |
| anything else | 1 | traceback preserved (it is a bug) |
