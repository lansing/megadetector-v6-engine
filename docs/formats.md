# Output formats

`det` and `v9` are **single-output graph contracts** produced by the `format` stage. They
are orthogonal to precision and quantization:

```
export (raw) -> format det                 # fp32/fp16, no quantization
export (raw) -> format v9
export (raw) -> quantize (raw) -> format det|v9
export (raw) -> quantize (raw) -> engine   # user supplies own post-processing
build                                      # fetch -> export -> quantize -> format det -> engine

# input wrapping is orthogonal to the output contract
format ... --input-uint8 --input-nhwc      # cast + transpose + /255 inside the graph
format ... --frigate                       # shorthand: the above plus --format v9
```

`quantize` no longer merges a converter. It writes `..._h_c_int8_raw.onnx` with the two
raw outputs; `format` writes `..._h_c_int8_det.onnx` or `..._h_c_int8_v9.onnx` plus a
`mdv6-format/2` sidecar. `build` inserts `format det` and otherwise still produces the
shipped engine in one command.

## `det`

```
output: det  [1, 300, 6]
row:    [x1, y1, x2, y2, confidence, class_id]
```

- Boxes are in **640-pixel model-input space** (RT-DETR stretches, no letterbox); the
  consumer scales by original image size / 640.
- `confidence = max(sigmoid(pred_logits))` per query; `class_id = argmax`.
- 300 rows always; no NMS, no top-k. The consumer thresholds rows.
- Class ids: `0=animal`, `1=person`, `2=vehicle`.
- Class id is cast to float so the six columns share a dtype.
- Numerically identical to the pre-stage-6 merged graph on the frozen reference inputs.

## `v9`

```
output: v9   [1, 7, 300]
row:    [xc, yc, w, h, c0, c1, c2]
```

The **YOLOv9-compatible layout**, not native YOLOv9 model output. Derived from `det`:

```
xc = (x1 + x2) / 2      yc = (y1 + y2) / 2
w  = x2 - x1            h  = y2 - y1
c[i] = confidence if i == class_id else 0    # class id clamped to [0, 2]
```

then transpose `(B, N, 7)` to `(B, 7, N)`. Consequences:

- non-winning class scores are **zero**, so `v9` is lossy relative to `det` by design;
- there is no separate confidence column — consumers read `max(c0..c2)` and `argmax`;
- 3 classes only, 300 queries for RT-DETR; no NMS;
- boxes stay in 640-pixel input space.

This matches the legacy
`PytorchWildlife_Export/model_exporters/yolov10_v9_output_converter.py` exactly; the
golden fixture in `tests/fixtures/v9_golden.json` is generated from that module and
asserted bit-identical by the test suite.

## Input wrapping

The canonical graph takes **float32 NCHW pixels in 0–1**. `--input-uint8` and
`--input-nhwc` prepend a small float chain so the graph can take the frame exactly as an
NVR decodes it:

```
uint8 NHWC pixels -> Cast(float) -> Transpose(NHWC->NCHW) -> Div(255) -> canonical graph
```

- `uint8` implies the `/255` division; there is no separate denormalise flag.
- `--input-nhwc` alone accepts float NHWC pixels and only inserts the transpose.
- The chain is prepended **after** the output converter and **before** the first
  `QuantizeLinear`, so it is outside the int8 region and the calibrated activation scales
  (measured on normalised float input) still apply. The nodes are never quantized.
- `--format raw` applies input wrapping without changing the outputs.
- `--frigate` is the NVR preset: `--input-uint8 --input-nhwc --format v9`, i.e.
  `input_dtype: int`, `input_tensor: nhwc` in Frigate.

On the same pixels, a wrapped graph produces **bit-identical** `det`/`v9` output to the
canonical float NCHW graph (the cast, transpose and division are exact); the test suite
asserts this on the fp32 and quantized artifacts.

## Graph family dispatch

`format` identifies the graph **structurally** — input/output names, shapes, dtypes and
Q/DQ presence — before converting. It never guesses from the filename.

| family | raw signature | stage-6 state |
|---|---|---|
| `rtdetr` | `images [1,3,640,640]` → `pred_logits [1,300,3]`, `pred_boxes [1,300,4]` | implemented: `det`, `v9` |
| `yolov9` | YOLOv9-style `[B,7,N]` | adapter placeholder, not implemented |
| `yolov10` | native `[B,N,6]` / v9-compatible `[B,7,N]` | adapter placeholder, not implemented |

`--family auto` (default) identifies; `--family rtdetr|yolov9|yolov10` is an override for
ambiguous third-party graphs. An override that disagrees with the signature is rejected,
and an unknown signature exits 2 with the observed IO. YOLO requests fail with a clear
not-implemented message; adding them later changes the adapter registry, not the command.

## Gate and isolation

- Exactly one output, named `det` or `v9`, with the documented shape and the graph's dtype
  (or the two raw outputs for `--format raw`).
- For quantized inputs, Q/DQ counts are unchanged and no quantizer appears under a
  converter node; converters are merged **after** quantization and stay float.
- The input has the requested dtype and layout (`float32`/`uint8`, NCHW/NHWC) and exactly
  the expected `Preprocessor*` chain (`Cast`, `Transpose`, `Div`) at the front of the
  graph; a graph that is already wrapped is rejected.
- Converter dtype follows the graph: float32 for fp32/QDQ graphs, float16 for fp16-IO
  graphs. (The current `export --precision fp16` keeps float32 IO and fp16 weights, so its
  converter is float32; a true fp16-IO graph gets a float16 converter.)
- `format` rejects already formatted graphs and graphs missing the raw outputs.
- Sidecar: input SHA256, family, format, converter dtype/version, wrapped input
  name/dtype/shape, transform flags, output SHA256 and size.
