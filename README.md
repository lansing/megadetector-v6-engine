# megadetector-v6-engine

Reproducible export of MegaDetector v6 models to ONNX and TensorRT.

Target design for v1: the `H_c` int8 quantization (Conv + backbone Add/MaxPool, per-tensor,
zero-point, `region_input` placement) and an fp16 path. RT-DETR `-c` and `-e` first; YOLOv9/v10
are registry placeholders.

**Status: planning.** See `docs/` for the architecture once Stage 1 lands.
