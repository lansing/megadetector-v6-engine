"""TensorRT engine build, metadata sidecars, profiling and layer audits."""

from __future__ import annotations

from mdv6.trt.build import EngineBuild, build_engine, engine_name
from mdv6.trt.layers import EngineAudit, OnnxAudit, audit_engine, audit_onnx
from mdv6.trt.profile import Timing, parse_gpu_compute_time, time_engines
from mdv6.trt.sidecar import (
    ENGINE_FORMAT,
    load_sidecar,
    read_sidecar,
    require_sidecar,
    verify_engine,
    write_sidecar,
)

__all__ = [
    "ENGINE_FORMAT",
    "EngineAudit",
    "EngineBuild",
    "OnnxAudit",
    "Timing",
    "audit_engine",
    "audit_onnx",
    "build_engine",
    "engine_name",
    "load_sidecar",
    "parse_gpu_compute_time",
    "read_sidecar",
    "require_sidecar",
    "time_engines",
    "verify_engine",
    "write_sidecar",
]
