"""Model registry: the single source of truth for what ``mdv6`` can download.

Every entry pins its upstream artifact by SHA256 (verified at download) and, as
external corroboration, by the MD5 published on the Zenodo record. Entries marked
``implemented=False`` are registered so the CLI surface and :class:`ModelSpec` are
already shaped for them, but they must fail with a one-line explanation rather than
a traceback.

Provenance: MegaDetector v6 weights, Zenodo record 15398270. The ``rtdetr-*``
keys fetch the Apache-2.0 ``MDV6-apa-rtdetr-*`` checkpoints; ``yolov10-c``
fetches the AGPL-3.0 ``MDV6-yolov10-c.pt``. SHA256 values were computed from
the official files and cross-checked against the record's published MD5 (see
``docs/logs/PRODUCTION-LOG.md``).
"""

from __future__ import annotations

from dataclasses import dataclass

from mdv6.errors import NotImplementedYet, UnknownModelError

ZENODO_RECORD = "15398270"
ZENODO_BASE = f"https://zenodo.org/records/{ZENODO_RECORD}/files"


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Everything needed to fetch and describe one MegaDetector v6 checkpoint."""

    key: str
    display_name: str
    family: str
    filename: str
    sha256: str
    md5: str
    size_bytes: int
    input_size: int
    licence: str = "Apache-2.0"
    implemented: bool = True
    blocked_by: str = ""
    # Static input sides the family-specific export preset supports. Empty for
    # families whose export is not side-parameterised (RT-DETR exports at
    # ``input_size``). The CLI validates --side against this, before loading
    # any model code.
    sides: tuple[int, ...] = ()

    @property
    def url(self) -> str:
        """Upstream download URL for the checkpoint."""
        return f"{ZENODO_BASE}/{self.filename}?download=1"

    @property
    def size_mib(self) -> float:
        """Checkpoint size in MiB, for progress and log messages."""
        return self.size_bytes / (1024 * 1024)


REGISTRY: dict[str, ModelSpec] = {
    "rtdetr-c": ModelSpec(
        key="rtdetr-c",
        display_name="MegaDetector v6 Apache RT-DETR Compact",
        family="rtdetr",
        filename="MDV6-apa-rtdetr-c.pth",
        sha256="4814cdbc9a0dbf20e4b04495f060176d8340b00d182fc98ce808a4d14a2a6fce",
        md5="3992888e26f627ee5a4ff9f116be97c3",
        size_bytes=322_443_686,
        input_size=640,
    ),
    "rtdetr-e": ModelSpec(
        key="rtdetr-e",
        display_name="MegaDetector v6 Apache RT-DETR Extra",
        family="rtdetr",
        filename="MDV6-apa-rtdetr-e.pth",
        sha256="8017129225455be75998195453282f1984aa1c46ebb77b05dd7db97f1bf79117",
        md5="6f8855d147ef17dc123c2f21fcb554b7",
        size_bytes=1_225_348_926,
        input_size=640,
    ),
    "yolov9-c": ModelSpec(
        key="yolov9-c",
        display_name="MegaDetector v6 YOLOv9 Compact",
        family="yolov9",
        filename="MDV6-yolov9-c.pt",
        # Zenodo publishes MD5 only; no SHA256 has been taken from the official file
        # yet, and an unverified pin is worse than a documented absence.
        sha256="",
        md5="4ad433595f3f06e62dd67debb9329398",
        size_bytes=51_572_347,
        input_size=640,
        implemented=False,
        blocked_by=(
            "not supported in v1: no PyTorch source graph, no SHA256 pin (MD5 only), "
            "and a YOLOv9 output contract that is not characterised here; see docs/models.md"
        ),
    ),
    "yolov10-c": ModelSpec(
        key="yolov10-c",
        display_name="MegaDetector v6 YOLOv10 Compact",
        family="yolov10",
        filename="MDV6-yolov10-c.pt",
        # Computed from the official Zenodo file; size and MD5 match the record.
        sha256="21ee78a2d4887128e2a4920937d3295b493f44d788d13e1a635378c16dd74ef7",
        md5="1ecc38fbe462320ea33bf3c57e9e1561",
        size_bytes=5_752_051,
        input_size=640,
        licence="AGPL-3.0",
        # implemented=True enables fetch and the fp32 export preset only.
        # quantize/build/format adapters for YOLOv10 remain gated in the CLI.
        sides=(320, 448, 640),
    ),
    "yolov10-e": ModelSpec(
        key="yolov10-e",
        display_name="MegaDetector v6 YOLOv10 Extended",
        family="yolov10",
        filename="MDV6-yolov10-e.pt",
        # Computed from the official Zenodo file; size and MD5 match the record.
        sha256="062576a5808a021154db095e6808fc3d96af4388cd394bb7654b9cc3759a0690",
        md5="37ec2a0c959c2f8ef01e19110690eb69",
        size_bytes=64_097_586,
        input_size=640,
        licence="AGPL-3.0",
        sides=(320, 448, 640),
    ),
}


def model_keys() -> list[str]:
    """All registered model keys, in registry order."""
    return list(REGISTRY)


def get_spec(model: str) -> ModelSpec:
    """Look up a model by key.

    Raises:
        UnknownModelError: The key is not registered.
    """
    try:
        return REGISTRY[model]
    except KeyError:
        raise UnknownModelError(model, model_keys()) from None


def require_implemented(spec: ModelSpec) -> None:
    """Raise if ``spec`` is a registered placeholder rather than a working model.

    Raises:
        NotImplementedYet: The model is registered but not implemented in this build.
    """
    if not spec.implemented:
        raise NotImplementedYet(
            f"model {spec.key!r} is registered but not implemented in this build: {spec.blocked_by}"
        )
