"""Publisher privacy and stage-validation gates (PR #5 review 3 and 4)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


def _load_publisher() -> object:
    path = Path(__file__).parents[1] / "scripts" / "publish_onnx.py"
    spec = importlib.util.spec_from_file_location("publish_onnx", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _FakeInfo:
    def __init__(self, private: bool) -> None:
        self.private = private


class _FakeApi:
    """Records calls; visibility is whatever the test scripted."""

    def __init__(self, *, create_raises: bool = False, info_private: bool = True) -> None:
        self.calls: list[tuple] = []
        self.create_raises = create_raises
        self.info_private = info_private

    def create_repo(self, repo_id: str, *, repo_type: str, private: bool, exist_ok: bool) -> None:
        self.calls.append(("create_repo", repo_id, private, exist_ok))
        if self.create_raises:
            raise RuntimeError("repo already exists")

    def repo_info(self, repo_id: str) -> _FakeInfo:
        self.calls.append(("repo_info", repo_id))
        return _FakeInfo(self.info_private)

    def upload_folder(self, **kwargs: object) -> None:  # pragma: no cover - asserted absent
        self.calls.append(("upload_folder", kwargs["repo_id"]))


def test_new_repos_are_created_private_and_verified() -> None:
    module = _load_publisher()
    api = _FakeApi(info_private=True)
    module._ensure_private_repo(api, "owner/repo", allow_public_restage=False)  # type: ignore[attr-defined]
    assert ("create_repo", "owner/repo", True, True) in api.calls
    assert ("repo_info", "owner/repo") in api.calls


def test_public_target_aborts_without_approval() -> None:
    module = _load_publisher()
    api = _FakeApi(info_private=False)
    with pytest.raises(RuntimeError, match="is public"):
        module._ensure_private_repo(api, "owner/repo", allow_public_restage=False)  # type: ignore[attr-defined]
    assert not any(call[0] == "upload_folder" for call in api.calls)


def test_public_target_allowed_only_with_explicit_approval() -> None:
    module = _load_publisher()
    api = _FakeApi(info_private=False)
    module._ensure_private_repo(api, "owner/repo", allow_public_restage=True)  # type: ignore[attr-defined]


def test_create_error_still_verifies_visibility() -> None:
    module = _load_publisher()
    api = _FakeApi(create_raises=True, info_private=True)
    module._ensure_private_repo(api, "owner/repo", allow_public_restage=False)  # type: ignore[attr-defined]
    assert ("repo_info", "owner/repo") in api.calls


def test_create_error_and_public_target_aborts() -> None:
    module = _load_publisher()
    api = _FakeApi(create_raises=True, info_private=False)
    with pytest.raises(RuntimeError, match="is public"):
        module._ensure_private_repo(api, "owner/repo", allow_public_restage=False)  # type: ignore[attr-defined]


def _constant_model(
    input_elem: int, input_dims: list[int], output_name: str, output_dims: list[int]
):
    """One Constant node emitting the output; the declared input is unused."""
    from onnx import TensorProto, helper

    count = 1
    for dim in output_dims:
        count *= dim
    tensor = helper.make_tensor(output_name, TensorProto.FLOAT, output_dims, [0.0] * count)
    graph = helper.make_graph(
        [helper.make_node("Constant", [], [output_name], value=tensor, name="const")],
        "tiny",
        [helper.make_tensor_value_info("images", input_elem, input_dims)],
        [helper.make_tensor_value_info(output_name, TensorProto.FLOAT, output_dims)],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])


def test_validate_rejects_non_onnx_file(tmp_path: Path) -> None:
    module = _load_publisher()
    path = tmp_path / "bad.onnx"
    path.write_bytes(b"not ONNX")
    with pytest.raises(ValueError, match="not a loadable ONNX"):
        module.validate_staged_file(  # type: ignore[attr-defined]
            path, precision="fp32", input_mode="uint8-nhwc", output="det", side=320
        )


def test_validate_rejects_fp32_graph_in_fp16_slot(tmp_path: Path) -> None:
    import onnx

    module = _load_publisher()
    path = tmp_path / "det.onnx"
    onnx.save(
        _constant_model(onnx.TensorProto.UINT8, [1, 320, 320, 3], "det", [1, 300, 6]),
        str(path),
    )
    with pytest.raises(ValueError, match="no FP16"):
        module.validate_staged_file(  # type: ignore[attr-defined]
            path, precision="fp16", input_mode="uint8-nhwc", output="det", side=320
        )
    record = module.validate_staged_file(  # type: ignore[attr-defined]
        path, precision="fp32", input_mode="uint8-nhwc", output="det", side=320
    )
    assert record["checker"] == "pass"


def test_validate_rejects_wrong_side(tmp_path: Path) -> None:
    import onnx

    module = _load_publisher()
    path = tmp_path / "det.onnx"
    onnx.save(
        _constant_model(onnx.TensorProto.UINT8, [1, 448, 448, 3], "det", [1, 300, 6]),
        str(path),
    )
    with pytest.raises(ValueError, match="expected uint8"):
        module.validate_staged_file(  # type: ignore[attr-defined]
            path, precision="fp32", input_mode="uint8-nhwc", output="det", side=320
        )
