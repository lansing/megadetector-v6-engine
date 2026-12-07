"""Cache and artifact directory resolution."""

from __future__ import annotations

from pathlib import Path

import pytest

from mdv6 import paths


def test_cache_root_defaults_to_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv(paths.CACHE_DIR_ENV, raising=False)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert paths.cache_root() == tmp_path / ".cache" / "mdv6"


def test_cache_root_honours_xdg(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv(paths.CACHE_DIR_ENV, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert paths.cache_root() == tmp_path / "xdg" / "mdv6"


def test_explicit_cache_dir_wins(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(paths.CACHE_DIR_ENV, str(tmp_path / "explicit"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert paths.cache_root() == tmp_path / "explicit"


def test_explicit_cache_dir_expands_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv(paths.CACHE_DIR_ENV, "~/custom-cache")
    assert paths.cache_root() == tmp_path / "custom-cache"


def test_subdirectories(tmp_path: Path) -> None:
    assert paths.checkpoints_dir(tmp_path) == tmp_path / "checkpoints"
    assert paths.calib_dir(tmp_path) == tmp_path / "calib"


def test_ensure_dir_is_idempotent(tmp_path: Path) -> None:
    target = tmp_path / "a" / "b"
    assert paths.ensure_dir(target) == target
    assert target.is_dir()
    assert paths.ensure_dir(target) == target


def test_artifacts_root_defaults_to_cwd(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv(paths.ARTIFACTS_DIR_ENV, raising=False)
    monkeypatch.chdir(tmp_path)
    assert paths.artifacts_root() == tmp_path / "artifacts"


def test_artifacts_root_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(paths.ARTIFACTS_DIR_ENV, str(tmp_path / "elsewhere"))
    assert paths.artifacts_root() == tmp_path / "elsewhere"
