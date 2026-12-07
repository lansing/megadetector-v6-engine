"""Download/verify behaviour of ``mdv6 fetch``.

All transfers use ``file://`` URLs: the same urllib streaming path as HTTPS, no
network, no flakiness. The HTTPS code path itself is exercised by the manual
acceptance run (``mdv6 fetch --model rtdetr-c``).
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import pytest

from mdv6.errors import DownloadError, VerificationError
from mdv6.fetch import download_file, fetch_checkpoint, sha256_file
from mdv6.registry import ModelSpec

PAYLOAD = b"mdv6 test payload\n" * 1000


def make_spec(payload: bytes = PAYLOAD, *, sha256: str | None = None) -> ModelSpec:
    return ModelSpec(
        key="test-model",
        display_name="Test model",
        family="rtdetr",
        filename="test-model.pth",
        sha256=sha256 if sha256 is not None else hashlib.sha256(payload).hexdigest(),
        md5="0" * 32,
        size_bytes=len(payload),
        input_size=640,
    )


@pytest.fixture
def source(tmp_path: Path) -> Path:
    path = tmp_path / "upstream.bin"
    path.write_bytes(PAYLOAD)
    return path


@pytest.fixture
def log() -> io.StringIO:
    return io.StringIO()


def test_sha256_file(source: Path) -> None:
    assert sha256_file(source) == hashlib.sha256(PAYLOAD).hexdigest()


def test_fetch_downloads_and_verifies(tmp_path: Path, source: Path, log: io.StringIO) -> None:
    cache = tmp_path / "cache"
    result = fetch_checkpoint(make_spec(), cache_dir=cache, url=source.as_uri(), stream=log)

    assert result.downloaded is True
    assert result.path == cache / "checkpoints" / "test-model.pth"
    assert result.path.read_bytes() == PAYLOAD
    assert result.sha256 == hashlib.sha256(PAYLOAD).hexdigest()
    assert "fetching Test model" in log.getvalue()


def test_second_fetch_is_a_no_op(tmp_path: Path, source: Path, log: io.StringIO) -> None:
    cache = tmp_path / "cache"
    first = fetch_checkpoint(make_spec(), cache_dir=cache, url=source.as_uri(), stream=log)
    second = fetch_checkpoint(make_spec(), cache_dir=cache, url=source.as_uri(), stream=log)

    assert first.downloaded is True
    assert second.downloaded is False
    assert second.path == first.path


def test_corrupt_cache_is_replaced(tmp_path: Path, source: Path, log: io.StringIO) -> None:
    cache = tmp_path / "cache"
    result = fetch_checkpoint(make_spec(), cache_dir=cache, url=source.as_uri(), stream=log)

    corrupt = bytearray(PAYLOAD)
    corrupt[0] ^= 0xFF
    result.path.write_bytes(bytes(corrupt))

    repaired = fetch_checkpoint(make_spec(), cache_dir=cache, url=source.as_uri(), stream=log)
    assert repaired.downloaded is True
    assert repaired.path.read_bytes() == PAYLOAD
    assert "corrupt or stale" in log.getvalue()


def test_force_redownloads(tmp_path: Path, source: Path, log: io.StringIO) -> None:
    cache = tmp_path / "cache"
    fetch_checkpoint(make_spec(), cache_dir=cache, url=source.as_uri(), stream=log)
    forced = fetch_checkpoint(
        make_spec(), cache_dir=cache, url=source.as_uri(), force=True, stream=log
    )
    assert forced.downloaded is True


def test_hash_mismatch_fails_loudly_and_leaves_nothing(
    tmp_path: Path, source: Path, log: io.StringIO
) -> None:
    cache = tmp_path / "cache"
    with pytest.raises(VerificationError, match="SHA256 mismatch"):
        fetch_checkpoint(
            make_spec(sha256="0" * 64), cache_dir=cache, url=source.as_uri(), stream=log
        )
    checkpoints = cache / "checkpoints"
    assert list(checkpoints.iterdir()) == []


def test_size_mismatch_fails(tmp_path: Path, source: Path, log: io.StringIO) -> None:
    destination = tmp_path / "out.bin"
    with pytest.raises(VerificationError, match="size mismatch"):
        download_file(
            source.as_uri(),
            destination,
            expected_sha256=hashlib.sha256(PAYLOAD).hexdigest(),
            expected_size=len(PAYLOAD) + 1,
            stream=log,
        )
    assert not destination.exists()
    assert not destination.with_name(destination.name + ".part").exists()


def test_missing_source_is_a_download_error(tmp_path: Path, log: io.StringIO) -> None:
    with pytest.raises(DownloadError, match="after 1 attempts"):
        download_file(
            (tmp_path / "does-not-exist.bin").as_uri(),
            tmp_path / "out.bin",
            expected_sha256="0" * 64,
            retries=1,
            stream=log,
        )


def test_unpinned_model_is_refused(tmp_path: Path, log: io.StringIO) -> None:
    with pytest.raises(VerificationError, match="no pinned SHA256"):
        fetch_checkpoint(make_spec(sha256=""), cache_dir=tmp_path, stream=log)


def test_download_creates_parent_directories(
    tmp_path: Path, source: Path, log: io.StringIO
) -> None:
    destination = tmp_path / "nested" / "deep" / "out.bin"
    download_file(
        source.as_uri(),
        destination,
        expected_sha256=hashlib.sha256(PAYLOAD).hexdigest(),
        expected_size=len(PAYLOAD),
        stream=log,
    )
    assert destination.read_bytes() == PAYLOAD
