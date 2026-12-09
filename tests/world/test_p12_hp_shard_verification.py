from hashlib import sha256
import os

import numpy as np
import pytest

from scripts.amhf_p12 import hp_shard_verification as verification
from scripts.amhf_p12.hp_storage import _Mmaps


def _shard(path, rows):
    np.save(path, rows, allow_pickle=False)
    return dict(name=path.name, shape=list(rows.shape), sha256=sha256(path.read_bytes()).hexdigest())


def _require_pin(path, digest):
    pin = verification._windows_pin(path.resolve(), digest)
    if pin is None:
        pytest.skip("Requires a local Windows NTFS or ReFS shard")
    pin.stream.close()


def test_fallback_rehashes_same_size_and_mtime_replacement(tmp_path, monkeypatch):
    monkeypatch.setattr(verification, "_windows_pin", lambda *args: None)
    path = tmp_path / "source.npy"
    values = np.arange(12.0).reshape(2, 6)
    reference = _shard(path, values)
    before = path.stat()
    shards = _Mmaps(tmp_path, limit=1)
    old = shards.get(reference)
    assert not old.flags.writeable
    assert not shards.open and not shards.verifier._pins

    replacement = tmp_path / "replacement.npy"
    _shard(replacement, values + 1)
    os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
    os.replace(replacement, path)
    assert path.stat().st_size == before.st_size
    assert path.stat().st_mtime_ns == before.st_mtime_ns
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        shards.get(reference)
    np.testing.assert_array_equal(old, values)


def test_fallback_rejects_truncate_and_bad_shape(tmp_path, monkeypatch):
    monkeypatch.setattr(verification, "_windows_pin", lambda *args: None)
    path = tmp_path / "source.npy"
    reference = _shard(path, np.ones((1, 5)))
    shards = _Mmaps(tmp_path)
    with pytest.raises(ValueError, match="declared shape"):
        shards.get(dict(reference, shape=[5, 1]))
    with path.open("r+b") as file:
        file.truncate(12)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        shards.get(reference)
    assert not shards.open and not shards.verifier._pins


def test_mmaps_reuses_checked_hardlink_after_evicting_map(tmp_path, monkeypatch):
    values = np.arange(12.0).reshape(2, 6)
    path = tmp_path / "source.npy"
    reference = _shard(path, values)
    _require_pin(path, reference["sha256"])
    alias = tmp_path / "alias.npy"
    os.link(path, alias)
    other = _shard(tmp_path / "other.npy", values - 1)

    hashed = []
    original_digest = verification.file_digest

    def counted(stream, digest):
        hashed.append(stream.fileno())
        return original_digest(stream, digest)

    monkeypatch.setattr(verification, "file_digest", counted)
    shards = _Mmaps(tmp_path, limit=1)
    shards.get(reference)
    shards.get(other)
    assert next(iter(shards.open))[0] == other["name"]
    result = shards.get(dict(reference, name=alias.name))
    assert isinstance(result, np.memmap)
    assert not result.flags.writeable
    np.testing.assert_array_equal(result, values)
    assert len(hashed) == 2  # The alias and its original shared one byte proof.
    with pytest.raises(OSError):
        with alias.open("r+b"):
            pass


def test_live_map_keeps_pin_when_verifier_evicts_its_handle(tmp_path):
    values = np.arange(12.0).reshape(2, 6)
    path = tmp_path / "source.npy"
    reference = _shard(path, values)
    _require_pin(path, reference["sha256"])
    other = _shard(tmp_path / "other.npy", values + 1)
    verifier = verification.ShardVerifier(limit=1)
    array = verifier.get(tmp_path, reference)
    stream = array._hp_shard_pin.stream
    verifier.get(tmp_path, other)
    assert len(verifier._pins) == 1
    assert not stream.closed
    del stream
    with pytest.raises(OSError):
        with path.open("r+b") as output:
            output.truncate(12)
    replacement = tmp_path / "replacement.npy"
    _shard(replacement, values + 2)
    with pytest.raises(OSError):
        os.replace(replacement, path)
    del array

    os.replace(replacement, path)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verifier.get(tmp_path, reference)
    assert len(verifier._pins) == 1
    with path.open("r+b"):
        pass  # The failed verification retained no write-denying handle.


def test_existing_writable_mapping_prevents_an_immutability_pin(tmp_path):
    path = tmp_path / "source.npy"
    reference = _shard(path, np.ones((1, 5)))
    _require_pin(path, reference["sha256"])
    writer = np.load(path, mmap_mode="r+", allow_pickle=False)
    verifier = verification.ShardVerifier()
    with pytest.raises(OSError):
        verifier.get(tmp_path, reference)
    assert not verifier._pins
    del writer
    assert verifier.get(tmp_path, reference).shape == (1, 5)


def test_shards_reject_nonlocal_names_and_alternate_streams(tmp_path):
    shards = _Mmaps(tmp_path)
    for name in ("../outside.npy", "source.npy:hidden"):
        with pytest.raises(ValueError, match="local names"):
            shards.get(dict(name=name, shape=[1, 1], sha256="0" * 64))
