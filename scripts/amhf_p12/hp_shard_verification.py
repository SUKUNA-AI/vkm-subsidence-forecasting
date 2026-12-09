"""Verify HP shard bytes and retain proof while Windows denies modifications."""

from collections import OrderedDict
from dataclasses import dataclass
from hashlib import file_digest, sha256
import os
from pathlib import Path
import stat
from tempfile import TemporaryFile
from typing import BinaryIO

import numpy as np


@dataclass(frozen=True)
class _Pin:
    stream: BinaryIO
    identity: tuple[str, int, bytes]
    digest: str


if os.name == "nt":
    import ctypes
    from ctypes import wintypes
    import msvcrt

    _GENERIC_READ = 0x80000000
    _SHARE_READ = 1
    _OPEN_EXISTING = 3
    _OPEN_REPARSE_POINT = 0x00200000
    _VOLUME_NAME_GUID = 1
    _FILE_ID_INFO = 18
    _INVALID_HANDLE = ctypes.c_void_p(-1).value

    class _FileId(ctypes.Structure):
        _fields_ = [
            ("volume_serial", ctypes.c_uint64),
            ("file_id", ctypes.c_ubyte * 16),
        ]

    _kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    _create = _kernel.CreateFileW
    _create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    _create.restype = wintypes.HANDLE
    _close = _kernel.CloseHandle
    _close.argtypes = [wintypes.HANDLE]
    _close.restype = wintypes.BOOL
    _file_id = _kernel.GetFileInformationByHandleEx
    _file_id.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
    _file_id.restype = wintypes.BOOL
    _volume_info = _kernel.GetVolumeInformationByHandleW
    _volume_info.argtypes = [wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.LPDWORD,
                             wintypes.LPDWORD, wintypes.LPDWORD, wintypes.LPWSTR, wintypes.DWORD]
    _volume_info.restype = wintypes.BOOL
    _final_name = _kernel.GetFinalPathNameByHandleW
    _final_name.argtypes = [wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD]
    _final_name.restype = wintypes.DWORD


def _windows_pin(path, digest):
    if os.name != "nt":
        return None

    windows_path = str(path)
    if not windows_path.startswith("\\\\?\\"):
        if windows_path.startswith("\\\\"):
            return None
        windows_path = "\\\\?\\" + windows_path
    handle = _create(windows_path, _GENERIC_READ, _SHARE_READ, None, _OPEN_EXISTING, _OPEN_REPARSE_POINT, None)
    if handle == _INVALID_HANDLE:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        # A local volume GUID and an NTFS/ReFS file ID are required. Paths on
        # remote or unidentified volumes always use the full verification path.
        fs = ctypes.create_unicode_buffer(32)
        if not _volume_info(handle, None, 0, None, None, None, fs, len(fs)) or fs.value not in {"NTFS", "ReFS"}:
            return None
        length = _final_name(handle, None, 0, _VOLUME_NAME_GUID)
        if not length:
            return None
        name = ctypes.create_unicode_buffer(length)
        if not 0 < _final_name(handle, name, len(name), _VOLUME_NAME_GUID) < length:
            return None
        if not name.value.startswith("\\\\?\\Volume{"):
            return None
        info = _FileId()
        if not _file_id(handle, _FILE_ID_INFO, ctypes.byref(info), ctypes.sizeof(info)):
            return None
        identifier = bytes(info.file_id)
        if not any(identifier):
            return None
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
        handle = None  # The CRT owns the handle from this point.
        try:
            stream = os.fdopen(fd, "rb")
        except Exception:
            os.close(fd)
            raise
        try:
            attributes = os.fstat(stream.fileno())
            if (not stat.S_ISREG(attributes.st_mode)
                    or attributes.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                raise ValueError(f"HP shard must be a regular file: {path.name}")
        except Exception:
            stream.close()
            raise
        volume = name.value.split("\\", 4)[3]
        return _Pin(stream, (volume, info.volume_serial, identifier), digest)
    finally:
        if handle is not None:
            _close(handle)


def _checked_layout(array, shape):
    if not isinstance(array, np.ndarray) or array.dtype != np.float64 or array.ndim != 2 or array.shape != shape:
        raise ValueError("HP vector object changed its declared shape or FP64 layout")
    array.flags.writeable = False
    return array


def _map(stream, shape):
    stream.seek(0)
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        dimensions, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
    elif version == (2, 0):
        dimensions, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
    else:
        # Keep NumPy's compatibility with the UTF-8 header version without
        # depending on a private header parser. HP FP64 writers use v1/v2.
        stream.seek(0)
        return _checked_layout(np.load(stream, allow_pickle=False), shape)
    if dtype != np.float64 or len(dimensions) != 2 or dimensions != shape:
        raise ValueError("HP vector object changed its declared shape or FP64 layout")
    return np.memmap(stream, dtype=dtype, mode="r", offset=stream.tell(), shape=dimensions, order="F" if fortran else "C")


def _verify_digest(path, digest, actual):
    if actual != digest:
        raise ValueError(f"Exact source bytes changed: {path} (HP shard SHA-256 mismatch)")


def _snapshot(path, digest, shape):
    """Without an enforceable pin, map only bytes copied into a private file."""
    if hasattr(os, "memfd_create"):
        private_file = os.fdopen(os.memfd_create("amhf-shard", os.MFD_CLOEXEC), "w+b")
    else:
        private_file = TemporaryFile(mode="w+b")
    with private_file as copy, path.open("rb") as source:
        hasher = sha256()
        while chunk := source.read(1024 * 1024):
            copy.write(chunk)
            hasher.update(chunk)
        _verify_digest(path, digest, hasher.hexdigest())
        copy.flush()
        return _map(copy, shape)


class ShardVerifier:
    """Bound verification by live OS handles, independently of mapped arrays."""

    def __init__(self, limit=128):
        if type(limit) is not int or limit <= 0:
            raise ValueError("HP shard verification limit must be a positive integer")
        self.limit = limit
        self._pins = OrderedDict()

    def get(self, root, reference, mapped=None):
        name = reference["name"]
        if Path(name).name != name or ":" in name:
            raise ValueError("HP shard references must be local names")
        path = (root / name).resolve(strict=True)
        if path.parent != root.resolve() or ":" in path.name:
            raise ValueError("HP shard references must be local names")
        digest, shape = reference["sha256"], tuple(reference["shape"])
        candidate = _windows_pin(path, digest)
        if candidate is None:
            return _snapshot(path, digest, shape)

        retained = False
        try:
            key = (candidate.identity, digest)
            mapped_pin = getattr(mapped, "_hp_shard_pin", None)
            prior = self._pins.get(key)
            if (mapped_pin is not None and not mapped_pin.stream.closed
                    and (mapped_pin.identity, mapped_pin.digest) == key):
                # The mapped array itself still owns a live, verified handle.
                pin, result = mapped_pin, _checked_layout(mapped, shape)
            elif prior is not None and not prior.stream.closed:
                pin, result = prior, _map(prior.stream, shape)
            else:
                actual = file_digest(candidate.stream, "sha256").hexdigest()
                _verify_digest(path, digest, actual)
                pin, result = candidate, _map(candidate.stream, shape)
            if isinstance(result, np.memmap):
                result._hp_shard_pin = pin
            self._pins[key] = pin
            self._pins.move_to_end(key)
            if len(self._pins) > self.limit:
                self._pins.popitem(last=False)
            retained = pin is candidate
            return result
        finally:
            if not retained:
                candidate.stream.close()
