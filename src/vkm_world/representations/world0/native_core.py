"""Opt-in C ABI for fixed FP64 CSR actions on explicit host buffers."""

from __future__ import annotations

from contextlib import ExitStack
import ctypes
from enum import IntEnum
from operator import index
import os
from pathlib import Path
from threading import RLock
import weakref

import numpy as np


class Backend(IntEnum):
    CPU_REFERENCE = 0
    CUDA_SPMM = 1
    CUDA_INDEPENDENT_SPMV = 2


class Layout(IntEnum):
    ROW_MAJOR = 0
    COLUMN_MAJOR = 1


class NativeCoreError(RuntimeError):
    """The native backend rejected the operation without publishing a result."""

    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class _Runtime(ctypes.Structure):
    _fields_ = [(name, ctypes.c_int32) for name in (
        "abi_version", "cuda_enabled", "cuda_runtime", "cuda_driver",
        "device_major", "device_minor", "cusparse_version",
    )]


_i32 = ctypes.c_int32
_u64 = ctypes.c_uint64
_ptr = ctypes.c_void_p
_f64 = ctypes.c_double
_iptr = ctypes.POINTER(_i32)
_dptr = ctypes.POINTER(_f64)
_int32_max = np.iinfo(np.int32).max


def _integer(value, name, maximum, *, minimum=0):
    value = index(value)
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} outside the native ABI range [{minimum}, {maximum}]")
    return value


def _index_array(value):
    array = np.asarray(value)
    if array.ndim != 1 or array.dtype.kind not in "iu":
        raise TypeError("CSR index buffers must be one-dimensional integer arrays")
    if array.size and (int(array.min()) < 0 or int(array.max()) > _int32_max):
        raise OverflowError("CSR index buffer exceeds the signed int32 backend")
    return np.ascontiguousarray(array, dtype=np.int32)


def _double_array(value, *, shape=None):
    array = np.asarray(value)
    if array.dtype != np.dtype(np.float64):
        raise TypeError("The native core accepts explicit FP64 host arrays")
    if shape is not None and array.shape != shape:
        raise ValueError(f"Native buffer must have shape {shape}")
    return array


class NativeCore:
    """Load one ABI version from an explicit Windows DLL or Linux .so path.

    The library never borrows Torch storage or a Torch stream. The CUDA plan
    uses its own stream with explicit host transfers and waits before returning.
    """

    def __init__(self, library, *, dll_directories=()):
        library = Path(library)
        if not library.is_absolute():
            raise ValueError("An absolute native library path is required")
        self.path = library.resolve(strict=True)
        with ExitStack() as stack:
            if os.name == "nt":
                for directory in dll_directories:
                    stack.enter_context(os.add_dll_directory(str(Path(directory).resolve(strict=True))))
            self._library = lib = ctypes.CDLL(str(self.path))

        signatures = {
            "amhf_abi_version": ((), _i32),
            "amhf_last_error": ((), ctypes.c_char_p),
            "amhf_query_runtime": ((_i32, _i32, ctypes.POINTER(_Runtime)), _i32),
            "amhf_cuda_probe": ((_i32, _iptr, _dptr), _i32),
            "amhf_csr_create": (
                (_i32, _i32, _i32, _iptr, _u64, _iptr, _u64, _dptr, _u64,
                 _i32, _i32, _i32, _i32, _u64, _u64, ctypes.POINTER(_ptr)), _i32
            ),
            "amhf_csr_destroy": ((_ptr,), None),
            "amhf_csr_upload": ((_ptr, _dptr, _u64), _i32),
            "amhf_csr_execute": ((_ptr, _i32, _dptr), _i32),
            "amhf_csr_download": ((_ptr, _dptr, _u64), _i32),
            "amhf_csr_resident_bytes": ((_ptr, ctypes.POINTER(_u64)), _i32),
        }
        for name, (arguments, result) in signatures.items():
            function = getattr(lib, name)
            function.argtypes = arguments
            function.restype = result
        if lib.amhf_abi_version() != 1:
            raise NativeCoreError(2, "Unsupported AMHF native core ABI version")

    def _checked(self, status):
        if status:
            raw = self._library.amhf_last_error()
            detail = raw.decode("utf-8", errors="replace") if raw else "No native error detail"
            raise NativeCoreError(status, detail)

    def runtime(self, backend=Backend.CPU_REFERENCE, *, device=0):
        """Read the actual linked versions and device capability when requested."""
        entry = _Runtime()
        device = _integer(device, "device", _int32_max)
        self._checked(self._library.amhf_query_runtime(Backend(backend), device, ctypes.byref(entry)))
        return {name: getattr(entry, name) for name, _ in entry._fields_}

    def cuda_probe(self, *, device=0):
        """Launch the native CUDA FP64 probe and report compiled binary architecture."""
        architecture, value = _i32(), _f64()
        device = _integer(device, "device", _int32_max)
        self._checked(self._library.amhf_cuda_probe(device, ctypes.byref(architecture), ctypes.byref(value)))
        return {"binary_version": architecture.value, "value": value.value}

    def csr_plan(
        self, matrix, width, *, backend=Backend.CPU_REFERENCE, layout=Layout.ROW_MAJOR,
        device=0, allocation_limit=15 * 2**30, device_reserve=2**30,
    ):
        """Bind one immutable exact CSR operator, device, width and dense layout."""
        if getattr(matrix, "format", None) != "csr":
            raise TypeError("An explicit canonical CSR operator is required")
        rows, columns = (_integer(dim, "dimension", _int32_max, minimum=1) for dim in matrix.shape)
        width = _integer(width, "RHS width", _int32_max, minimum=1)
        device = _integer(device, "device", _int32_max)
        allocation_limit = _integer(allocation_limit, "device allocation limit", 2**64 - 1)
        device_reserve = _integer(device_reserve, "device reserve", 2**64 - 1)
        pointers = _index_array(matrix.indptr)
        columns_idx = _index_array(matrix.indices)
        coefficients = np.ascontiguousarray(_double_array(matrix.data))
        entries = _integer(coefficients.size, "CSR entries", _int32_max)
        if coefficients.ndim != 1:
            raise ValueError("CSR coefficients must be one-dimensional")
        backend, layout = Backend(backend), Layout(layout)
        handle = _ptr()
        self._checked(self._library.amhf_csr_create(
            rows, columns, entries,
            pointers.ctypes.data_as(_iptr), pointers.size,
            columns_idx.ctypes.data_as(_iptr), columns_idx.size,
            coefficients.ctypes.data_as(_dptr), coefficients.size,
            width, layout, backend, device, allocation_limit, device_reserve, ctypes.byref(handle),
        ))
        return NativeCsrPlan(self, handle, (rows, columns), width, backend, layout, device)


class NativeCsrPlan:
    """Serialize calls on one owned, fixed-layout CSR plan."""

    def __init__(self, core, handle, shape, width, backend, layout, device):
        self._core = core
        self._handle = handle
        self._lock = RLock()
        self._release = weakref.finalize(self, core._library.amhf_csr_destroy, handle)
        self.shape = shape
        self.width = width
        self.backend = backend
        self.layout = layout
        self.device = device

    def _live(self):
        if not self._release.alive:
            raise RuntimeError("The native CSR plan is closed")

    def close(self):
        with self._lock:
            self._release()

    def __enter__(self):
        self._live()
        return self

    def __exit__(self, *_exception):
        self.close()

    @property
    def resident_bytes(self):
        with self._lock:
            self._live()
            output = _u64()
            self._core._checked(self._core._library.amhf_csr_resident_bytes(self._handle, ctypes.byref(output)))
            return output.value

    def upload(self, rhs):
        """Upload a complete host RHS block, copying to the requested layout if needed."""
        array = _double_array(rhs, shape=(self.shape[1], self.width))
        array = np.asfortranarray(array) if self.layout == Layout.COLUMN_MAJOR else np.ascontiguousarray(array)
        with self._lock:
            self._live()
            self._core._checked(self._core._library.amhf_csr_upload(
                self._handle, array.ctypes.data_as(_dptr), array.size,
            ))

    def execute(self, repetitions=1):
        """Apply the resident operator and return device or CPU execution milliseconds."""
        repetitions = _integer(repetitions, "repetitions", _int32_max, minimum=1)
        with self._lock:
            self._live()
            elapsed = _f64()
            self._core._checked(self._core._library.amhf_csr_execute(self._handle, repetitions, ctypes.byref(elapsed)))
            return elapsed.value

    def download(self):
        """Copy the completed result to a newly owned FP64 host array."""
        order = "F" if self.layout == Layout.COLUMN_MAJOR else "C"
        output = np.empty((self.shape[0], self.width), dtype=np.float64, order=order)
        with self._lock:
            self._live()
            self._core._checked(self._core._library.amhf_csr_download(
                self._handle, output.ctypes.data_as(_dptr), output.size,
            ))
        return output

    def apply(self, rhs):
        """Apply over the full host boundary while serializing the transaction."""
        with self._lock:
            self.upload(rhs)
            self.execute()
            return self.download()
