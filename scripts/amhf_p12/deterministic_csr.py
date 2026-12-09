"""Deterministic FP64 CSR row action on CUDA through the cuSPARSE library loaded by PyTorch.

``torch.sparse.mm`` on CUDA is not bitwise repeatable for the R2 operators (irregular rows up
to 26 373 coefficients): repeated calls with the same inputs differ in the last bits, and the
energy anchors e'Ae/t'At amplify that by cancellation. cuSPARSE SpMV with CUSPARSE_SPMV_CSR_ALG2
was qualified on the real operator to be bitwise repeatable across repeats, cold/warm calls,
input alignment, allocator churn and operator switching, and independent of the batch width
because every row vector is one call. SpMM CSR_ALG3 is repeatable only at a fixed width.

The original CSR arrays of the PyTorch tensor are used directly: no copy, no densification,
no padding. Calls run on the current PyTorch stream with an allocator-owned workspace.
"""

import ctypes as C
from functools import lru_cache
from hashlib import file_digest
import sys
import threading
from pathlib import Path

import torch

REVISION = "amhf-deterministic-csr/spmv-csr-alg2/1"
_SPMV_CSR_ALG2 = 3
_R64F, _BASE0, _NON_TRANSPOSE = 1, 0, 0
_INDEX = {torch.int32: 2, torch.int64: 3}
_LOCAL = threading.local()
_LOAD = threading.Lock()


class DeterministicCSRError(RuntimeError):
    pass


def _library_path():
    lib = Path(torch.__file__).resolve().parent / "lib"
    pattern = "cusparse64_*.dll" if sys.platform == "win32" else "libcusparse.so*"
    found = sorted(lib.glob(pattern))
    if not found and sys.platform != "win32":
        import nvidia.cusparse  # pip wheel layout used by Linux PyTorch builds

        found = sorted((Path(nvidia.cusparse.__path__[0]) / "lib").glob(pattern))
    if not found:
        raise DeterministicCSRError("The cuSPARSE library loaded by PyTorch was not found")
    return found[0]


@lru_cache(maxsize=1)
def _library():
    with _LOAD:
        path = _library_path()
        lib = C.CDLL(str(path))
        p, i64, sz = C.c_void_p, C.c_int64, C.c_size_t
        signatures = {
            "cusparseGetProperty": (C.c_int, C.POINTER(C.c_int)),
            "cusparseCreate": (C.POINTER(p),),
            "cusparseSetStream": (p, p),
            "cusparseCreateCsr": (C.POINTER(p), i64, i64, i64, p, p, p, C.c_int, C.c_int, C.c_int, C.c_int),
            "cusparseDestroySpMat": (p,),
            "cusparseCreateDnVec": (C.POINTER(p), i64, p, C.c_int),
            "cusparseDestroyDnVec": (p,),
            "cusparseSpMV_bufferSize": (p, C.c_int, p, p, p, p, p, C.c_int, C.c_int, C.POINTER(sz)),
            "cusparseSpMV": (p, C.c_int, p, p, p, p, p, C.c_int, C.c_int, p),
        }
        for name, argtypes in signatures.items():
            function = getattr(lib, name)
            function.argtypes, function.restype = argtypes, C.c_int
        return path, lib


def _check(status, what):
    if status != 0:
        raise DeterministicCSRError(f"cuSPARSE {what} failed with status {status}")


@lru_cache(maxsize=1)
def library_identity():
    """Version and bytes of the cuSPARSE library executing the mechanical action."""
    path, lib = _library()
    version = []
    for prop in range(3):
        value = C.c_int()
        _check(lib.cusparseGetProperty(prop, C.byref(value)), "version query")
        version.append(value.value)
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    return dict(revision=REVISION, library=path.name, version=".".join(map(str, version)), sha256=digest,
                algorithm="CUSPARSE_SPMV_CSR_ALG2", torch=torch.__version__, torch_cuda=torch.version.cuda)


def _handle(device):
    handles = getattr(_LOCAL, "handles", None)
    if handles is None:
        handles = _LOCAL.handles = {}
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in handles:
        _, lib = _library()
        handle = C.c_void_p()
        with torch.cuda.device(index):
            _check(lib.cusparseCreate(C.byref(handle)), "handle creation")
        handles[index] = handle
    return handles[index]


def csr_rows(matrix, rows):
    """Return (matrix @ rows.T).T for FP64 row vectors, deterministically on CUDA."""
    if not rows.is_cuda:
        return torch.sparse.mm(matrix, rows.T.contiguous()).T
    if matrix.layout != torch.sparse_csr or matrix.device != rows.device:
        raise ValueError("The deterministic CSR action requires a CSR operator on the rows' device")
    if rows.dtype != torch.float64 or matrix.dtype != torch.float64 or rows.ndim != 2:
        raise ValueError("The deterministic CSR action requires FP64 row vectors")
    crow, column, values = matrix.crow_indices(), matrix.col_indices(), matrix.values()
    if crow.dtype != column.dtype or crow.dtype not in _INDEX:
        raise ValueError("The deterministic CSR action requires int32 or int64 CSR indices")
    m, n = matrix.shape
    if rows.shape[1] != n:
        raise ValueError("Row vectors and CSR operator have different supports")
    rows = rows.contiguous()
    out = torch.empty((rows.shape[0], m), dtype=torch.float64, device=rows.device)
    if rows.shape[0] == 0 or m == 0:
        return out
    if values.numel() == 0:
        return out.zero_()
    _, lib = _library()
    device = rows.device
    with torch.cuda.device(device):
        handle = _handle(device)
        _check(lib.cusparseSetStream(handle, C.c_void_p(torch.cuda.current_stream(device).cuda_stream)), "stream binding")
        index = _INDEX[crow.dtype]
        descriptor = C.c_void_p()
        _check(lib.cusparseCreateCsr(C.byref(descriptor), m, n, values.numel(), crow.data_ptr(), column.data_ptr(),
                                     values.data_ptr(), index, index, _BASE0, _R64F), "CSR descriptor")
        one, zero = C.c_double(1.), C.c_double(0.)
        try:
            for i in range(rows.shape[0]):
                x_vec, y_vec = C.c_void_p(), C.c_void_p()
                _check(lib.cusparseCreateDnVec(C.byref(x_vec), n, rows[i].data_ptr(), _R64F), "input vector")
                try:
                    _check(lib.cusparseCreateDnVec(C.byref(y_vec), m, out[i].data_ptr(), _R64F), "output vector")
                    try:
                        size = C.c_size_t()
                        args = (handle, _NON_TRANSPOSE, C.byref(one), descriptor, x_vec, C.byref(zero), y_vec,
                                _R64F, _SPMV_CSR_ALG2)
                        _check(lib.cusparseSpMV_bufferSize(*args, C.byref(size)), "workspace query")
                        workspace = torch.empty(max(size.value, 16), dtype=torch.uint8, device=device)
                        _check(lib.cusparseSpMV(*args, workspace.data_ptr()), "SpMV CSR_ALG2")
                    finally:
                        lib.cusparseDestroyDnVec(y_vec)
                finally:
                    lib.cusparseDestroyDnVec(x_vec)
        finally:
            lib.cusparseDestroySpMat(descriptor)
    return out
