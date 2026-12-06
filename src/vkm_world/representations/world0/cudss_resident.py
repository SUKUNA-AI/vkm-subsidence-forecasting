"""Optional, explicitly configured cuDSS provider for ResidentFactorCache."""

import ctypes as ct
from hashlib import file_digest
from pathlib import Path
import re

import numpy as np


_INT = ct.c_int32
_BYTES = ct.c_uint64
_PTR = ct.c_void_p
_DOUBLE = ct.c_double
_DEVICE = re.compile(r"cuda:(0|[1-9][0-9]*)")


class _Report(ct.Structure):
    _fields_ = [
        ("version", _INT * 3),
        ("stage", _INT),
        ("cudss_status", _INT),
        ("cuda_status", _INT),
        ("matrix_info", _INT),
        ("cleanup_errors", _INT),
        ("estimates", ct.c_int64 * 16),
        ("peak_requested", _BYTES),
        ("peak_pool_reserved", _BYTES),
        ("available_before_factor", _BYTES),
        ("failed_request", _BYTES),
        ("h2d_ms", _DOUBLE),
        ("analysis_ms", _DOUBLE),
        ("factor_ms", _DOUBLE),
        ("first_solve_ms", _DOUBLE),
        ("reuse_solve_ms", _DOUBLE * 3),
        ("d2h_ms", _DOUBLE),
        ("second_h2d_ms", _DOUBLE),
        ("refactor_ms", _DOUBLE),
        ("refactor_solve_ms", _DOUBLE),
        ("second_d2h_ms", _DOUBLE),
    ]


class CudssFailure(ArithmeticError):
    def __init__(self, operation, status, report):
        self.operation = operation
        self.status = status
        self.report = report
        super().__init__(f"cuDSS {operation} failed ({status}, stage {report.stage}, "
                         f"vendor {report.cudss_status}, CUDA {report.cuda_status}, "
                         f"matrix {report.matrix_info}, cleanup {report.cleanup_errors})")


class CudssResidentProvider:
    """Explicit DLL binding. Callers must hold the approved GPU lease."""

    def __init__(self, library, *, expected_version, reserve_bytes, host_estimate_bytes):
        if any(type(value) is not int or not 0 < value < 2 ** 64
               for value in (reserve_bytes, host_estimate_bytes)):
            raise ValueError("Positive device reserve and host estimate cap required")
        filename = Path(library).resolve(strict=True)
        with filename.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        dll = ct.CDLL(str(filename))
        get_version = dll.p10_cudss_resident_version
        get_version.argtypes = [ct.POINTER(_INT)]
        get_version.restype = _INT
        version = (_INT * 3)()
        if get_version(version) or tuple(version) != expected_version:
            raise RuntimeError(f"Unexpected cuDSS version: {tuple(version)}")
        self.version = f"cudss-{'.'.join(map(str, version))}/sha256:{digest}"
        self._reserve = reserve_bytes
        self._host_estimate = host_estimate_bytes
        self._valid = True
        report = ct.POINTER(_Report)
        self._create = dll.p10_cudss_resident_create
        self._create.argtypes = [
            _INT, _INT, _INT, _INT, _PTR, _PTR, _PTR, _BYTES, _BYTES, _BYTES,
            ct.POINTER(_PTR), report,
        ]
        self._solve = dll.p10_cudss_resident_solve
        self._solve.argtypes = [_PTR, _PTR, _PTR, report]
        self._refactor = dll.p10_cudss_resident_refactor
        self._refactor.argtypes = [_PTR, _PTR, report]
        self._close = dll.p10_cudss_resident_close
        self._close.argtypes = [_PTR, report]
        for operation in (self._create, self._solve, self._refactor, self._close):
            operation.restype = _INT

    def _check(self, operation, status, report):
        if status:
            if status == -12 or report.cleanup_errors:
                self._valid = False
            raise CudssFailure(operation, status, report)

    def __call__(self, matrix, request):
        device = _DEVICE.fullmatch(request.device)
        if (not self._valid or device is None or request.stream != "private"
                or request.backend_version != self.version
                or max(int(device[1]), request.width) >= 2 ** 31
                or request.reservation_bytes >= 2 ** 64):
            raise ValueError("cuDSS resident bindings, integer limits or device scope changed")
        handle, report = _PTR(), _Report()
        status = self._create(
            int(device[1]), matrix.size, len(matrix.values), request.width,
            matrix.rows.ctypes.data, matrix.columns.ctypes.data, matrix.values.ctypes.data,
            request.reservation_bytes, self._reserve, self._host_estimate,
            ct.byref(handle), ct.byref(report),
        )
        if status and handle:
            cleanup = _Report()
            self._check("close failed creation", self._close(handle, ct.byref(cleanup)), cleanup)
        self._check("create", status, report)
        if not handle:
            self._valid = False
            raise RuntimeError("cuDSS returned an empty handle")
        return _CudssFactor(self, handle, (matrix.size, request.width), matrix.structure_sha256, report)


class _CudssFactor:
    def __init__(self, provider, handle, shape, structure_sha256, creation):
        self._provider = provider
        self._handle = handle
        self._shape = shape
        self._structure_sha256 = structure_sha256
        self._setup_metrics = (
            ("upload_matrix_ms", creation.h2d_ms),
            ("analysis_ms", creation.analysis_ms),
            ("factor_ms", creation.factor_ms),
            ("gpu_estimate_bytes", creation.estimates[1]),
            ("host_estimate_bytes", creation.estimates[3]),
            ("free_before_factor_bytes", creation.available_before_factor),
        )
        self.metrics = ()

    def solve(self, rhs):
        if not self._handle or not self._provider._valid:
            raise RuntimeError("cuDSS factor owner is closed")
        if rhs.shape != self._shape or rhs.dtype != np.float64 or not rhs.flags.f_contiguous:
            raise ValueError("cuDSS requires the bound FP64 column-major right-hand sides")
        out = np.empty_like(rhs)
        report = _Report()
        status = self._provider._solve(self._handle, rhs.ctypes.data, out.ctypes.data, ct.byref(report))
        self._provider._check("solve", status, report)
        self.metrics = self._setup_metrics + (
            ("h2d_rhs_ms", report.h2d_ms),
            ("solve_phase_ms", report.first_solve_ms),
            ("d2h_solution_ms", report.d2h_ms),
            ("peak_allocator_bytes", report.peak_requested),
        )
        self._setup_metrics = ()
        return out

    def refactor(self, matrix):
        if (not self._handle or not self._provider._valid
                or matrix.structure_sha256 != self._structure_sha256):
            raise ValueError("cuDSS refactor requires its exact bound sparsity pattern and valid owner")
        report = _Report()
        status = self._provider._refactor(self._handle, matrix.values.ctypes.data, ct.byref(report))
        self._provider._check("refactor", status, report)
        self._setup_metrics = (
            ("upload_values_ms", report.second_h2d_ms),
            ("refactor_ms", report.refactor_ms),
        )

    def close(self):
        if self._handle:
            handle, self._handle = self._handle, None
            report = _Report()
            status = self._provider._close(handle, ct.byref(report))
            self._provider._check("close", status, report)
