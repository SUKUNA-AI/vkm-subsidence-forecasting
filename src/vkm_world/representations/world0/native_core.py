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
_lptr = ctypes.POINTER(ctypes.c_int64)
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


        trial_tail = (_i32, _i32, _u64, _u64, _dptr)
        optional = {
            "amhf_maxwell_be_trial": (_i32, _i32, _i32, _dptr, _u64, _dptr, _u64,
                                       _dptr, _u64, _dptr, _u64, *trial_tail),
            "amhf_segment_work": (_lptr, _u64, _dptr, _dptr, _dptr, _u64,
                                  _dptr, _u64, *trial_tail),
            "amhf_maxwell_work_dense": (_i32, _i32, _i32, _dptr, _u64, _dptr, _u64,
                                         _dptr, _dptr, _u64, _dptr, _dptr, _u64,
                                         _dptr, _u64, _dptr, _u64, *trial_tail),
            "amhf_schur_from_lower": (_i32, _i32, _i32, _dptr, _u64, _dptr, _u64,
                                       _dptr, _u64, _dptr, _u64, *trial_tail),
            "amhf_affine_prefix": (_i32, _i32, _dptr, _dptr, _u64, _dptr, _u64,
                                   _dptr, _u64, *trial_tail),
        }
        for name, arguments in optional.items():
            function = getattr(lib, name, None)
            if function is not None:
                function.argtypes = arguments
                function.restype = _i32

    def _trial(self, name, arguments, output, device, allocation_limit, device_reserve):
        function = getattr(self._library, name, None)
        if function is None:
            raise NativeCoreError(2, "This binary does not implement the optional trial primitive")
        backend = Backend.CPU_REFERENCE if device is None else Backend.CUDA_SPMM
        index = 0 if device is None else _integer(device, "device", _int32_max)
        limit = _integer(allocation_limit, "device allocation limit", 2**64 - 1)
        reserve = _integer(device_reserve, "device reserve", 2**64 - 1)
        elapsed = _f64()
        self._checked(function(*arguments, *self._view_args(output), backend, index, limit, reserve,
                               ctypes.byref(elapsed)))
        return output, elapsed.value

    @staticmethod
    def _view_args(array):
        return array.ctypes.data_as(_dptr), array.size

    @staticmethod
    def _real_block(value, shape):
        return np.ascontiguousarray(_double_array(value, shape=shape))

    @staticmethod
    def _dimensions(array, rank):
        if array.ndim != rank:
            raise ValueError(f"Native trial input must have rank {rank}")
        return tuple(_integer(d, "trial dimension", _int32_max, minimum=1) for d in array.shape)

    def maxwell_be_trial(self, old, drive, ratios, *, device=None,
                         allocation_limit=15 * 2**30, device_reserve=2**30):
        """Return detached stable backward-Euler trial memory and kernel milliseconds."""
        old = np.ascontiguousarray(_double_array(old))
        batches, groups, coordinates = self._dimensions(old, 3)
        drive = self._real_block(drive, (batches, coordinates))
        ratios = self._real_block(ratios, (batches, groups))
        raw = (batches, groups, coordinates, *self._view_args(old), *self._view_args(drive),
               *self._view_args(ratios))
        return self._trial("amhf_maxwell_be_trial", raw, np.empty_like(old),
                           device, allocation_limit, device_reserve)

    def segment_work(self, offsets, effort, trace, weights, *, device=None,
                     allocation_limit=15 * 2**30, device_reserve=2**30):
        """Return one signed weighted work contraction per packed incidence."""
        offsets = np.asarray(offsets)
        if offsets.ndim != 1 or offsets.dtype != np.dtype(np.int64) or offsets.size < 2:
            raise ValueError("Expected explicit one-dimensional int64 incidence offsets")
        offsets = np.ascontiguousarray(offsets)
        effort = np.ascontiguousarray(_double_array(effort))
        if effort.ndim != 1:
            raise ValueError("Expected a flat packed effort vector")
        trace = self._real_block(trace, effort.shape)
        weights = self._real_block(weights, effort.shape)
        raw = (offsets.ctypes.data_as(_lptr), offsets.size, effort.ctypes.data_as(_dptr),
               trace.ctypes.data_as(_dptr), weights.ctypes.data_as(_dptr), effort.size)
        return self._trial("amhf_segment_work", raw, np.empty(offsets.size - 1),
                           device, allocation_limit, device_reserve)

    def maxwell_work_dense(self, elastic, stiffness, u0, u1, q0, q1, ratios, *, device=None,
                           allocation_limit=15 * 2**30, device_reserve=2**30):
        """Return stored change, physical dissipation and algorithmic excess per detached step."""
        q0 = np.ascontiguousarray(_double_array(q0))
        batches, groups, coordinates = self._dimensions(q0, 3)
        q1 = self._real_block(q1, q0.shape)
        u0 = self._real_block(u0, (batches, coordinates))
        u1 = self._real_block(u1, u0.shape)
        elastic = self._real_block(elastic, (coordinates, coordinates))
        stiffness = self._real_block(stiffness, (groups, coordinates, coordinates))
        ratios = self._real_block(ratios, (batches, groups))
        raw = (batches, groups, coordinates, *self._view_args(elastic), *self._view_args(stiffness),
               u0.ctypes.data_as(_dptr), u1.ctypes.data_as(_dptr), u0.size,
               q0.ctypes.data_as(_dptr), q1.ctypes.data_as(_dptr), q0.size, *self._view_args(ratios))
        return self._trial("amhf_maxwell_work_dense", raw, np.empty((batches, 3)),
                           device, allocation_limit, device_reserve)

    def schur_from_lower(self, lower, coupling, retained, *, device=None,
                         allocation_limit=15 * 2**30, device_reserve=2**30):
        """Apply local Schur condensation from a qualified SPD interior factor."""
        lower = np.ascontiguousarray(_double_array(lower))
        batches, interior, inner_columns = self._dimensions(lower, 3)
        coupling = np.ascontiguousarray(_double_array(coupling))
        actual_batches, coupling_rows, ports = self._dimensions(coupling, 3)
        if interior != inner_columns or actual_batches != batches or coupling_rows != interior:
            raise ValueError("Interior factors and coupling have incompatible shapes")
        retained = self._real_block(retained, (batches, ports, ports))
        raw = (batches, interior, ports, *self._view_args(lower), *self._view_args(coupling),
               *self._view_args(retained))
        return self._trial("amhf_schur_from_lower", raw, np.empty_like(retained),
                           device, allocation_limit, device_reserve)

    def affine_prefix(self, a, b, initial, *, device=None,
                      allocation_limit=15 * 2**30, device_reserve=2**30):
        """Return detached states for prescribed time-major FP64 affine transforms.

        CUDA uses grouped FP64 mantissas with a wider exponent. A computed state
        outside the normal range or cancellation involving an out-of-range term
        raises NativeCoreError (status 2). The caller can select the CPU reference.
        """
        a = np.ascontiguousarray(_double_array(a))
        steps, lanes = self._dimensions(a, 2)
        b = self._real_block(b, a.shape)
        initial = self._real_block(initial, (lanes,))
        raw = (steps, lanes, a.ctypes.data_as(_dptr), *self._view_args(b), *self._view_args(initial))
        return self._trial("amhf_affine_prefix", raw, np.empty_like(a),
                           device, allocation_limit, device_reserve)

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


_resident_library = None
_resident_lock = RLock()


def load_resident_ops(library):
    """Load the opt-in ATen core and register fake and dense-RHS gradient rules."""
    import torch

    global _resident_library
    path = Path(library).resolve(strict=True)
    with _resident_lock:
        if _resident_library is not None:
            if _resident_library != path:
                raise RuntimeError("The AMHF Torch ABI is already bound to another library")
            return
        torch.ops.load_library(str(path))

        @torch.library.register_fake("amhf_native::csr_apply")
        def fake_csr(crow, column, values, rhs, adjoint_crow=None, adjoint_column=None, adjoint_values=None):
            return rhs.new_empty((crow.shape[0] - 1, *rhs.shape[1:]))

        @torch.library.register_fake("amhf_native::be_trial")
        def fake_be(old, drive, ratios):
            return old.new_empty(old.shape)

        @torch.library.register_fake("amhf_native::maxwell_work")
        def fake_maxwell_work(elastic, stiffness, u0, u1, q0, q1, ratios):
            return q0.new_empty((q0.shape[0], 3))

        @torch.library.register_fake("amhf_native::schur_affine")
        def fake_schur_affine(lower, coupling, retained, interior_rhs, port_rhs):
            return retained.new_empty(retained.shape), port_rhs.new_empty(port_rhs.shape)

        if hasattr(torch.ops.amhf_native, "affine_prefix"):
            @torch.library.register_fake("amhf_native::affine_prefix")
            def fake_affine_prefix(a, b, initial):
                return a.new_empty(a.shape), a.new_empty((), dtype=torch.bool)

        if hasattr(torch.ops.amhf_native, "cute_port_apply"):
            @torch.library.register_fake("amhf_native::cute_port_apply")
            def fake_cute_port_apply(matrix, displacement, affine):
                return displacement.new_empty(displacement.shape)

        def setup_csr(ctx, inputs, output):
            crow, column, values, rhs, adjoint_crow, adjoint_column, adjoint_values = inputs
            if rhs.requires_grad:
                if adjoint_crow is None:
                    raise RuntimeError("AMHF dense-RHS autograd requires the prepared CSR adjoint")
                ctx.save_for_backward(adjoint_crow, adjoint_column, adjoint_values, crow, column, values)

        def backward_csr(ctx, gradient):
            adjoint_crow, adjoint_column, adjoint_values, crow, column, values = ctx.saved_tensors
            rhs_gradient = torch.ops.amhf_native.csr_apply.default(
                adjoint_crow, adjoint_column, adjoint_values, gradient.contiguous(), crow, column, values
            )
            return None, None, None, rhs_gradient, None, None, None

        torch.library.register_autograd("amhf_native::csr_apply", backward_csr, setup_context=setup_csr)
        _resident_library = path


class ResidentCSR:
    """Immutable preprocessed CSR and its signed adjoint on one Torch device.

    Use :meth:`from_scipy` to validate and upload a fixed operator once. The raw
    registered operation expects CSR indices from this admission step. A new
    support, geometry or matrix requires a new plan. Resident tensors may be
    read concurrently. The caller must order any preceding writes to its RHS
    before submitting work on the current stream.
    """

    def __init__(self, direct, adjoint, shape, ready):
        self._direct = direct
        self._adjoint = adjoint
        self._shape = shape
        self._ready = ready
        self._versions = tuple(buffer._version for buffer in (*direct, *adjoint))

    @classmethod
    def from_scipy(cls, operator, *, device):
        """Freeze a SciPy CSR-compatible operator and its adjoint in FP64."""
        import torch
        from scipy import sparse

        if _resident_library is None:
            raise RuntimeError("Load the optional AMHF resident library first")
        if not sparse.issparse(operator):
            raise TypeError("AMHF resident plan requires a SciPy sparse operator")
        csr = operator.tocsr(copy=True)
        for dimension in csr.shape:
            _integer(dimension, "CSR dimension", _int32_max, minimum=1)
        csr.check_format(full_check=True)
        _double_array(csr.data)
        csr.sum_duplicates()
        csr.sort_indices()
        transpose = csr.transpose().tocsr(copy=True)

        def upload(matrix):
            indices = (_index_array(matrix.indptr), _index_array(matrix.indices))
            values = _double_array(matrix.data)
            return tuple(torch.tensor(array, device=device) for array in (*indices, values))

        with torch.inference_mode(False):
            direct = upload(csr)
            adjoint = upload(transpose)
            ready = None
            if direct[0].is_cuda:
                ready = torch.cuda.Event()
                ready.record(torch.cuda.current_stream(direct[0].device))
        return cls(direct, adjoint, csr.shape, ready)

    def _multiply(self, rhs, direction, adjoint, input_size):
        import torch

        if rhs.ndim not in (1, 2) or rhs.shape[0] != input_size:
            raise ValueError("AMHF resident RHS shape does not match the admitted operator")
        versions = tuple(buffer._version for buffer in (*self._direct, *self._adjoint))
        if versions != self._versions:
            raise RuntimeError("AMHF resident operator was modified after admission")
        if self._ready is not None:
            torch.cuda.current_stream(direction[0].device).wait_event(self._ready)
        return torch.ops.amhf_native.csr_apply.default(*direction, rhs, *adjoint)

    def apply(self, rhs):
        return self._multiply(rhs, self._direct, self._adjoint, self._shape[1])

    def transpose(self, rhs):
        return self._multiply(rhs, self._adjoint, self._direct, self._shape[0])
