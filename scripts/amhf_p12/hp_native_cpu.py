"""Optional CPU gather for prevalidated HP shard rows and caller-owned staging."""

import ctypes
from operator import index
from pathlib import Path
from threading import Lock
from weakref import finalize

import numpy as np


class _Row(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("count", ctypes.c_uint64)]


class NativeFp64Gather:
    """One persistent, bounded gather pool. ctypes releases the GIL during copying."""

    def __init__(self, library, *, workers=1):
        if type(workers) is not int or not 1 <= workers <= 8:
            raise ValueError("The gather pool accepts one to eight CPU workers")
        dll = ctypes.CDLL(str(Path(library).resolve(strict=True)))
        self._dll = dll
        self._lock = Lock()
        dll.amhf_last_error.argtypes = ()
        dll.amhf_last_error.restype = ctypes.c_char_p
        dll.amhf_fp64_gather_create.argtypes = (ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p))
        dll.amhf_fp64_gather_create.restype = ctypes.c_int32
        dll.amhf_fp64_gather_copy.argtypes = (ctypes.c_void_p, ctypes.POINTER(_Row), ctypes.c_uint64,
                                              ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64)
        dll.amhf_fp64_gather_copy.restype = ctypes.c_int32
        dll.amhf_fp64_gather_destroy.argtypes = (ctypes.c_void_p,)
        dll.amhf_fp64_gather_destroy.restype = None
        self._handle = ctypes.c_void_p()
        self._checked(dll.amhf_fp64_gather_create(workers, ctypes.byref(self._handle)))
        self._release = finalize(self, dll.amhf_fp64_gather_destroy, self._handle)

    def _checked(self, code):
        if code:
            detail = self._dll.amhf_last_error().decode("utf-8", errors="replace")
            if code == 1:
                raise ValueError(detail)
            raise RuntimeError(f"Native FP64 gather failed ({code}): {detail}")

    def copy_into(self, rows, out):
        """Copy FP64 bit patterns in row order; keep the input views alive until return."""
        if (not isinstance(out, np.ndarray) or out.ndim != 2 or out.shape[1] < 1
                or out.dtype != np.float64 or not out.flags.c_contiguous
                or not out.flags.aligned or not out.flags.writeable):
            raise ValueError("Gather output must be writable, aligned C-contiguous FP64 rows")
        sources = tuple(rows)
        count, width = out.shape
        if len(sources) != count:
            raise ValueError("Gather output and input row counts differ")
        entries = (_Row * count)()
        for i, row in enumerate(sources):
            if (not isinstance(row, np.ndarray) or row.shape != (width,) or row.dtype != np.float64
                    or not row.flags.c_contiguous or not row.flags.aligned):
                raise ValueError("Gather inputs must be aligned C-contiguous FP64 rows of equal width")
            entries[i] = _Row(row.ctypes.data, width)
        with self._lock:
            if not self._release.alive:
                raise RuntimeError("The native FP64 gather pool is closed")
            self._checked(self._dll.amhf_fp64_gather_copy(self._handle, entries, count, width,
                                                         out.ctypes.data, out.size))
        return out

    def close(self):
        with self._lock:
            self._release()

    def __enter__(self):
        if not self._release.alive:
            raise RuntimeError("The native FP64 gather pool is closed")
        return self

    def __exit__(self, *exc):
        self.close()


def materialized_stage_rows(family, indices):
    """Return verified source views for RHS, teacher and cached iterate, in plan order."""
    data = family.hp_data
    if data is None or data.row["split"] != "train":
        raise ValueError("Native stage gather requires a qualified HP TRAIN family")
    loads, teachers, iterates = [], [], []
    for selected in indices:
        parent_index, stage, stage_arrays = data.recipe(index(selected))
        if stage is None or "vector_row" not in stage or not stage["certificate"]["resolved"]:
            raise ValueError("Native stage gather requires an admitted materialized stage recipe")
        parent, parent_arrays = data.parents[parent_index]
        parent_row, stage_row = parent["vector_row"], stage["vector_row"]
        loads.append(data.maps.get(parent_arrays["rhs"])[parent_row])
        teachers.append(data.maps.get(parent_arrays["teacher"])[parent_row])
        iterates.append(data.maps.get(stage_arrays["iterate"])[stage_row])
    return loads, teachers, iterates
