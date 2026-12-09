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
    from scripts.amhf_p12.hp_storage import _vector_sha

    data = family.hp_data
    if data is None or data.row["split"] != "train":
        raise ValueError("Native stage gather requires a qualified HP TRAIN family")
    loads, teachers, iterates = [], [], []
    for selected in indices:
        recipe_index = _bound_index(selected, len(data.recipes), "Recipe index")
        parent_index, stage, stage_arrays = data.recipe(recipe_index)
        if stage is None or "vector_row" not in stage or stage["certificate"]["resolved"] is not True:
            raise ValueError("Native stage gather requires an admitted materialized stage recipe")
        parent, parent_arrays = data.parents[_bound_index(parent_index, len(data.parents), "Parent index")]
        if stage["parent_id"] != parent["parent_id"]:
            raise ValueError("Materialized stage references a different parent")
        rhs = data.maps.get(parent_arrays["rhs"])
        teacher = data.maps.get(parent_arrays["teacher"])
        iterate = data.maps.get(stage_arrays["iterate"])
        if rhs.shape != teacher.shape or rhs.shape[1] != iterate.shape[1]:
            raise ValueError("The admitted stage and parent FP64 shard dimensions differ")
        parent_row = _bound_index(parent["vector_row"], rhs.shape[0], "Parent vector row")
        stage_row = _bound_index(stage["vector_row"], iterate.shape[0], "Stage vector row")
        cached = iterate[stage_row]
        if _vector_sha(cached) != stage["iterate_sha256"]:
            raise ValueError("Materialized stage does not match its certified iterate SHA-256")
        loads.append(rhs[parent_row])
        teachers.append(teacher[parent_row])
        iterates.append(cached)
    return loads, teachers, iterates


def _bound_index(value, size, label):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{label} must be an integer")
    try:
        offset = index(value)
    except TypeError as error:
        raise ValueError(f"{label} must be an integer") from error
    if not 0 <= offset < size:
        raise ValueError(f"{label} is outside the bound array")
    return offset
