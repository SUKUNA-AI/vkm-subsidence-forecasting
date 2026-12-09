"""Bounded read-only CPU/data profile of the real HP goal-index route.

Cold/warm scans reuse exactly the same admitted tasks. Optional thread scaling
uses independent family-local mmap workspaces and never creates CUDA contexts.
It is a microbenchmark, not a training-throughput or model-quality claim.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import ctypes
from itertools import islice
import json
import os
from pathlib import Path
import platform
import threading
import time

from scripts.amhf_p12 import native_bank as bank
from scripts.amhf_p12 import hp_storage as storage
from scripts.amhf_p12.hp_coverage import save_atomic
from scripts.amhf_p12.hp_goal_replay import scan_family
from scripts.amhf_p11 import train_native_teachers as native_runtime

SCHEMA = "vkm.amhf.hp-data-profile/1"


def memory_status():
    if os.name != "nt":
        try:
            import resource
            return dict(rss_bytes=0, peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                        ram_total_bytes=None, ram_available_bytes=None)
        except Exception:
            return dict(rss_bytes=None, peak_rss_bytes=None, ram_total_bytes=None, ram_available_bytes=None)
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("memory_load", ctypes.c_ulong),
                    ("total", ctypes.c_ulonglong), ("available", ctypes.c_ulonglong),
                    ("total_page", ctypes.c_ulonglong), ("available_page", ctypes.c_ulonglong),
                    ("total_virtual", ctypes.c_ulonglong), ("available_virtual", ctypes.c_ulonglong),
                    ("available_extended", ctypes.c_ulonglong)]
    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("page_faults", ctypes.c_ulong),
                    ("peak_working", ctypes.c_size_t), ("working", ctypes.c_size_t),
                    ("quota_peak_paged", ctypes.c_size_t), ("quota_paged", ctypes.c_size_t),
                    ("quota_peak_nonpaged", ctypes.c_size_t), ("quota_nonpaged", ctypes.c_size_t),
                    ("pagefile", ctypes.c_size_t), ("peak_pagefile", ctypes.c_size_t)]
    from ctypes import wintypes
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(MemoryStatus)]
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    if not kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise ctypes.WinError(ctypes.get_last_error())
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    process = kernel32.GetCurrentProcess()
    if not psapi.GetProcessMemoryInfo(process, ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return dict(rss_bytes=counters.working, peak_rss_bytes=counters.peak_working,
                ram_total_bytes=status.total, ram_available_bytes=status.available)


class Metrics:
    def __init__(self):
        self.lock = threading.Lock()
        self.current = None

    def reset(self):
        self.current = Counter()
        return self.current

    def add(self, key, value=1):
        if self.current is not None:
            with self.lock:
                self.current[key] += value

    def snapshot(self):
        with self.lock:
            return dict(self.current)


METRICS = Metrics()
ORIGINAL = {}


def _timed(key, function, *args, **kwargs):
    start = time.perf_counter()
    result = function(*args, **kwargs)
    METRICS.add(key + "_wall_s", time.perf_counter()-start)
    return result


def _install_instrumentation():
    ORIGINAL.update(sha=native_runtime.sha, mmap_get=storage._Mmaps.get,
                    csr_load=bank.sparse.load_npz, family_init=storage.HPFamilyData.__init__,
                    sample=bank.NativeFamily.sample, iterate=bank.NativeFamily.sample_cached_iterate)

    def sha(path):
        METRICS.add("sha_calls")
        METRICS.add("sha_bytes", Path(path).stat().st_size)
        return _timed("sha", ORIGINAL["sha"], path)

    def mmap_get(self, reference):
        key = (reference["name"], reference["sha256"], tuple(reference["shape"]))
        with self.lock:
            hit = key in self.open
            full = len(self.open) >= self.limit
        METRICS.add("mmap_get_calls")
        METRICS.add("mmap_hits" if hit else "mmap_misses")
        if not hit:
            rows, columns = reference["shape"]
            METRICS.add("mmap_logical_bytes", rows*columns*8)
            if full:
                METRICS.add("mmap_evictions")
        return _timed("mmap_get", ORIGINAL["mmap_get"], self, reference)

    def csr_load(*args, **kwargs):
        METRICS.add("csr_load_calls")
        path = args[0] if args else kwargs.get("file")
        if path is not None:
            METRICS.add("csr_bytes", Path(path).stat().st_size)
        return _timed("csr_load", ORIGINAL["csr_load"], *args, **kwargs)

    def family_init(self, *args, **kwargs):
        METRICS.add("family_constructions")
        return _timed("family_init", ORIGINAL["family_init"], self, *args, **kwargs)

    def sample(self, index):
        METRICS.add("parent_teacher_calls")
        return _timed("parent_teacher", ORIGINAL["sample"], self, index)

    def iterate(self, index):
        METRICS.add("iterate_calls")
        return _timed("iterate", ORIGINAL["iterate"], self, index)

    native_runtime.sha = sha
    storage._Mmaps.get = mmap_get
    bank.sparse.load_npz = csr_load
    storage.HPFamilyData.__init__ = family_init
    bank.NativeFamily.sample = sample
    bank.NativeFamily.sample_cached_iterate = iterate


def _restore_instrumentation():
    native_runtime.sha = ORIGINAL["sha"]
    storage._Mmaps.get = ORIGINAL["mmap_get"]
    bank.sparse.load_npz = ORIGINAL["csr_load"]
    storage.HPFamilyData.__init__ = ORIGINAL["family_init"]
    bank.NativeFamily.sample = ORIGINAL["sample"]
    bank.NativeFamily.sample_cached_iterate = ORIGINAL["iterate"]


def _result_counts(result):
    return dict(operator_id=result["operator_id"], eligible=result["counts"].get("eligible", 0),
                materialized=result["counts"].get("materialized", 0),
                unmaterialized=result["counts"].get("unmaterialized", 0), selected=result["selected"])


def _run_scans(families, per_lane, workers):
    METRICS.reset()
    memory_start = memory_status()
    cpu_start = time.process_time()
    start = time.perf_counter()
    if workers == 1:
        results = [scan_family(family, per_lane) for family in families]
    else:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="hp-cpu-data") as pool:
            results = list(pool.map(lambda family: scan_family(family, per_lane), families))
    wall = time.perf_counter()-start
    memory_end = memory_status()
    counters = METRICS.snapshot()
    materialized = sum(row["counts"].get("materialized", 0) for row in results)
    hits, misses = counters.get("mmap_hits", 0), counters.get("mmap_misses", 0)
    sha_wall = counters.get("sha_wall_s", 0.)
    return dict(workers=workers, wall_s=wall, process_cpu_s=time.process_time()-cpu_start,
                families=len(results), eligible=sum(row["counts"].get("eligible", 0) for row in results),
                materialized=materialized, selected=sum(row["selected"] for row in results),
                materialized_recipes_per_s=materialized/wall if wall else None,
                memory_start=memory_start, memory_end=memory_end, counters=counters,
                mmap_hit_rate=hits/(hits+misses) if hits+misses else None,
                sha_logical_mib_per_s=counters.get("sha_bytes", 0)/2**20/sha_wall if sha_wall else None,
                results=[_result_counts(row) for row in results])


def profile(manifest, *, families=4, per_lane=2, workers=(1, 2, 4)):
    source = bank.pin(manifest)
    _install_instrumentation()
    try:
        METRICS.reset()
        load_start = time.perf_counter()
        loaded = list(islice(bank.load_family(manifest, "train"), families))
        load_wall = time.perf_counter()-load_start
        load_metrics = METRICS.snapshot()
        scans = {}
        for position, family in enumerate(loaded):
            scans[f"family_{position}_cold"] = _run_scans([family], per_lane, 1)
            scans[f"family_{position}_warm_same_object"] = _run_scans([family], per_lane, 1)
        scaling = {str(count): _run_scans(loaded, per_lane, count) for count in workers}
    finally:
        _restore_instrumentation()
    if bank.pin(manifest) != source:
        raise ValueError("Profiled bank manifest changed")
    return dict(schema=SCHEMA, status="BOUNDED_CPU_DATA_MICROBENCHMARK", bank=source,
                python=platform.python_version(), platform=platform.platform(), logical_cpu_count=os.cpu_count(),
                device="CPU_ONLY", cuda_context_created=False, families_loaded=len(loaded), per_lane=per_lane,
                initial_family_load=dict(wall_s=load_wall, counters=load_metrics), scans=scans,
                thread_scaling=scaling,
                blas_openmp={key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
                unmaterialized_reconstruction="NOT_RUN_GOAL_INDEX_DOES_NOT_RECONSTRUCT_OR_GENERATE_STAGES",
                pinned_staging="NOT_USED_BY_THIS_METADATA_AND_FP64_MMAP_ROUTE",
                scope="first admitted families only; cold/warm and thread microbenchmark, not whole-training speedup",
                optimizer_updates=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--families", type=int, default=4)
    parser.add_argument("--per-lane", type=int, default=2)
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4])
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not 1 <= args.families <= 30 or not 1 <= args.per_lane <= 128 or any(n < 1 for n in args.workers):
        raise ValueError("Invalid bounded profile configuration")
    result = profile(args.bank, families=args.families, per_lane=args.per_lane, workers=args.workers)
    save_atomic(args.output, result)
    print(json.dumps({"families": result["families_loaded"],
                      "scaling_wall_s": {key: row["wall_s"] for key, row in result["thread_scaling"].items()}}), flush=True)


if __name__ == "__main__":
    main()
