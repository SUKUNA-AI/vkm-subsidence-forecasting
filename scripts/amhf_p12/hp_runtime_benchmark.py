"""Read-only, matched DATA-R1 CPU benchmark with operator and recipe provenance."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager, ExitStack
from functools import wraps
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
from scipy.linalg import norm
import torch

from scripts.amhf_p12 import native_bank as bank
from scripts.amhf_p12.hp_residuals import load_frozen_model, STRICT_TOLERANCE
from scripts.amhf_p12.hp_storage import HPFamilyData, _Mmaps, _vector_sha
from scripts.amhf_p12.sampling import PROTECTED_TRAIN_CARRIERS
from scripts.amhf_p12.sparse_train import (
    CSRAction,
    NATIVE_CURRICULUM,
    NativeSparseBatch,
    ResidentCache,
    SparseObjective,
)


CASE_KINDS = ("core_cached", "extended_predictor", "hard_cached", "classical_reconstructed")
VARIANTS = {
    "A": "existing reference runtime",
    "B": "native CPU preparation",
    "C": "bounded threaded CPU preparation",
    "D": "measured CPU/GPU overlap",
    "E": "sparse action reuse and batching",
    "F": "custom CUDA fusion",
    "G": "integrated runtime",
}


def checked_manifest(path, expected_sha):
    reference = bank.pin(path)
    if reference["sha256"] != expected_sha:
        raise ValueError("DATA-R1 benchmark must bind the supplied snapshot digest")
    document = bank.read(path)
    if document["schema"] != bank.HP_SCHEMA or set(document["selected_layers"]) != {"CORE", "EXTENDED", "HARD"}:
        raise ValueError("Expected the combined DATA-R1 TRAIN snapshot")
    if any(row["split"] != "train" or row["family"] in PROTECTED_TRAIN_CARRIERS for row in document["families"]):
        raise ValueError("Benchmark bank contains a prohibited carrier")
    return reference, document


def recipe_kind(metadata, materialized):
    if metadata["eligible_for_training"] is not True:
        return None
    if not materialized:
        return "classical_reconstructed" if metadata["layer"] != "HARD" else None
    if metadata["layer"] == "CORE":
        return "core_cached"
    if metadata["layer"] == "EXTENDED" and metadata["origin"] == "accepted_predictor":
        return "extended_predictor"
    if metadata["layer"] == "HARD":
        return "hard_cached"
    return None


def recipe_record(data, index):
    _, stage, _ = data.recipe(index)
    metadata = data.metadata(index)
    if metadata["eligible_for_training"] is not True or stage["certificate"]["resolved"] is not True:
        raise ValueError("Benchmark cases must reference admitted supervised stages")
    return dict(
        case=recipe_kind(metadata, "vector_row" in stage),
        family=data.row["family"],
        operator_id=data.row["operator_id"],
        recipe_index=index,
        recipe_id=metadata["recipe_id"],
        dt_s=data.row["dt_s"],
        stage=metadata["stage"],
        origin=metadata["origin"],
        parent_id=metadata["parent_id"],
        iterate_sha256=stage["iterate_sha256"],
        materialized="vector_row" in stage,
    )


def pin_cases(args):
    reference, document = checked_manifest(args.bank, args.bank_sha256)
    selected = {}
    counts = Counter()
    for row in sorted(document["families"], key=lambda item: (item["family"], item["dt_s"], item["operator_id"])):
        data = HPFamilyData(args.bank.parent, row)
        for index in range(len(data.parents), len(data.recipes)):
            candidate = recipe_record(data, index)
            kind = candidate["case"]
            if kind is not None:
                counts[kind] += 1
                selected.setdefault(kind, candidate)
    if not all(name in selected for name in CASE_KINDS[:3]):
        raise ValueError("Missing a mandatory cached CORE, predictor, or HARD case")
    return dict(
        schema="amhf.hp-runtime-benchmark-cases/1",
        bank=reference,
        cases=[selected[name] for name in CASE_KINDS if name in selected],
        candidate_counts={name: counts[name] for name in CASE_KINDS},
        selection="first sorted TRAIN carrier and admitted recipe by case; metadata only",
    )


def latency(samples):
    if not samples or not np.isfinite(samples).all() or min(samples) < 0:
        raise ValueError("Latency requires finite, nonnegative observations")
    return dict(count=len(samples), median_ms=float(np.median(samples)),
                p95_ms=float(np.percentile(samples, 95)), max_ms=max(samples))


def peak_rss_bytes():
    if sys.platform != "win32":
        import resource

        peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return peak if sys.platform == "darwin" else peak * 1024

    import ctypes
    from ctypes import wintypes

    class ProcessMemory(ctypes.Structure):
        _fields_ = [
            ("length", wintypes.DWORD), ("page_faults", wintypes.DWORD),
            *((field, ctypes.c_size_t) for field in (
                "peak_rss", "rss", "peak_paged_pool", "paged_pool",
                "peak_nonpaged_pool", "nonpaged_pool", "pagefile", "peak_pagefile",
            )),
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    api = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    api.argtypes = (wintypes.HANDLE, ctypes.POINTER(ProcessMemory), wintypes.DWORD)
    api.restype = wintypes.BOOL
    report = ProcessMemory()
    report.length = ctypes.sizeof(report)
    if not api(kernel.GetCurrentProcess(), ctypes.byref(report), report.length):
        raise ctypes.WinError(ctypes.get_last_error())
    return int(report.peak_rss)


@contextmanager
def elapsed(samples, phase):
    start = perf_counter_ns()
    try:
        yield
    finally:
        samples[phase].append((perf_counter_ns() - start) / 1e6)


@contextmanager
def phase_monitor(samples, cache_events=None):
    """Observe the normal CPU path. Phase timings are inclusive and overlap."""

    if cache_events is None:
        cache_events = Counter()

    def record(original, name):
        @wraps(original)
        def timed(*args, **kwargs):
            with elapsed(samples, name):
                return original(*args, **kwargs)
        return timed

    def count_cache(original, label, entries, key_of):
        @wraps(original)
        def measured(instance, key, *args, **kwargs):
            hit = key_of(key) in getattr(instance, entries)
            cache_events[(label, "hit" if hit else "miss")] += 1
            return original(instance, key, *args, **kwargs)
        return measured

    def mmap_key(reference):
        return reference["name"], reference["sha256"], tuple(reference["shape"])

    boundaries = (
        (NativeSparseBatch, "_host_workset", "host_workset"),
        (NativeSparseBatch, "workset", "resident_workset"),
        (NativeSparseBatch, "prepare_host", "host_prepare"),
        (NativeSparseBatch, "_trial_state", "classical_reconstruction"),
        (NativeSparseBatch, "_decoded_modes", "neural_decode"),
        (HPFamilyData, "sample_parent", "teacher_and_rhs"),
        (HPFamilyData, "stage_iterate", "stage_iterate_lookup"),
        (_Mmaps, "get", "mmap_lookup"),
        (SparseObjective, "errors", "objective_errors"),
        (SparseObjective, "_errors_from_forces", "objective_from_images"),
        (CSRAction, "__call__", "sparse_action"),
    )
    with ExitStack() as stack:
        for cls, attr, name in boundaries:
            stack.enter_context(patch.object(cls, attr, record(getattr(cls, attr), name)))
        for cls, attr, label, entries, key_of in (
            (ResidentCache, "get_host", "host_workset", "host_entries", lambda key: key),
            (ResidentCache, "get", "resident_workset", "entries", lambda key: key),
            (_Mmaps, "get", "mmap", "open", mmap_key),
        ):
            stack.enter_context(patch.object(cls, attr, count_cache(getattr(cls, attr), label, entries, key_of)))
        yield


def measure_once(batch, frozen, index, arguments):
    samples = defaultdict(list)
    events = Counter()
    with phase_monitor(samples, events), torch.inference_mode(), elapsed(samples, "end_to_end"):
        objective = batch.loss(frozen.model, [index], epoch=0, reuse_actions=arguments.reuse_actions)
    value = float(objective)
    if not np.isfinite(value):
        raise ValueError("The frozen benchmark objective is nonfinite")
    return dict(phases_ms=dict(samples), objective=value,
                cache={label: {event: events[label, event] for event in ("hit", "miss")}
                       for label in ("host_workset", "resident_workset", "mmap")})


def certify_case(batch, index, case):
    rhs, teacher, iterate = (rows[0] for rows in batch.prepare_host([index], epoch=0))
    if _vector_sha(iterate) != case["iterate_sha256"]:
        raise ValueError("The CPU reconstruction changed the pinned iterate")
    matrix = batch.family.matrix
    residual = rhs - matrix @ iterate
    parent_defect = norm(rhs - matrix @ teacher) / norm(rhs)
    stage_defect = norm(residual - matrix @ (teacher - iterate)) / norm(residual)
    if not max(parent_defect, stage_defect) < STRICT_TOLERANCE or not np.isfinite((parent_defect, stage_defect)).all():
        raise ValueError("Real benchmark inputs failed original CSR closure")
    return dict(parent_relative=float(parent_defect), stage_relative=float(stage_defect))


def measure_case(args, frozen, plan, index_case):
    key = index_case["family"], index_case["dt_s"]
    loads = defaultdict(list)
    with elapsed(loads, "family_open"):
        families = list(bank.load_family(args.bank, "train", operator_keys={key}))
    if len(families) != 1 or families[0].record["operator_id"] != index_case["operator_id"]:
        raise ValueError("The pinned case resolved to a different physical operator")
    family = families[0]
    index = index_case["recipe_index"]
    if index not in family.supervised_indices() or recipe_record(family.hp_data, index) != index_case:
        raise ValueError("The benchmark sampler resolved a different supervised stage")
    cache = ResidentCache(args.cache_mib * 2**20)
    with elapsed(loads, "carrier_binding"):
        batch = NativeSparseBatch(family, frozen.model, torch.device("cpu"), plan, cache,
                                  partition_size=frozen.run_config["partition_size"], goal_floor_m=1e-4,
                                  native_curriculum=NATIVE_CURRICULUM,
                                  execution_policy=args.execution_policy)
    cold = measure_once(batch, frozen, index, args)
    warm = [measure_once(batch, frozen, index, args) for _ in range(args.repeats)]
    closure = certify_case(batch, index, index_case)
    elapsed_total = sum(item["phases_ms"]["end_to_end"][0] for item in warm)
    return dict(case=index_case, setup_ms=dict(loads), cold=cold, warm=warm, closure=closure,
                warm_examples_per_second=args.repeats * 1000 / elapsed_total,
                warm_end_to_end=latency([item["phases_ms"]["end_to_end"][0] for item in warm]),
                host_cache_bytes=cache.host_reserved_bytes, host_evictions=cache.host_evictions,
                resident_cache_bytes=cache.reserved_bytes, resident_evictions=cache.evictions,
                process_peak_rss_bytes=peak_rss_bytes())


def execute(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    start = perf_counter_ns()
    reference, _ = checked_manifest(args.bank, args.bank_sha256)
    cases = bank.read(args.cases)
    if (cases["schema"] != "amhf.hp-runtime-benchmark-cases/1" or cases["bank"]["sha256"] != reference["sha256"]
            or not 3 <= len(cases["cases"]) <= 4
            or len({case["case"] for case in cases["cases"]}) != len(cases["cases"])
            or not set(CASE_KINDS[:3]) <= {case["case"] for case in cases["cases"]} <= set(CASE_KINDS)):
        raise ValueError("Benchmark cases do not bind the exact R1 bank and case set")
    manifest_and_cases_ms = (perf_counter_ns() - start) / 1e6
    plan_reference, case_reference = bank.pin(args.plan), bank.pin(args.cases)
    frozen = load_frozen_model(args.checkpoint, args.plan, "cpu")
    frozen.verify()
    plan = bank.read(args.plan)
    results = [measure_case(args, frozen, plan, case) for case in cases["cases"]]
    frozen.verify()
    if bank.pin(args.bank) != reference or bank.pin(args.plan) != plan_reference or bank.pin(args.cases) != case_reference:
        raise ValueError("Benchmark inputs changed during measurement")
    cold_ms = [row["cold"]["phases_ms"]["end_to_end"][0] for row in results]
    warm_ms = [sample["phases_ms"]["end_to_end"][0] for row in results for sample in row["warm"]]
    return dict(
        schema="amhf.hp-runtime-benchmark/1",
        status="PASS",
        variant=args.variant,
        execution_policy=args.execution_policy,
        reuse_actions=args.reuse_actions,
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        runner=bank.pin(Path(__file__)),
        bank=reference,
        plan=plan_reference,
        cases=case_reference,
        checkpoint_sha256=frozen.checkpoint_sha256,
        immutable_weights_sha256=frozen.tensor_sha256,
        optimizer_updates=0,
        torch_version=str(torch.__version__),
        cpu_threads=torch.get_num_threads(),
        env_thread_limits={name: os.environ.get(name) for name in
                           ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        device="cpu",
        physical_microbatch=1,
        cold_definition="first presentation per operator case with empty workset cache, shared process and OS page cache",
        warm_definition="repeat the same admitted TRAIN stage on its existing workset",
        manifest_and_cases_ms=manifest_and_cases_ms,
        timings_are_inclusive=True,
        cold_end_to_end=latency(cold_ms),
        warm_end_to_end=latency(warm_ms),
        warm_examples_per_second=len(warm_ms) * 1000 / sum(warm_ms),
        peak_rss_bytes=peak_rss_bytes(),
        results=results,
        unmeasured=("H2D", "CUDA kernels", "GPU overlap", "backward", "accumulation",
                    "optimizer", "DEVELOPMENT validation", "checkpoint write"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pin", "measure"))
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--bank-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--execution-policy", default="reference", choices=("reference", "resident-fp32-hp"))
    parser.add_argument("--reuse-actions", action="store_true")
    parser.add_argument("--variant", choices=VARIANTS, default="A")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--cache-mib", type=int, default=1536)
    args = parser.parse_args()
    args.bank = args.bank.resolve(strict=True)
    if args.output.exists():
        parser.error("Use a new receipt path")
    if args.action == "measure":
        if not (args.cases and args.plan and args.checkpoint and 2 <= args.repeats <= 30
                and 1 <= args.threads <= 32 and 128 <= args.cache_mib <= 8192):
            parser.error("Measure requires bound inputs and bounded sampling parameters")
        if args.variant == "A" and (args.execution_policy != "reference" or args.reuse_actions):
            parser.error("Variant A must measure the reference path")
        if args.reuse_actions and args.execution_policy == "reference":
            parser.error("Sparse-action reuse requires the resident FP32 HP path")
    report = pin_cases(args) if args.action == "pin" else execute(args)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
