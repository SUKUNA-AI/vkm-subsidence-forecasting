"""Bounded paired hardware test. No optimizer or scheduler steps."""
from contextlib import nullcontext
import ctypes
import os
from pathlib import Path
import statistics
import time

import torch

from scripts.amhf_p12.hp_r2_initialization import tensor_digest
from scripts.amhf_p12.hp_r3_campaign import log_event, sha
from scripts.amhf_p12.hp_r3_graph import cached_graph_evaluation
from scripts.amhf_p12.hp_r3_update import groups


def profile(session, spec):
    pin = spec["profile_counter"]
    if sha(pin["path"]) != pin["sha256"]:
        raise ValueError("Wrong launch counter")
    with os.add_dll_directory(str(Path(os.environ["CUDA_PATH"])/"extras"/"CUPTI"/"lib"/"x64")):
        counter = ctypes.CDLL(pin["path"])
    offset = spec["profile_offset"]
    samples = []
    # ABBA order within each pair of measurements, cold and traced excluded.
    for block, cached in enumerate((False, True, True, False)):
        with cached_graph_evaluation() if cached else nullcontext():
            for kind in (("warmup", "trace", "timed", "timed") if block < 2 else ("warmup", "timed", "timed")):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                counts = (ctypes.c_longlong*2)()
                if kind == "trace":
                    rc = counter.r3_begin()
                    if rc:
                        raise RuntimeError(f"Cannot subscribe to CUPTI, code {rc}")
                try:
                    started = time.monotonic()
                    (_, metrics), = groups(session, [offset], clip_norm=None)
                    torch.cuda.synchronize()
                    elapsed = time.monotonic()-started
                finally:
                    if kind == "trace" and counter.r3_end(counts):
                        raise RuntimeError("CUPTI unsubscribe failed")
                row = dict(cached=cached, kind=kind, wall_s=elapsed, metrics=metrics,
                           launches=int(counts[0]) if kind == "trace" else None,
                           synchronizations=int(counts[1]) if kind == "trace" else None,
                           allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
                samples.append(row)
                log_event(profile=kind, cached=cached, seconds=elapsed, launches=row["launches"])
    for key in ("losses_sha256", "gradient_sha256", "grad_norm"):
        if len({s["metrics"][key] for s in samples}) != 1:
            raise FloatingPointError(f"Different R3 paired outputs: {key}")
    times = [statistics.median(s["wall_s"] for s in samples if s["kind"] == "timed" and s["cached"] == tag)
             for tag in (False, True)]
    calls = [s["launches"] for s in samples if s["kind"] == "trace"]
    if min(calls) <= 0 or session.optimizer.state or tensor_digest(session.model.state_dict()) != session.identity["model_hash"]:
        raise RuntimeError("No counter evidence or modified weights")
    return dict(offset=offset, samples=samples, wall_median_s=times, driver_launches=calls,
                accept_cache=times[1] < times[0] and calls[1] < calls[0],
                scope="one actual TRAIN group with forward, backward and diagnostics, no AdamW update")
