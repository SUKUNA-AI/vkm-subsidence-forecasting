"""One new, owner-gated R3.2 pilot. No resume, promotion or main mode.

The local trust boundary is the owner's explicit invocation with independently
obtained request, readiness and external decision digests. Nothing here issues
an approval. The supervisor owns the shared GPU lock for the worker lifetime.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from scripts.amhf_p12 import hp_r3_campaign as c
from scripts.amhf_p12.hp_r32_verify import R31_SPEC, R31_WEIGHTS, diagnostic_session, restore512

PREDECESSOR = "b6b71146d16266cda762d58dbd0ef2c0c12bbecc54091056103f3b5f83be6a4c"
ARCHIVE = "2c8f1732b20b1ab1cb00d9ccc42ba584a8e9b26b4132cfcd489f4a7b0ada0508"
WEIGHTS = "5362312db67e293e876ea7477e16514b10f27fa3f017d8984100cda6da1363ff"
ACTION = "AUTHORIZE_ONE_FRESH_R32_WARM_PILOT"
RUN = "amhf-r32-warm-512-once"
_ACTIVE = None


def _equal(left, right, message):
    def canonical(value):
        return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    if canonical(left) != canonical(right):
        raise ValueError(message)


def _pinned(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Pin mismatch: {path.name}")
    return json.loads(data)


def archive(root):
    """The old request is a frozen specification, never an authorization."""
    manifest = _pinned(root / "MANIFEST.json", ARCHIVE)
    for name, digest in manifest["files"].items():
        if c.sha(root / name) != digest:
            raise ValueError(f"Historical binding changed: {name}")
    old = _pinned(root / "WARM_REQUEST.json", PREDECESSOR)
    controls = old["controls"]
    order = _pinned(root / "inputs/GROUPS.json", old["run"]["group_index_sha256"])
    warm = _pinned(root / "monitor/ROWS.json", controls["warm_baseline_sha256"])
    original = _pinned(root / "monitor/R31_BASELINE.json", controls["original_baseline_sha256"])
    return old, order["ordered_groups"], warm, original


def check_rows(rows, historical):
    # The numerical evidence, including all raw vetoes, must reproduce exactly.
    if len(rows) != 120 or len(historical) != 120:
        raise ValueError("Incomplete TRAIN control")
    for row, ref in zip(rows, historical, strict=True):
        if ref["ray_reason"] == "INACTIVE_RAY":
            ref = dict(ref, ray_reason="NONPOSITIVE_RESIDUAL_SLOPE")
        _equal(row, ref, "Historical warm baseline mismatch")


def _micro(batch, group, indices, expected):
    if (type(group) is not int or len(indices) != 2 or any(type(i) is not int for i in indices)
            or not batch.r32_enabled or not batch.r31_enabled or not batch.r3_enabled):
        raise ValueError("Unexpected R3.2 loader or coordinate route")
    observed = dict(loader=group, indices=list(indices),
                    recipes=[batch.family.sample_metadata(i)["recipe_id"] for i in indices])
    _equal(observed, expected, "Wrong warm recipe order")


def verify_plan(session, order, run):
    if (len(order) != 512 or session.bound.plan_sha256 != run["plan_sha256"]
            or session.identity["monitor_sha256"] != run["monitor_sha256"]
            or session.identity["pins"]["prepared"]["sha256"] != run["prepared_sha256"]):
        raise ValueError("Changed training plan")
    ids = set()
    for planned, live in zip(order, session.bound.order[:512], strict=True):
        if len(planned) != 4:
            raise ValueError("Incomplete group")
        for expected, (group, indices) in zip(planned, live, strict=True):
            _micro(session.batches[group], group, indices, expected)
            ids.update(expected["recipes"])
    if len(ids) != 4096:
        raise ValueError("Unexpected duplicate recipe")


def verify_weights(session):
    state = session.model.state_dict()
    if (len(state) != 194 or c.tensor_digest(state) != WEIGHTS
            or session.optimizer.state or session.optimizer.state_dict()["state"]):
        raise ValueError("Invalid warm weights or inherited AdamW moments")


def prepare(spec_path, old, order):
    """Also used by the no-update preflight. It cannot issue a permit."""
    spec = _pinned(spec_path, R31_SPEC)
    session, previous, expected = diagnostic_session(spec_path, R31_SPEC)
    restore512(session.model, Path(spec["jobs"]["pilot"]) / "last.pt", expected, previous)
    verify_plan(session, order, old["run"])
    clip = old["optimizer"]["clip_norm"]
    session.optimizer, config = c.build_cold_adamw(session.model, lr=spec["peak_lr"], clip_norm=clip)
    _equal(config, old["optimizer"], "Unexpected optimizer configuration")
    session.optimizer_config = config
    verify_weights(session)
    session.identity.update(model_hash=WEIGHTS, source_checkpoint=R31_WEIGHTS,
                            optimizer=json.loads(json.dumps(config)), fresh_seed=old["run"]["fresh_seed"])
    seed = old["run"]["fresh_seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return session


def budgets():
    return dict(schema=c.R32_SCHEMA, pilot_updates=512, pilot_seconds=5400, main_updates=0,
                main_seconds=0, peak_lr=2e-4)


def _guard(ready, decision, request_sha, ready_sha, now):
    if (ready.get("status") != "READY_FOR_OWNER_AUTHORIZATION" or ready.get("blockers") != []
            or ready.get("request_sha256") != request_sha or ready.get("training_authorized") is not False
            or ready.get("independent_acceptance") != "PASS"):
        raise PermissionError("Unaccepted engineering release")
    if set(decision) != {"action", "request_sha256", "ready_sha256", "valid_from", "expires"}:
        raise PermissionError("Expected external single-use decision")
    if (decision["action"] != ACTION or decision["request_sha256"] != request_sha
            or decision["ready_sha256"] != ready_sha or not
            datetime.fromisoformat(decision["valid_from"]) <= now < datetime.fromisoformat(decision["expires"])):
        raise PermissionError("No current owner decision for this exact release")


def _fresh(job, binding):
    # Exclusive even if authorization files are copied or an attempt fails.
    job.mkdir(exist_ok=False)
    c.record(job / "CONSUMED.json", binding)


def require_permit(permit, session):
    if (type(permit) is not _Permit or permit is not _ACTIVE or permit.session is not session
            or permit.pid != os.getpid() or session.identity.get("schema") != c.R32_SCHEMA):
        raise PermissionError("R3.2 has no authorized weight update")


class _Permit:
    def __init__(self, session, checked, job, digest):
        self.session, self.job, self.pid = session, job, os.getpid()
        self.digest = digest
        self.original_baseline = checked.original
        self.order = checked.order
        self.baseline = checked.rows
        self.clip = checked.request["optimizer"]["clip_norm"]
        self.provider = session.identity["pins"]["shared_gpu_lock_provider"]
        self.identity = checked.identity
        self.position = None

    def begin(self, session, args, spec, baseline, clip_norm):
        require_permit(self, session)
        if (self.position is not None or args.job != self.job or args.digest != self.digest
                or clip_norm != self.clip or args.action != "pilot" or args.resume is not None):
            raise PermissionError("Not a fresh R3.2 pilot")
        _equal(spec, budgets(), "Non-pilot settings")
        _equal(baseline, self.baseline, "Changed initial monitor")
        _equal(session.identity, self.identity, "Changed warm identity")
        verify_weights(session)
        c.validate_lease(self.provider)
        self.position = (0, 0)
        self.deadline = time.monotonic() + spec["pilot_seconds"]

    def _check(self, session, i, j):
        require_permit(self, session)
        if (self.position != (i, j) or i >= 512 or time.monotonic() >= self.deadline
                or (self.job / "STOP").exists()):
            raise PermissionError("Invalid R3.2 position, stop or budget")

    def check_micro(self, session, i, j, group, indices, batch):
        self._check(session, i, j)
        if session.batches[group] is not batch or j >= 4:
            raise ValueError("Unexpected R3.2 batch")
        _micro(batch, group, indices, self.order[i][j])
        self.position = i, j + 1

    def check_step(self, session, i, actual):
        c.validate_lease(self.provider)
        self._check(session, i, 4)
        observed = [dict(loader=m["loader_group"], indices=m["indices"],
                         recipes=[r["recipe_id"] for r in m["recipes"]]) for m in actual]
        _equal(observed, self.order[i], "Incomplete or reordered group before step")
        self.position = i + 1, 0


def reissue(old, identity, pins):
    """Deterministic derivation. No mutable training knobs in the launcher."""
    source = dict(old["source"], public_head=identity["head"], route_revision=identity["route"]["revision"],
                  source_tree=identity["route"]["git_tree"])
    controls = dict(old["controls"], warm_baseline_sha256=pins["warm/ROWS.json"],
                    rank_reference_sha256=pins["warm/ROWS.json"])
    return dict(old, schema="amhf.r32.warm-request/2", source=source, controls=controls,
                predecessor_sha256=PREDECESSOR, predecessor_manifest_sha256=ARCHIVE,
                predecessor_spec_sha256=R31_SPEC, runtime_evidence=pins,
                run=dict(old["run"], screen_sha256=pins["screen/screen.jsonl"],
                         preallocated_run_directory=RUN),
                clipping=dict(old["clipping"], gradient_sha256=pins["calibration/ACTIVE.json"]),
                restrictions=[old["restrictions"][0], "Separate accepted release and owner decision required.",
                              *old["restrictions"][-2:]])


def evidence(root, head):
    files = {}
    def read(key):
        path = root / key
        files.setdefault(key, c.sha(path))
        return _pinned(path, files[key])

    from scripts.amhf_p12.hp_r32_evidence import jobs, native_interval, zero_count
    jobs(root, read, head, files)
    native_interval(read, head)
    for mode, arm in read("interval/interval/receipt.json")["arms"].items():
        if files[f"interval/interval/{mode}/receipt.json"] != arm["receipt_sha256"]:
            raise ValueError("Wrong B16 arm hash")
    identity = read("warm/IDENTITY.json")
    if (identity["head"] != head or identity["model_hash"] != WEIGHTS
            or identity["source_checkpoint"] != R31_WEIGHTS):
        raise ValueError("Unexpected warm identity")
    for mode in ("calibration", "screen", "fit", "profile"):
        diagnostic = read(mode + "/IDENTITY.json")
        _equal(diagnostic["route"], identity["route"], "Wrong diagnostic route")
    calibration = read("calibration/RESULT.json")
    active = read("calibration/ACTIVE.json")
    if (not zero_count(calibration["optimizer_updates"]) or calibration["optimizer_state_empty"] is not True
            or calibration["diagnostic_model"] != WEIGHTS or calibration["repeat_exact"] is not True
            or calibration["active_groups"] != len(active) or len(active) != 64
            or calibration["evidence"]["ACTIVE.json"] != files["calibration/ACTIVE.json"]):
        raise ValueError("Unqualified active calibration")
    screen = read("screen/RESULT.json")
    files["screen/screen.jsonl"] = c.sha(root / "screen/screen.jsonl")
    if (screen["status"] != "INPUT_DIAGNOSTIC" or not zero_count(screen["start"])
            or screen["end"] != 512 or screen["count"] != 4096 or not zero_count(screen["rejected"])
            or not zero_count(screen["optimizer_updates"]) or screen["trace_sha256"] != files["screen/screen.jsonl"]):
        raise ValueError("Incomplete R3.2 input screen")
    rows = read("warm/ROWS.json")
    dry = read("warm/RESULT.json")
    if (dry["status"] != "VERIFIED_ZERO_UPDATES" or dry["check_zero_repeat"] is not True
            or dry["weights"] != WEIGHTS or dry["source_sha256"] != R31_WEIGHTS
            or dry["same_warm"] != 120 or dry["rows"] != 120 or dry["authorization"] is not False
            or dry["reason_only_changes"] != 3 or not zero_count(dry["optimizer_updates"])
            or dry["rows_sha256"] != files["warm/ROWS.json"]):
        raise ValueError("No matching step-zero preflight")
    read("warm/GATE.json")
    return identity, rows, calibration, active, files


def release(root, kit, request_sha):
    from scripts.amhf_p12.hp_r3_fit import calibration_groups

    request = _pinned(root / "WARM_REQUEST.json", request_sha)
    old, order, warm, original = archive(kit)
    head = c.git("rev-parse", "HEAD")
    if c.git("status", "--porcelain") or head == old["source"]["public_head"]:
        raise ValueError("Expected a clean, requalified release")
    identity, rows, calibration, active, files = evidence(root, head)
    from scripts.amhf_p12.hp_r32_evidence import probes, trace
    def read(name):
        return _pinned(root / name, files[name])

    _equal(request, reissue(old, identity, files), "Changed warm request")
    probes(read, WEIGHTS, order)
    trace(root / "screen/screen.jsonl", order, read("screen/RESULT.json")["worst_closure"])
    _equal(identity["optimizer"], old["optimizer"], "Changed AdamW")
    for name in ("torch", "cuda", "objective"):
        _equal(identity[name], old["source"][name], "Changed environment or objective")
    _equal(identity["route"]["binaries"], old["source"]["native"], "Changed native library")
    if identity["route"]["git_tree"] != c.git("rev-parse", "HEAD^{tree}"):
        raise ValueError("Stale tree")
    check_rows(rows, warm)
    dry = _pinned(root / "warm/RESULT.json", files["warm/RESULT.json"])
    from scripts.amhf_p12.hp_r32_gates import check_slice
    gate = check_slice(rows, rows, original)
    _equal(read("warm/GATE.json"), gate, "Unverified warm control")
    _equal(dry["checks"], gate["checks"], "Inconsistent warm vetoes")
    _equal(dry["standalone"], gate["standalone"], "Inconsistent standalone")
    _equal(dry["scheduler"], old["scheduler"], "Changed fresh schedule")
    _equal(dry["checks"]["original"], old["controls"]["initial_legacy_vetoes"], "Changed raw vetoes")
    offsets, witnesses = calibration_groups([[(m["loader"], m["indices"]) for m in g] for g in order])
    norms = [active[str(i)]["grad_norm"] for i in offsets]
    clip = float(np.quantile(norms, .9, method="linear"))
    if (clip != old["optimizer"]["clip_norm"] or clip != calibration["clip_q90"]
            or calibration["witnesses"] != list(witnesses) or not all(0 < x < float("inf") for x in norms)
            or sum(v["alpha_positive"] for v in active.values()) != old["clipping"]["active_rows"]
            or sum(x > clip for x in norms) != old["clipping"]["would_clip"]):
        raise ValueError("New calibration requires separate contract review")
    return SimpleNamespace(request=request, identity=identity, order=order, rows=rows, original=original)


def _authorize(args):
    ready = _pinned(args.release / "PRETRAIN_READY.json", args.ready_sha256)
    decision = _pinned(args.decision, args.decision_sha256)
    _guard(ready, decision, args.request_sha256, args.ready_sha256, datetime.now(timezone.utc))


def _worker(args, job, binding):
    global _ACTIVE
    from scripts.amhf_p12.hp_r3_fused_graph import fused_graph_evaluation
    from scripts.amhf_p12.hp_r3_training import train

    _equal(json.loads((job / "CONSUMED.json").read_bytes()), binding, "Different launch supervisor")
    c.record(job / "WORKER.json", dict(pid=os.getpid(), **binding))
    checked = release(args.release, args.archive, args.request_sha256)
    session = prepare(args.spec, checked.request, checked.order)
    _equal(session.identity, checked.identity, "Live identity differs from zero-step proof")
    c.record(job / "IDENTITY.json", session.identity)
    _authorize(args)
    run_args = SimpleNamespace(action="pilot", job=job, digest=args.request_sha256, resume=None)
    with c.production_gradient_route(session.model), fused_graph_evaluation():
        _ACTIVE = _Permit(session, checked, job, args.request_sha256)
        try:
            result = train(session, run_args, budgets(), baseline=checked.rows, clip_norm=_ACTIVE.clip,
                           permit=_ACTIVE)
        except Exception as error:
            reason = ("UNRESOLVED_ARITHMETIC" if "UNRESOLVED_ARITHMETIC" in str(error)
                      else "NUMERICAL_FAILURE" if isinstance(error, ArithmeticError)
                      else "INTERRUPTION_OR_AUTHORITY" if isinstance(error, PermissionError)
                      else "CONTRACT_OR_PROGRAM_FAILURE")
            c.record(job / "FAILURE.json", dict(reason=reason, error=type(error).__name__,
                                                detail=str(error), next_position=_ACTIVE.position,
                                                pilot_passed=False, resume=False))
            raise
        finally:
            _ACTIVE = None
    c.record(job / "RESULT.json", result)


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for name in ("release", "archive", "spec", "decision"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("request", "ready", "decision"):
        parser.add_argument("--" + name + "-sha256", required=True)
    args = parser.parse_args(argv)
    _authorize(args)
    spec = _pinned(args.spec, R31_SPEC)
    provider = spec["pins"]["shared_gpu_lock_provider"]
    # Fixed by the old, content-addressed pilot location, never by --release or cwd.
    job = Path(spec["jobs"]["pilot"]).resolve().parent.parent / RUN
    binding = dict(request=args.request_sha256, ready=args.ready_sha256, decision=args.decision_sha256)
    if os.environ.get("AMHF_R32_CHILD") == "1":
        c.validate_lease(provider)
        try:
            return _worker(args, job, binding)
        except Exception as error:
            if not (job / "FAILURE.json").exists():
                c.record(job / "FAILURE.json", dict(reason="WORKER_FAILURE", error=type(error).__name__,
                                                    detail=str(error), pilot_passed=False, resume=False))
            raise

    release(args.release, args.archive, args.request_sha256)
    if c.sha(provider["path"]) != provider["sha256"]:
        raise ValueError("Invalid host GPU lease provider")
    loader = importlib.util.spec_from_file_location("lease", provider["path"])
    lease = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(lease)
    with lease.gpu_lock():
        gpu = lease.gpu_inventory()
        if gpu["gpu_utilization_percent"] >= 80 or gpu["vram_free_mib"] * 2**20 < spec["gpu_floor_bytes"]:
            raise RuntimeError("Busy or insufficient GPU")
        _authorize(args)
        _fresh(job, binding)
        env = dict(os.environ, AMHF_R32_CHILD="1", AMHF_R3_LEASE_PID=str(os.getpid()),
                   AMHF_R3_LEASE_PATH=str(lease.LOCK), CUBLAS_WORKSPACE_CONFIG=":4096:8",
                   MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                   TORCHINDUCTOR_CACHE_DIR=str(job / "inductor"), CUDA_CACHE_PATH=str(job / "nvtmp"),
                   TEMP=str(job), TMP=str(job), PYTHONDONTWRITEBYTECODE="1")
        bootstrap = ("import sys;sys.path[:]=" + repr(sys.path)
                     + ";from scripts.amhf_p12.hp_r32_launch import main;main()")
        command = [sys.executable, "-B", "-u", "-c", bootstrap, *(sys.argv[1:] if argv is None else argv)]
        rc = None
        try:
            with (job / "worker.log").open("xb") as log:
                proc = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                try:
                    rc = proc.wait()
                except BaseException:
                    (job / "STOP").touch()
                    proc.wait()
                    raise
            if rc or not (job / "RESULT.json").is_file():
                raise RuntimeError("Terminal warm pilot failure")
        finally:
            if (rc != 0 or not (job / "RESULT.json").is_file()) and not (job / "FAILURE.json").exists():
                c.record(job / "FAILURE.json", dict(reason="SUPERVISOR_OR_WORKER_FAILURE",
                                                    exit_code=rc, pilot_passed=False, resume=False))
            c.record(job / "TERMINAL.json", dict(exit_code=rc, consumed=True, resume=False,
                                                result=c.sha(job / "RESULT.json")
                                                if (job / "RESULT.json").is_file() else None))


if __name__ == "__main__":
    main()
