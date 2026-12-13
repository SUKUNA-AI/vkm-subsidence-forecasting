"""R3 stages on the existing P12 loader, physical batches and gradient route.

Every process must be wrapped by the shared GPU lease owner. The dataset, both
native libraries and model plan are supplied as content-addressed resources.
"""
import argparse
from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import time
from types import SimpleNamespace

import numpy as np
import torch

from scripts.amhf_p11 import train_residual_pse as training
from scripts.amhf_p12 import hp_r3_data
from scripts.amhf_p12.hp_gradient_route import production_gradient_route, route_identity
from scripts.amhf_p12.hp_r2_initialization import tensor_digest
from scripts.amhf_p12.hp_r3_closure import CudaVerifier, STRICT_LIMIT
from scripts.amhf_p12.hp_r3_steps import ordered_inputs, prepare_stage, screen_stage
from scripts.amhf_p12.optimizer import build_cold_adamw
from vkm_world.representations.world0 import p12_cuda_native as native

ROOT = Path(__file__).resolve().parents[2]
PILOT = 512
SCHEMA = "amhf.r3.solver/1"
R31_SCHEMA = "amhf.r31.solver/1"
R32_SCHEMA = "amhf.r32.solver/1"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(pin):
    content = Path(pin["path"]).read_bytes()
    if hashlib.sha256(content).hexdigest() != pin["sha256"]:
        raise ValueError(f"Stale resource {pin['path']}")
    return json.loads(content)


def record(path, result):
    with path.open("x", encoding="utf-8") as file:
        json.dump(result, file, allow_nan=False, sort_keys=True, ensure_ascii=False)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())


def log_event(**data):
    print(json.dumps(data, allow_nan=False, ensure_ascii=False), flush=True)


def validate_lease(provider):
    import psutil
    lock = Path(os.environ["AMHF_R3_LEASE_PATH"]).resolve(strict=True)
    if lock != Path(provider["path"]).resolve().parents[2] / "gpu.lock" or sha(provider["path"]) != provider["sha256"]:
        raise PermissionError("Unexpected shared GPU lease provider or location")
    lease = json.loads(lock.read_bytes())
    # Windows venv python.exe may insert one launcher between parent and worker.
    chain = psutil.Process().parents()[:2 if os.name == "nt" else 1]
    if (lease["pid"] not in [p.pid for p in chain] or lease["pid"] != int(os.environ["AMHF_R3_LEASE_PID"])
            or not lease.get("owner_nonce")):
        raise PermissionError("The launch parent does not hold the shared GPU lease")


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


@dataclass
class Session:
    model: object
    batches: list
    bound: object
    monitor: object
    optimizer: object
    optimizer_config: dict
    device: torch.device
    identity: dict


def open_session(spec):
    validate_lease(spec["pins"]["shared_gpu_lock_provider"])
    directional = spec["schema"] == R32_SCHEMA
    revised = directional or spec["schema"] == R31_SCHEMA
    if (spec["schema"] not in (SCHEMA, R31_SCHEMA, R32_SCHEMA) or git("status", "--porcelain")
            or git("rev-parse", "HEAD") != spec["head"]):
        raise RuntimeError("The R3 working tree must be clean and match the pinned commit")
    if directional:
        from scripts.amhf_p12.hp_r32_verify import check_scope
        check_scope(spec)
    elif revised and spec["authorization"] != "owner_R31_one_test_pilot_only":
        raise ValueError("Expected the R3.1 pilot-only scope")
    pins = spec["pins"]
    prepared = read(pins["prepared"])
    plan = read(pins["model_plan"])
    if (prepared["bank"] != pins["bank"] or prepared["checkpoint"]["sha256"] != pins["incumbent"]["sha256"]
            or not prepared["r3_prefix"]["passes"] or prepared["r3_prefix"]["presentations"] != 4096):
        raise ValueError("Unbound R3 input or unreachable pilot gate")
    seed = prepared["model_seed"]
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda")
    free, total = torch.cuda.mem_get_info()
    if free < spec["gpu_floor_bytes"]:
        raise MemoryError("Insufficient GPU headroom for R3")
    torch.cuda.set_per_process_memory_fraction(min(.93, (free - 1024**3) / total))
    training.load_training_library(Path(pins["native_library"]["path"]), pins["native_library"]["sha256"], device)
    native.load_r3_library(**pins["normalization"])
    if "graph_kernel" in pins:
        from scripts.amhf_p12.hp_r3_fused_graph import load_fused_graph
        kernel = pins["graph_kernel"]
        load_fused_graph(kernel["path"], kernel["sha256"])
    if not native.r3_available(device):
        raise RuntimeError("Missing native R3 CUDA kernel")
    model = training.UnifiedPhysicsPSE(**plan["model"]).r3_addition_model().to(device)
    model_hash = tensor_digest(model.state_dict())
    args = SimpleNamespace(cache_bytes=spec["device_cache"], host_cache_bytes=spec["host_cache"],
                           partition_size=48, bank=Path(pins["bank"]["path"]),
                           selection_policy=training.FULL_DEV_POLICY, execution_policy="resident-fp32-hp")
    batches = training.build_groups(plan, model, device, ["train"], args=args)["train"]
    verifier = CudaVerifier(**pins["verifier"])
    for batch in batches:
        batch.r3_enabled = True
        batch.r31_enabled = revised
        batch.r32_enabled = directional
        if revised:
            batch.reservation += batch.family.matrix.nnz * 8  # energy majorant with shared CSR pattern
        batch.r3_verifier = verifier
        # Reserve original FP64 partition inverses, two basis layouts and the bounded Gram.
        batch.reservation += batch.family.matrix.shape[0] * (8*48 + 128) + 256**2 * 8
    bound = training.load_hp_plan(pins["prepared"]["path"], pins["prepared"]["sha256"],
                                  bank_sha256=pins["bank"]["sha256"], bank_path=args.bank,
                                  incumbent_sha256=pins["incumbent"]["sha256"],
                                  batch_size=2, accumulation=4, sampler_seed=prepared["seed"],
                                  resolve_family=lambda group: batches[group].family)
    mp = prepared["monitor"]
    doc = hp_r3_data.load_monitor(mp["path"], monitor_sha256=mp["sha256"],
                                  bank_path=args.bank, bank_sha256=pins["bank"]["sha256"])
    monitor = hp_r3_data.bind_monitor(doc, batches, bound)
    optimizer, config = build_cold_adamw(model, lr=spec["peak_lr"])
    if spec["graph"] not in ("fixed", "cached", "fused") or (
            spec["graph"] == "fused" and "graph_kernel" not in pins):
        raise ValueError("Unknown frozen graph action")
    sources = {}
    for path in sorted((*Path(__file__).parent.glob("hp_r3*.py"), ROOT/"native/amhf_core/src/r3_closure.cu",
                        ROOT/"native/amhf_core/src/r3_normalization.cu",
                        ROOT/"src/vkm_world/representations/world0/r3_mechanics.py",
                        ROOT/"src/vkm_world/representations/world0/p12_cuda_native.py")):
        sources[path.relative_to(ROOT).as_posix()] = sha(path)
    if revised:
        for name in ("scripts/amhf_p12/sparse_train.py", "scripts/amhf_p12/hp_schedule.py",
                     "src/vkm_world/representations/world0/r3_physical_interval.py"):
            sources[name] = sha(ROOT/name)
    if directional:
        for name in ("src/vkm_world/representations/world0/r32_ray.py",
                     "src/vkm_world/representations/world0/r32_pcg.py",
                     "scripts/amhf_p12/optimizer.py", "scripts/amhf_p11/train_residual_pse.py"):
            sources[name] = sha(ROOT/name)
    route = dict(graph=spec["graph"], sources=sources, lower_level=route_identity(),
                 git_tree=git("rev-parse", "HEAD^{tree}"), binaries={
                     k:pins[k]["sha256"] for k in ("native_library", "normalization", "verifier",
                                                    "graph_kernel") if k in pins})
    route["revision"] = hashlib.sha256(json.dumps(route, sort_keys=True).encode()).hexdigest()
    config["clip_norm"] = "bound_by_calibration_q90"
    if directional:
        config["clip_norm"] = "active_64_q90_pending_owner_approval"
    identity = training.plain_metadata(dict(
        schema=spec["schema"], head=spec["head"], route=route, pins=pins,
        plan_sha256=bound.plan_sha256, monitor_sha256=mp["sha256"], model_hash=model_hash,
        signature=model.signature, optimizer=config, torch=str(torch.__version__),
        device=torch.cuda.get_device_name(), cuda=str(torch.version.cuda),
        objective=(spec["objective"] if directional else
                   "post_anchor_half_log1p_raw_q2_plus_half_ray_q2" if revised else
                   "half_raw_plus_half_nnls_stage_q_squared"), batch_size=2, accumulation=4,
        coarse="energy_scaled_protected_plus_connected_unity32", local="fp64_native_partition"))
    return Session(model, batches, bound, monitor, optimizer, config, device, identity)


def screening(session, job, start, end):
    order = session.bound.order
    if not 0 <= start < end <= len(order):
        raise ValueError("Invalid screen range")
    count, maximum, peak, ranks = 0, 0., 0, {}
    rejected = []
    t = time.monotonic()
    with torch.no_grad(), ordered_inputs(session.batches, ((i, order[i]) for i in range(start, end)),
                                         session.device) as stream, (job/"screen.jsonl").open("x") as traces:
        for i, j, batch, group, indices, rows in stream:
            try:
                stage = prepare_stage(batch, session.model, indices, rows)
                checks = []
                closure = stage.closure(checks)
                errors = closure.tolist()
                maximum = max(maximum, float(closure.max()))
                ranks[group] = [stage.balance.rank, stage.balance.condition]
                ids = [batch.family.sample_metadata(idx)["recipe_id"] for idx in indices]
                for idx, rid, check in zip(indices, ids, checks, strict=True):
                    if not max(check["compensated"]) < STRICT_LIMIT:
                        rejected.append(dict(recipe_id=rid, reason="unresolved_original_teacher",
                                             offset=i, micro=j, loader=group, recipe_index=idx, **check))
                count += len(ids)
                traces.write(json.dumps([i, j, group, ids, errors, checks], allow_nan=False)+"\n")
                if j == len(order[i])-1 and ((i+1) % 32 == 0 or i == start):
                    traces.flush()
                    peak = torch.cuda.max_memory_reserved()
                    log_event(completed=i+1, rows=count, worst=maximum, seconds=time.monotonic()-t,
                              rejected=len(rejected), vram=peak)
                if (job/"STOP").exists():
                    raise InterruptedError("Screen interrupted at an uncommitted input")
            except Exception:
                log_event(failed_update=i+1, micro=j, loader=group, indices=list(indices))
                raise
    if count != session.bound.cursor(end).presentations-session.bound.cursor(start).presentations:
        raise ValueError("R3 screen missed presentations")
    if start == 0:
        with torch.no_grad():
            for batch, recipes in session.monitor.batches:
                for j in range(0, len(recipes), 2):
                    chunk = recipes[j:j+2]
                    checks = []
                    stage = prepare_stage(batch, session.model, [x["recipe_index"] for x in chunk])
                    stage.closure(checks)
                    for row, check in zip(chunk, checks, strict=True):
                        if not max(check["compensated"]) < STRICT_LIMIT:
                            rejected.append(dict(recipe_id=row["recipe_id"], reason="unresolved_monitor_teacher",
                                                 recipe_index=row["recipe_index"], **check))
    record(job/"REJECTIONS.json", dict(plan_sha256=session.bound.plan_sha256, rows=rejected))
    if rejected:
        raise FloatingPointError(f"Unresolved teachers in {len(rejected)} rows, see REJECTIONS.json")
    return dict(start=start, end=end, count=count, worst_closure=maximum, coarse=ranks, rejected=0,
                peak_reserved_bytes=peak, trace_sha256=sha(job/"screen.jsonl"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["screen", "screen_main", "profile", "qualify", "pilot", "continue"])
    parser.add_argument("job", type=Path)
    parser.add_argument("spec", type=Path)
    parser.add_argument("digest")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--pilot-result", type=Path)
    parser.add_argument("--pilot-sha256")
    args = parser.parse_args()
    spec = read(dict(path=str(args.spec), sha256=args.digest))
    if spec["schema"] == R32_SCHEMA and args.action != "screen":
        raise PermissionError("R3.2 diagnostics only. A pilot requires a new owner authorization.")
    if spec["schema"] == R31_SCHEMA and args.action not in {"screen", "qualify", "pilot"}:
        raise ValueError("This R3.1 program does not authorize main training")
    started = time.monotonic()
    session = open_session(spec)
    record(args.job/"IDENTITY.json", session.identity)
    log_event(opened=True, updates=len(session.bound.order), seconds=time.monotonic()-started)
    from scripts.amhf_p12.hp_r3_graph import cached_graph_evaluation
    from scripts.amhf_p12.hp_r3_fused_graph import fused_graph_evaluation
    context = {"fixed": nullcontext, "cached": cached_graph_evaluation, "fused": fused_graph_evaluation}
    with production_gradient_route(session.model), context[spec["graph"]]():
        if args.action == "profile":
            from scripts.amhf_p12.hp_r3_profile import profile
            if spec["graph"] not in ("cached", "fixed"):
                raise ValueError("Profiling must begin with the reference action")
            result = profile(session, spec)
        elif args.action in {"screen", "screen_main"}:
            start, end = ((0, PILOT) if args.action == "screen" else (PILOT, len(session.bound.order)))
            result = screening(session, args.job, start, end)
        else:
            from scripts.amhf_p12.hp_r3_fit import execute
            result = execute(session, args, spec)
    if spec["schema"] == R31_SCHEMA:
        cache = session.batches[0].cache
        result["reuse"] = dict(factor_builds=sum(getattr(b, "r31_factor_builds", 0) for b in session.batches),
                               factor_hits=sum(getattr(b, "r31_factor_hits", 0) for b in session.batches),
                               host_evictions=cache.host_evictions, device_evictions=cache.evictions,
                               host_reserved=cache.host_reserved_bytes, device_reserved=cache.reserved_bytes,
                               peak_cuda_reserved=torch.cuda.max_memory_reserved())
    record(args.job/"RESULT.json", dict(action=args.action, identity_sha256=sha(args.job/"IDENTITY.json"),
                                        spec_sha256=args.digest, elapsed_s=time.monotonic()-started, **result))


if __name__ == "__main__":
    main()
