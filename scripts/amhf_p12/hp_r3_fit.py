"""R3 launch interlocks, four-group VJP witnesses and 64-group clip calibration."""
from contextlib import contextmanager
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from scripts.amhf_p12.hp_r2_initialization import tensor_digest
from scripts.amhf_p12.hp_r3_campaign import PILOT, log_event, record, sha
from scripts.amhf_p12.hp_r3_runtime import monitor_summary
from scripts.amhf_p12.hp_r3_steps import monitor_rows
from scripts.amhf_p12.hp_r3_training import initial_checkpoint, train
from scripts.amhf_p12.hp_r3_update import groups


def calibration_groups(order):
    """Cover every eligible pilot operator. Spread the remaining groups over the prefix."""
    first = {}
    for i, update in enumerate(order[:PILOT]):
        if not len(update) == 4 or any(len(indices) != 2 for _, indices in update):
            raise ValueError("Unexpected R3 accumulation")
        first.setdefault(update[0][0], i)
    if len(first) != 20 or len(order) < PILOT:
        raise ValueError("Incomplete R3 pilot coverage")
    chosen = set(first.values())
    while len(chosen) < 64:
        chosen.add(max(range(PILOT), key=lambda i: min(abs(i-j) for j in chosen)))
    by_position = sorted(first.values())
    return sorted(chosen), [by_position[i] for i in (0, 6, 12, 19)]


def _receipt(job, action, digest, identity):
    result = json.loads((job/"RESULT.json").read_bytes())
    finished = json.loads((job/"RECEIPT.json").read_bytes())
    if (finished["exit_code"] != 0 or finished["status"] != "PASS" or finished["step"] != action
            or finished["head"] != identity["head"] or finished["log_sha256"] != sha(job/"run.log")
            or result["action"] != action or result["spec_sha256"] != digest
            or result["identity_sha256"] != sha(job/"IDENTITY.json")
            or json.loads((job/"IDENTITY.json").read_bytes()) != identity):
        raise ValueError(f"Unverified or stale {action} receipt")
    return result


def _screen(session, job, action, digest):
    result = _receipt(job, action, digest, session.identity)
    start, end = (0, PILOT) if action == "screen" else (PILOT, len(session.bound.order))
    trace = job/"screen.jsonl"
    if (result["start"] != start or result["end"] != end or result["rejected"] != 0
            or result["count"] != (end-start)*8 or not 0 <= result["worst_closure"] < 1e-10
            or result["trace_sha256"] != sha(trace)):
        raise ValueError("Incomplete R3 screen")
    with trace.open() as stream:
        for i in range(start, end):
            for j, (group, indices) in enumerate(session.bound.order[i]):
                position, item, source, ids, errors, checks = json.loads(next(stream))
                expected = [session.batches[group].family.sample_metadata(k)["recipe_id"] for k in indices]
                if ((position, item, source, ids) != (i, j, group, expected)
                        or len(checks) != 2 or [row["compensated"] for row in checks] != errors
                        or any(len(row) != 2 or not all(0 <= v < 1e-10 for v in row) for row in errors)):
                    raise ValueError("Screen evidence differs from the original microbatch")
        if next(stream, None) is not None:
            raise ValueError("Trailing screen data")
    return sha(job/"RESULT.json")


@contextmanager
def _excite_heads(model):
    """Reversible qualification-only probe. No change to the saved cold state."""
    heads = [model.decode[-1].weight, model.overlap_decoder[-1].weight]
    original = [v.detach().clone() for v in heads]
    if any(bool(v.count_nonzero()) for v in original):
        raise ValueError("Probe expected zero-initialized R3 projections")
    try:
        with torch.no_grad():
            for head in heads:
                pattern = torch.arange(head.numel(), device=head.device).reshape_as(head) % 7 - 3
                head.copy_(pattern * (2.**-14))
        yield
    finally:
        with torch.no_grad():
            for head, copy in zip(heads, original, strict=True):
                head.copy_(copy)


def _check(row):
    for key, limit in (("modal_error", 1e-10), ("mechanical_error", 1e-10), ("vjp_error", 5e-6)):
        if not 0. <= row[key] <= limit:
            raise FloatingPointError(f"R3 qualification {key} {row[key]} > {limit}")


def _check_components(stats, *, cold):
    a = stats["components"]["raw_log_norm"]
    b = stats["components"]["trial_norm"]
    c = stats["components"]["cosine"]
    if not (0 < a < math.inf and 0 <= b < math.inf):
        raise FloatingPointError("Invalid R3.1 gradient norms")
    if ((cold and (b or stats["alpha_positive"])) or (b and (c is None or not math.isfinite(c)))
            or (not b and c is not None)):
        raise FloatingPointError("Invalid R3.1 activity or gradient angle")


def _qualify(session, args, spec):
    offsets, witnesses = calibration_groups(session.bound.order)
    model = session.model
    with _excite_heads(model):
        proof = {}
        for repeat in range(2):
            for i, stats in groups(session, witnesses, clip_norm=None, witnesses=witnesses):
                _check(stats)
                if not set(stats["live_blocks"]) - {"decode", "overlap_decoder"}:
                    raise ValueError("Unexercised internal VJP")
                signature = {k:v for k,v in stats.items() if k != "elapsed_s"}
                if proof.setdefault(i, signature) != signature:
                    raise FloatingPointError("Nondeterministic repeated parameter VJP")
                log_event(witness=i, repeat=repeat, **stats)
    if tensor_digest(model.state_dict()) != session.identity["model_hash"]:
        raise RuntimeError("Probe changed the initial checkpoint")
    record(args.job/"FOUR.json", proof)
    if spec["schema"] == "amhf.r31.solver/1":
        for stats in proof.values():
            _check_components(stats, cold=False)
        if not any(row["components"]["trial_norm"] > 0 for row in proof.values()):
            raise ValueError("No active R3.1 ray in the nonzero gradient experiment")
    norms, samples = [], {}
    started = time.monotonic()
    for i, stats in groups(session, offsets, clip_norm=None, witnesses=witnesses):
        if i in witnesses:
            _check(stats)
            if spec["schema"] == "amhf.r31.solver/1":
                _check_components(stats, cold=True)
        norms.append(stats["grad_norm"])
        samples[i] = stats
        if len(norms) % 8 == 0:
            log_event(calibrated=len(norms), group=i, grad_norm=norms[-1], seconds=time.monotonic()-started)
    if len(norms) != 64 or not all(0 < n < math.inf for n in norms) or session.optimizer.state:
        raise RuntimeError("Incomplete R3 gradient calibration or unexpected optimizer state")
    clip = float(np.quantile(norms, .9, method="linear"))
    record(args.job/"CALIBRATION.json", dict(groups=samples, clip_norm=clip))
    session.optimizer.zero_grad(set_to_none=True)
    before = time.monotonic()
    baseline = monitor_rows(session.monitor, model)
    duration = time.monotonic()-before
    summary = monitor_summary(baseline, baseline)
    if (len(baseline) != 120 or len(summary["candidate"]["operators"]) != 20
            or not summary["admissible"] or any(row["learned_used"] for row in baseline)
            or not all(row["physical_ok"] for row in baseline)):
        raise ValueError("Unsafe or unbalanced initial R3 monitor")
    if baseline != monitor_rows(session.monitor, model):
        raise FloatingPointError("Non-reproducible TRAIN monitor")
    if spec["schema"] == "amhf.r31.solver/1" and any(
            row["alpha"] != 0. or not row["q_raw"] == row["q_guarded"] == row["q_anchor"]
            or row["raw_residual"] != row["anchor_residual"] for row in baseline):
        raise ValueError("R3.1 zero-head initialization changed the mechanical seed")
    if tensor_digest(model.state_dict()) != session.identity["model_hash"] or session.optimizer.state:
        raise ValueError("Qualification changed cold parameters or optimizer")
    record(args.job/"BASELINE.json", baseline)
    preflight = initial_checkpoint(session, args, spec, baseline=baseline, clip_norm=clip)
    if preflight["status"] != "INITIAL_CHECKPOINT_OK" or preflight["completed_steps"] != 0:
        raise RuntimeError("Cold recovery failed")
    return dict(status="QUALIFIED", preflight=preflight, clip_norm=clip, optimizer_updates=0,
                evidence={f:sha(args.job/f) for f in ("FOUR.json", "CALIBRATION.json", "BASELINE.json",
                                                      "last.pt", "RUNTIME_COVERAGE_LEDGER.json")},
                baseline=summary["candidate"]["macro"], monitor_seconds=duration,
                peak_reserved_bytes=torch.cuda.max_memory_reserved())


def _chain(session, source, first, action, digest):
    """Only accept interrupted, strictly linked ancestors of this frozen attempt."""
    seen = set()
    while True:
        source = source.resolve(strict=True)
        if source in seen or source.parent != first.parent:
            raise ValueError("Invalid or cyclic R3 resume history")
        seen.add(source)
        result = _receipt(source, action, digest, session.identity)
        parent = result.get("resumed_from")
        if parent is None:
            if source != first:
                raise ValueError("Unexpected fresh attempt")
            return
        path = Path(parent["path"]).resolve(strict=True)
        if path.name != "RESULT.json" or sha(path) != parent["sha256"]:
            raise ValueError("Modified R3 resume history")
        previous = json.loads(path.read_bytes())
        if (previous["status"] not in ("PARTIAL_TIMEBOX", "STOP_REQUESTED")
                or previous["completed_steps"] > result["completed_steps"]
                or previous["training_seconds"] > result["training_seconds"]):
            raise ValueError("Nonmonotone R3 interruption")
        source = path.parent


def execute(session, args, spec):
    if spec["schema"] == "amhf.r31.solver/1" and args.action not in {"qualify", "pilot"}:
        raise ValueError("The R3.1 test ends at the pilot boundary")
    paths = {k:Path(v).resolve() for k,v in spec["jobs"].items()}
    if not (spec["pilot_updates"] == PILOT and spec["pilot_seconds"] == 5400
            and spec["checkpoints"] == [64,128,256,512] and spec["epochs"] == 1
            and spec["guard"] == "two_consecutive_paired_accepted"):
        raise ValueError("Unbound R3 training budget")
    if args.resume is None and args.job.resolve() != paths[args.action]:
        raise ValueError("A fresh pilot or continuation is unique within this specification")
    if args.resume is not None and args.action not in ("pilot", "continue"):
        raise ValueError("This stage is not resumable")
    proof = _screen(session, paths["screen"], "screen", args.digest)
    if args.action == "qualify":
        return dict(screen_sha256=proof, **_qualify(session, args, spec))
    path = paths["qualify"]
    receipt = _receipt(path, "qualify", args.digest, session.identity)
    if (receipt["status"] != "QUALIFIED" or receipt["screen_sha256"] != proof
            or receipt["optimizer_updates"] != 0 or any(
                sha(path/f) != value for f,value in receipt["evidence"].items())):
        raise ValueError("R3 proofs do not cover the current route")
    baseline = json.loads((path/"BASELINE.json").read_bytes())
    calibration = json.loads((path/"CALIBRATION.json").read_bytes())
    offsets, witnesses = calibration_groups(session.bound.order)
    if set(map(int, calibration["groups"])) != set(offsets):
        raise ValueError("Incomplete R3 calibration")
    proof4 = json.loads((path/"FOUR.json").read_bytes())
    if spec["schema"] == "amhf.r31.solver/1" and not any(
            proof4[str(i)]["components"]["trial_norm"] > 0 for i in witnesses):
        raise ValueError("Missing active-ray derivative proof")
    for i in witnesses:
        _check(proof4[str(i)])
        _check(calibration["groups"][str(i)])
        if spec["schema"] == "amhf.r31.solver/1":
            _check_components(proof4[str(i)], cold=False)
            _check_components(calibration["groups"][str(i)], cold=True)
    clip = float(np.quantile([r["grad_norm"] for r in calibration["groups"].values()], .9, method="linear"))
    if not 0 < clip < math.inf or not clip == receipt["clip_norm"] == calibration["clip_norm"]:
        raise ValueError("Unqualified AdamW clipping threshold")
    prefix = None
    if args.action == "continue":
        prefix = paths["pilot"]
        if args.pilot_result is not None:
            marker = args.pilot_result.resolve(strict=True)
            if marker.name != "RESULT.json" or sha(marker) != args.pilot_sha256:
                raise ValueError("Unbound final pilot attempt")
            prefix = marker.parent
        _chain(session, prefix, paths["pilot"], "pilot", args.digest)
        prior = _receipt(prefix, "pilot", args.digest, session.identity)
        if prior["status"] != "PILOT_PASSED" or not prior["pilot_passed"]:
            raise ValueError("Main training requires a successful pilot")
        _screen(session, paths["screen_main"], "screen_main", args.digest)
    resumed_from = None
    if args.resume is not None:
        _chain(session, args.resume, paths[args.action], args.action, args.digest)
        old = args.resume.resolve()/"RESULT.json"
        resumed_from = dict(path=str(old), sha256=sha(old))
        # Allocate the child once. Never resume the same boundary twice.
        record(paths[args.action].with_name(paths[args.action].name + "-" + resumed_from["sha256"] + ".json"),
               dict(parent=resumed_from, next_job=str(args.job.resolve())))
    return dict(qualification_sha256=sha(path/"RESULT.json"), resumed_from=resumed_from,
                **train(session, args, spec, baseline=baseline, clip_norm=clip, prefix=prefix))
