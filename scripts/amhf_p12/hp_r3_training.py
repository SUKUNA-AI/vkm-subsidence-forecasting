"""One fixed R3 TRAIN plan. The campaign owns the production route and GPU lease."""
from contextlib import closing
from dataclasses import asdict
import json
from math import isfinite
from pathlib import Path
from shutil import copyfileobj
from time import monotonic

import torch

from scripts.amhf_p12 import hp_coverage, hp_r3_runtime as runtime
from scripts.amhf_p12.hp_plan_binding import HPCheckpointCoverage
from scripts.amhf_p12.hp_r3_steps import monitor_rows
from scripts.amhf_p12.hp_schedule import CommittedCoverage, CoverageGatedAdaptivePlateau, CoveragePlateauConfig
from scripts.amhf_p12.sparse_train import capture_rng, restore_rng

PILOT, MAX_UPDATES = 512, 8192
SAVE_EVERY = 16
LEDGER = HPCheckpointCoverage.PROJECTION_NAME


def _log(stream, **entry):
    line = json.dumps(entry, allow_nan=False, ensure_ascii=False)
    stream.write(line + "\n")
    stream.flush()


def _coverage(bound, step):
    cursor = bound.cursor(step)
    links = {group for update in bound.order[:step] for group, _ in update}
    return CommittedCoverage(step, cursor.presentations, cursor.unique_parents, len(links))


def _checks(bound):
    end = len(bound.order)
    if not PILOT <= end <= MAX_UPDATES:
        raise ValueError("R3 requires 512 to 8192 total updates")
    seen = _coverage(bound, PILOT)
    if (seen.presentations != 4096 or seen.operator_links < 20
            or any(len(update) != 4 or any(len(ids) != 2 for _, ids in update)
                   for update in bound.order[:PILOT])):
        raise ValueError("R3 pilot needs 512 full updates, 4096 presentations and 20 operator links")
    return (64, 128, *range(256, end, 256), end)


def _adamw_groups(optimizer, scheduler, session):
    """Validate actual saved moments against the bound parameters, not the log counters."""
    state, groups = optimizer["state"], optimizer["param_groups"]
    step = scheduler.updates
    expected = scheduler._learning_rates(step, scheduler.reductions)
    ids = [idx for group in groups for idx in group["params"]]
    if len(set(ids)) != len(ids) or set(state) != (set(ids) if step else set()):
        raise ValueError("Missing or unexpected AdamW parameter states")
    result = []
    for i, (group, live, config, lr) in enumerate(zip(
            groups, session.optimizer.param_groups, session.optimizer_config["groups"], expected, strict=True)):
        if (group["lr"] != lr or not isfinite(lr) or lr <= 0
                or group.get("param_names") != config.get("parameters")):
            raise ValueError("AdamW group identity or learning rate mismatch")
        row = dict(group=i, role=config.get("role"), parameter_count=len(group["params"]),
                   lr=group["lr"], expected_lr=lr, step=step, initialized=bool(step))
        if step:
            moments = {"exp_avg": [], "exp_avg_sq": []}
            for idx, parameter in zip(group["params"], live["params"], strict=True):
                slot = state[idx]
                if slot["step"].item() != step:
                    raise ValueError("AdamW parameter step disagrees with the scheduler")
                for key, values in moments.items():
                    value = slot[key]
                    if value.shape != parameter.shape or value.dtype != parameter.dtype:
                        raise ValueError("AdamW moment shape or dtype mismatch")
                    values.append(value.detach().reshape(-1))
            for key, values in moments.items():
                vector = torch.cat(values).cpu().double()
                if not torch.isfinite(vector).all() or key == "exp_avg_sq" and (vector < 0).any():
                    raise FloatingPointError(f"Invalid AdamW {key}")
                row[key + "_l2"] = torch.linalg.vector_norm(vector).item()
                row[key + "_abs_max"] = vector.abs().max().item()
        result.append(row)
    return result


def _copy_verified(source, target, expected):
    with source.open("rb") as src, target.open("xb") as dst:
        copyfileobj(src, dst)
    if runtime._digest(target) != expected:
        raise ValueError(f"Changed R3 prefix file {source.name}")


class _Run:
    def __init__(self, session, args, spec, baseline, clip_norm):
        self.session, self.job, self.baseline = session, Path(args.job), baseline
        self.action = getattr(args, "action", "qualify")
        self.prior_seconds = 0.
        if any((self.job / name).exists() for name in
               ("last.pt", "selected.pt", LEDGER, "updates.jsonl", "monitor.jsonl", "checkpoints.jsonl", "RESULT.json")):
            raise FileExistsError("Use a fresh R3 job directory")
        if (len(baseline) != 120 or not all(row["physical_ok"] is True for row in baseline)
                or not isfinite(clip_norm) or clip_norm <= 0 or session.optimizer.state):
            raise ValueError("Expected 120 safe initial TRAIN tasks, calibrated clip and fresh AdamW")
        runtime.monitor_summary(baseline, baseline)
        self.checks = _checks(session.bound)
        self.projection = HPCheckpointCoverage(session.bound, self.job)
        # A cadence quantum is 64 full updates. Only observe at the specified multiples.
        cfg = CoveragePlateauConfig(warmup_updates=64, start_lr=1e-5, peak_lr=spec["peak_lr"],
                                    evaluation_interval=512, min_operator_links=20,
                                    min_presentations=4096, min_unique_parents=1000)
        scales = [g["lr_multiplier"] for g in session.optimizer_config["groups"]]
        self.scheduler = CoverageGatedAdaptivePlateau(session.optimizer, cfg, group_lr_scales=scales)
        self.config = dict(identity=session.identity, spec_sha256=args.digest, clip_norm=float(clip_norm),
                           baseline_sha256=hp_coverage._digest(baseline), monitor_policy=runtime.POLICY,
                           hp_plan_sha256=session.bound.plan_sha256, hp_schedule_sha256=session.bound.schedule_sha256,
                           bank_sha256=self.projection.plan["bank"]["sha256"], **self.projection.configuration())
        self.report = dict(checks=[], pilot_rows=[], pilot_passed=False, physical_failure_step=None)

    @property
    def step(self):
        return self.scheduler.updates

    def save(self, select=False):
        start = monotonic()
        session, best = self.session, self.scheduler.run_best
        payload = dict(signature=session.model.signature, schema=session.model.schema.manifest(),
                       model=session.model.state_dict(), optimizer=session.optimizer.state_dict(),
                       scheduler=self.scheduler.state_dict(), rng=capture_rng(session.device),
                       cursor=dict(completed_steps=self.step), hp_plan_cursor=session.bound.cursor(self.step).as_dict(),
                       best=float("inf") if best is None else best, report=self.report, run_config=self.config)
        payload["adamw_groups"] = _adamw_groups(payload["optimizer"], self.scheduler, session)
        runtime.save_boundary(self.job, payload, self.projection, select=select)
        with (self.job / "checkpoints.jsonl").open("a", encoding="utf-8") as log:
            _log(log, step=self.step, adamw_groups=payload["adamw_groups"],
                 last_sha256=self.projection.r3_last_sha256, selected_step=self.scheduler.run_best_update,
                 selected_sha256=self.report.get("selected_checkpoint_sha256"))
        return monotonic() - start

    def initial(self):
        hp_coverage.save_atomic(self.projection.path, self.projection.seed)
        self.save()
        self.restore()

    def verify(self, saved):
        if hp_coverage._encode(saved["run_config"]) != hp_coverage._encode(self.config):
            raise ValueError("R3 identity, plan, baseline or clipping changed")
        if (saved["signature"] != self.session.model.signature
                or saved["schema"] != self.session.model.schema.manifest()):
            raise ValueError("R3 signature or schema mismatch")
        schedule = runtime._schedule(saved, self.projection)
        if (schedule.config != self.scheduler.config or schedule.scales != self.scheduler.scales
                or saved["adamw_groups"] != _adamw_groups(saved["optimizer"], schedule, self.session)):
            raise ValueError("AdamW or schedule diagnostic mismatch")

    def restore(self):
        saved = runtime.recover_boundary(self.job, self.projection)
        self.verify(saved)
        if saved["report"].get("selected_checkpoint_sha256") is not None:
            self.verify(runtime._load(self.job / "selected.pt"))
        self.session.model.load_state_dict(saved["model"], strict=True)
        self.session.optimizer.load_state_dict(saved["optimizer"])
        self.scheduler.load_state_dict(saved["scheduler"])
        self.report = saved["report"]
        restore_rng(saved["rng"], self.session.device)

    def resume(self, source, *, pilot):
        # Recovery may repair a projection. Never point it at the source directory.
        source = Path(source)
        result = json.loads((source / "RESULT.json").read_bytes())
        identity = source / "IDENTITY.json"
        if (result["spec_sha256"] != self.config["spec_sha256"]
                or result["identity_sha256"] != runtime._digest(identity)
                or json.loads(identity.read_bytes()) != self.session.identity
                or result["action"] != ("pilot" if pilot else self.action)):
            raise ValueError("Wrong prefix identity, specification or action")
        if pilot:
            if (result["status"] != "PILOT_PASSED" or result["pilot_passed"] is not True
                    or result["completed_steps"] != PILOT or not result["selected_sha256"]):
                raise ValueError("Continuation requires a successful R3 pilot")
        else:
            if (result["status"] not in ("PARTIAL_TIMEBOX", "STOP_REQUESTED")
                    or result["completed_steps"] >= (PILOT if self.action == "pilot" else self.checks[-1])):
                raise ValueError("Only unfinished interrupted attempts can resume")
            self.prior_seconds = result["training_seconds"]
            if not isfinite(self.prior_seconds) or self.prior_seconds < 0:
                raise ValueError("Missing or invalid elapsed time in interrupted attempt")
        for name, field in (("last.pt", "last_sha256"), (LEDGER, "coverage_sha256"),
                            ("selected.pt", "selected_sha256")):
            if name != "selected.pt" or result[field] is not None:
                _copy_verified(source / name, self.job / name, result[field])
        self.restore()
        checks = [row["step"] for row in self.report["checks"]]
        if (self.step != result["completed_steps"] or checks != [n for n in self.checks if n <= self.step]
                or self.scheduler.last_observed_update != (checks[-1] if checks else -1)
                or self.scheduler.stop_reason is not None
                or any(n is not None and n < PILOT for n in
                       (self.scheduler.run_best_update, self.scheduler.significant_update))
                or self.report["physical_failure_step"] is not None
                or any(row["physical_ok"] is not True for row in self.report["checks"])
                or self.report.get("selected_checkpoint_sha256") != result["selected_sha256"]
                or self.report.get("selected_optimizer_step") != result["selected_optimizer_step"]):
            raise ValueError("Inconsistent R3 prefix progress")
        if pilot:
            if not self.report["pilot_passed"] or not self.pilot_ok():
                raise ValueError("Pilot gate readback failed")
            self.report["pilot_last_sha256"] = result["last_sha256"]

    def pilot_ok(self):
        recent = self.report["pilot_rows"]
        seen = _coverage(self.session.bound, PILOT)
        return (self.step == PILOT and self.report["physical_failure_step"] is None
                and seen == self.scheduler.last_coverage
                and self.scheduler._gate(seen) and self.scheduler.last_scheduled_admissible
                and self.scheduler.run_best_update == self.scheduler.significant_update == PILOT
                and [item["step"] for item in recent] == [256, PILOT]
                and all(runtime.pilot_gate(item["rows"], self.baseline)["passed"] for item in recent))

    def observe(self, stream, *, scheduled):
        rows = monitor_rows(self.session.monitor, self.session.model)
        decision = runtime.monitor_summary(rows, self.baseline)
        seen = _coverage(self.session.bound, self.step)
        gate = runtime.pilot_gate(rows, self.baseline) if self.step <= PILOT else None
        safe = all(row["physical_ok"] is True for row in rows)
        if not safe:
            self.report.update(physical_failure_step=self.step, pilot_passed=False)
        entry = dict(step=self.step, coverage=asdict(seen), scheduled=scheduled, physical_ok=safe,
                     score=decision["score"], rank=decision["rank"], vetoes=decision["vetoes"],
                     pilot_vetoes=gate["vetoes"] if gate else None)
        select = False
        if scheduled:
            # The last short tail may not have crossed a new presentation cadence.
            terminal = (self.step == self.checks[-1] and
                        seen.presentations // self.scheduler.config.evaluation_interval
                        == self.scheduler.last_cadence_index)
            # Keep raw diagnostics, but never let a pre-quorum score seed selection or plateau.
            vetoes = list((gate if gate is not None else decision)["vetoes"])
            if not safe:
                vetoes.append("physical")
            if gate is not None and not gate["passed"] and not vetoes:
                vetoes.append("pilot_gate")
            if not self.scheduler._gate(seen):
                vetoes.append("coverage")
            entry["selection_vetoes"] = vetoes
            selection = dict(decision, vetoes=vetoes, admissible=not vetoes)
            event = runtime.observe_monitor(self.scheduler, selection, seen, is_terminal=terminal)
            select = event["run_best_updated"]
            entry["scheduler_event"] = event
            self.report["checks"].append(entry)
            if self.step in (256, PILOT):
                self.report["pilot_rows"].append(dict(step=self.step, rows=rows))
            if self.step == PILOT:
                self.report["pilot_passed"] = bool(self.pilot_ok())
        _log(stream, **entry, rows=rows, summary=decision["candidate"])
        return select, safe

    def result(self, status):
        selected = self.report.get("selected_checkpoint_sha256")
        if selected is not None and runtime._digest(self.job / "selected.pt") != selected:
            raise ValueError("Selected R3 hash changed after commit")
        return dict(status=status, completed_steps=self.step, pilot_passed=self.report["pilot_passed"],
                    physical_failure_step=self.report["physical_failure_step"],
                    last_sha256=runtime._digest(self.job / "last.pt"),
                    coverage_sha256=runtime._digest(self.projection.path),
                    coverage=asdict(_coverage(self.session.bound, self.step)),
                    selected_sha256=self.report.get("selected_checkpoint_sha256"),
                    selected_optimizer_step=self.report.get("selected_optimizer_step"),
                    stop_reason=self.scheduler.stop_reason)


def initial_checkpoint(session, args, spec, *, baseline, clip_norm):
    """Qualify the full step-zero save and readback without an optimizer step."""
    rates = [g["lr"] for g in session.optimizer.param_groups]
    try:
        run = _Run(session, args, spec, baseline, clip_norm)
        run.initial()
        return run.result("INITIAL_CHECKPOINT_OK")
    finally:
        for group, lr in zip(session.optimizer.param_groups, rates, strict=True):
            group["lr"] = lr


def _interruption(job, deadline):
    if (job / "STOP").exists():
        return "STOP_REQUESTED"
    return "PARTIAL_TIMEBOX" if monotonic() >= deadline else None


def train(session, args, spec, *, baseline, clip_norm, prefix=None):
    """Consume only updates yielded after a successful AdamW step and actual coverage capture."""
    from scripts.amhf_p12.hp_r3_update import groups

    if spec.get("schema") == "amhf.r32.solver/1":
        raise PermissionError("R3.2 pilot requires separate authorization")
    pilot = args.action == "pilot"
    if args.action not in ("pilot", "continue") or pilot != (prefix is None):
        raise ValueError("Only continuation takes a successful pilot prefix")
    limit = 5400 if pilot else spec["main_seconds"]
    if not isfinite(limit) or limit <= 0:
        raise ValueError("Invalid training time limit")
    started = monotonic()
    run = _Run(session, args, spec, baseline, clip_norm)
    resume = getattr(args, "resume", None)
    if resume is not None:
        run.resume(resume, pilot=False)
        if not pilot and run.report["pilot_last_sha256"] != runtime._digest(Path(prefix) / "last.pt"):
            raise ValueError("Interrupted continuation belongs to another pilot")
    elif pilot:
        run.initial()
    else:
        run.resume(prefix, pilot=True)
    deadline = started + limit - run.prior_seconds
    end = PILOT if pilot else run.checks[-1]
    session.model.train()
    status = _interruption(run.job, deadline)
    with (run.job / "updates.jsonl").open("x", encoding="utf-8") as updates, (
            run.job / "monitor.jsonl").open("x", encoding="utf-8") as monitor:
        for target in run.checks:
            if status or target > end:
                break
            if target <= run.step:
                continue
            offsets = range(run.step, target)
            with closing(groups(session, offsets, clip_norm=clip_norm, projection=run.projection)) as iterator:
                for expected, (offset, stats) in zip(offsets, iterator, strict=True):
                    if type(offset) is not int or offset != expected:
                        raise ValueError("Out-of-order R3 update")
                    if (type(stats["clipped"]) is not bool or any(
                            not isfinite(stats[k]) or stats[k] < 0
                            for k in ("loss", "raw_q2", "guard_q2", "grad_norm", "elapsed_s"))):
                        raise FloatingPointError("Invalid R3 update metrics")
                    rates = run.scheduler.get_last_lr()
                    run.scheduler.step()
                    run.projection.completed(run.step, stats.pop("observed_microbatches"))
                    _log(updates, step=run.step, rates=rates, stats=stats)
                    status = _interruption(run.job, deadline)
                    if status:
                        break
                    if run.step % SAVE_EVERY == 0 and run.step != target:
                        elapsed = run.save()
                        print(json.dumps(dict(completed=run.step, checkpoint_s=elapsed, loss=stats["loss"])), flush=True)
                        status = _interruption(run.job, deadline)
                        if status:
                            break
            # A stop between scheduled checks gets a diagnostic readback only.
            select, safe = run.observe(monitor, scheduled=run.step == target)
            elapsed = run.save(select=select)
            print(json.dumps(dict(completed=run.step, checkpoint_s=elapsed, selected=select,
                                  pilot_passed=run.report["pilot_passed"])), flush=True)
            status = status or _interruption(run.job, deadline)
            if not safe:
                status = "STOP_PHYSICAL"
            elif run.scheduler.stop_reason:
                status = "STOP_DEVELOPMENT"
    if not status and run.step != end:
        raise RuntimeError("Incomplete R3 training segment")
    if not status:
        status = "TRAINED"
        if pilot:
            status = "PILOT_PASSED" if run.report["pilot_passed"] else "PILOT_HOLD"
    result = run.result(status)
    result["training_seconds"] = run.prior_seconds + (monotonic() - started)
    if pilot:
        result["pilot_passed"] = status == "PILOT_PASSED"
    return result
