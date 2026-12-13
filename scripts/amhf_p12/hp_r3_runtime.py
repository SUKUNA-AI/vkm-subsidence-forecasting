"""Opt-in R3 TRAIN decisions and recoverable single-writer trainer boundaries.

The caller pins the task set and computes certified physical checks. No fit,
external validation, model construction, or launch happens in this module.
"""
from collections import defaultdict
from hashlib import sha256
from math import ceil, fsum, isfinite
from pathlib import Path
from types import SimpleNamespace

from scripts.amhf_p12 import hp_coverage
from scripts.amhf_p12.hp_schedule import (
    CommittedCoverage, CoverageGatedAdaptivePlateau, CoveragePlateauConfig,
)

POLICY = "amhf.r3.train-paired/1"
BOUNDARY = "amhf.r3.boundary/1"
_TASK = ("operator_id", "parent_id", "stage_id")
_BINDINGS = (*_TASK, "recipe_id", "recipe_index", "operator_sha256", "operator_group",
             "carrier", "dt_s", "origin", "stage", "state_sha256", "split", "task_id",
             "bank_sha256", "monitor_sha256", "plan_sha256", "stage_order_sha256",
             "r_norm", "b_norm", "r_sha256", "b_sha256", "x_sha256",
             "anchor_sha256", "remaining_sha256", "anchor_weights", "anchor_energy_ok")
_METRICS = ("q_raw", "q_guarded", "raw_residual", "guarded_residual",
            "raw_energy", "guarded_energy", "scale")


def _tasks(rows):
    tasks = {}
    for row in rows:
        key = tuple(row.get(k) for k in _TASK)
        if (any(type(k) is not str or not k.strip() for k in key) or key in tasks
                or row.get("split", "train") != "train" or row.get("carrier") in hp_coverage.PROTECTED):
            raise ValueError("Expected distinct TRAIN operator/parent/stage tasks")
        for field in ("r_norm", "b_norm"):
            if field in row and (type(row[field]) not in (float, int)
                                 or not isfinite(row[field]) or row[field] <= 0):
                raise ValueError(f"Unknown or zero normalization {field}")
        for field in _METRICS:
            value = row.get(field)
            if type(value) not in (float, int) or not isfinite(value) or value < 0:
                raise ValueError(f"Missing, negative or nonfinite TRAIN metric {field}")
        if any(type(row.get(k)) is not bool for k in ("physical_ok", "resolved_gain")):
            raise ValueError("Missing or invalid physical and usefulness flags")
        tasks[key] = row
    if not tasks:
        raise ValueError("Empty TRAIN monitor")
    return tasks


def _mean(values):
    return fsum(values) / len(values)


def _stats(values):
    values = sorted(values)
    n = len(values)
    count = ceil(n / 10)
    return dict(mean=_mean(values), p10=values[ceil(n * .1) - 1],
                p50=values[ceil(n * .5) - 1], p95=values[ceil(n * .95) - 1],
                max=values[-1], tail_mean=_mean(values[-count:]))


def _summarize(tasks):
    groups = defaultdict(list)
    for key in sorted(tasks):
        row = tasks[key]
        # Square each task before either average. A large operator gets one vote.
        q2 = float(row["q_guarded"]) * row["q_guarded"]
        if not isfinite(q2):
            raise ValueError("Nonfinite squared guarded q")
        groups[key[0]].append(dict(row, scale_error=abs(row["scale"] - 1.), q_guarded_squared=q2))
    metrics = (*_METRICS, "scale_error", "q_guarded_squared")
    ops = {}
    for operator, rows in groups.items():
        ops[operator] = dict(count=len(rows), useful=sum(row["resolved_gain"] for row in rows),
                             **{k: _stats([r[k] for r in rows]) for k in metrics})
    pooled = {k: _stats([r[k] for rows in groups.values() for r in rows]) for k in metrics}
    macro = {k: _mean([op[k]["mean"] for op in ops.values()]) for k in metrics}
    return dict(operators=ops, macro=macro, pooled=pooled, task_count=len(tasks),
                operator_count=len(ops), tail_count=ceil(len(tasks) / 10),
                useful=sum(op["useful"] for op in ops.values()))


def monitor_summary(rows, baseline):
    """Rank against one fixed paired reference. Lower is better, exact ties keep the earlier step.

    R is normalized by ||b||, q by ||r||. Energies are nonnegative errors.
    Rank by macro mean squared guarded q, upper-decile guarded R, worst
    operator mean R ratio and negative lower-decile paired fractional gain.
    A zero reference R permits only exact zero and contributes no ratio.
    """
    now, ref = _tasks(rows), _tasks(baseline)
    if now.keys() != ref.keys():
        raise ValueError("Different paired TRAIN populations")
    gains, identities, vetoes = [], [], []
    for key in sorted(now):
        a, b = now[key], ref[key]
        identity = {k: a[k] for k in _BINDINGS if k in a}
        if hp_coverage._encode(identity) != hp_coverage._encode({k: b[k] for k in _BINDINGS if k in b}):
            raise ValueError("Paired TRAIN task binding changed")
        identities.append(identity)
        if not (a["physical_ok"] and b["physical_ok"]):
            vetoes.append(f"{key}:physical")
        before, after = b["guarded_residual"], a["guarded_residual"]
        if before > 0:
            gains.append((before - after) / before)
        elif after != 0:
            vetoes.append(f"{key}:zero_reference")
    candidate, base = _summarize(now), _summarize(ref)
    ratios = []
    for operator, cur in candidate["operators"].items():
        old = base["operators"][operator]
        for metric, stat in (("raw_residual", "max"), ("guarded_residual", "mean"),
                             ("guarded_energy", "mean")):
            if cur[metric][stat] > old[metric][stat]:
                vetoes.append(f"{operator}:{metric}.{stat}")
        before = old["guarded_residual"]["mean"]
        if before > 0:
            ratios.append(cur["guarded_residual"]["mean"] / before)
    for metric in ("raw_residual", "guarded_residual"):
        for stat in ("p95", "max"):
            if candidate["pooled"][metric][stat] > base["pooled"][metric][stat]:
                vetoes.append(f"{metric}.{stat}")
    if candidate["useful"] < base["useful"]:
        vetoes.append("useful")
    score = candidate["macro"]["q_guarded_squared"]
    if not ratios or not gains:
        vetoes.append("no_positive_reference")
        rank = None
    else:
        rank = (score, candidate["pooled"]["guarded_residual"]["tail_mean"],
                max(ratios), -_stats(gains)["p10"])
        if not all(map(isfinite, rank)):
            raise ValueError("Nonfinite paired TRAIN rank")
    return dict(policy=POLICY, tasks_sha256=hp_coverage._digest(identities),
                candidate=candidate, baseline=base, rank=rank, score=score,
                vetoes=vetoes, admissible=not vetoes)


def pilot_gate(rows, baseline):
    """Strict TRAIN pilot screen only. No tolerance or unpaired aggregate substitution."""
    result = monitor_summary(rows, baseline)
    now, base, vetoes = result["candidate"], result["baseline"], result["vetoes"]
    for k in ("q_raw", "q_guarded", "guarded_residual"):
        if now["macro"][k] >= base["macro"][k]:
            vetoes.append(f"{k}.macro_no_improvement")
    if now["pooled"]["guarded_residual"]["tail_mean"] >= base["pooled"]["guarded_residual"]["tail_mean"]:
        vetoes.append("guarded_residual.tail_no_improvement")
    for k in ("raw_residual", "q_raw", "q_guarded", "raw_energy", "guarded_energy", "scale_error"):
        if now["macro"][k] > base["macro"][k]:
            vetoes.append(f"{k}.macro")
        for stat in ("p95", "max", "tail_mean"):
            if now["pooled"][k][stat] > base["pooled"][k][stat]:
                vetoes.append(f"{k}.{stat}")
    if any(row["scale"]["max"] == 0 for row in now["operators"].values()):
        vetoes.append("zero_raw_action")
    return dict(result, admissible=not vetoes, passed=not vetoes, decision="HOLD" if vetoes else "GO")


def observe_monitor(scheduler, decision, coverage, *, is_terminal=False):
    """Use the same rank for selection and scheduler best, primary score for LR plateau."""
    if decision["policy"] != POLICY or decision["admissible"] != (not decision["vetoes"]):
        raise ValueError("Wrong or inconsistent R3 decision")
    return scheduler.observe(decision["score"], coverage=coverage, admissible=decision["admissible"],
                             rank=decision["rank"], is_terminal=is_terminal)


def pending_monitor(payload):
    """Return 'scheduled', 'terminal', or None for a restored pre-monitor checkpoint.

    On 'scheduled' observe before another optimizer update. A cadence crossing
    on the last step also counts as scheduled. Never observe it a second time.
    """
    state, cursor = payload["scheduler"], payload["hp_plan_cursor"]
    if (state["stop_reason"] is not None or state["terminal_coverage"] is not None
            or state["last_observed_update"] == cursor["next_update"]):
        return None
    if cursor["presentations"] // state["config"]["evaluation_interval"] > state["last_cadence_index"]:
        return "scheduled"
    return "terminal" if cursor["terminal"] else None


def _digest(path):
    with path.open("rb") as stream:
        digest = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load(path):
    import torch

    return torch.load(path, map_location="cpu", weights_only=True)


def _write(path, payload):
    from scripts.amhf_p12.sparse_train import write_checkpoint

    write_checkpoint(path, payload)


def _schedule(payload, projection):
    """Validate a serialized scheduler without changing trainer state or learning rates."""
    state = payload["scheduler"]
    config = CoveragePlateauConfig(**state["config"])
    optimizer = SimpleNamespace(param_groups=[dict(lr=lr) for lr in state["base_lrs"]])
    scheduler = CoverageGatedAdaptivePlateau(optimizer, config, group_lr_scales=state["group_lr_scales"])
    optimizer.param_groups = payload["optimizer"]["param_groups"]
    scheduler.load_state_dict(state)
    for seen in (scheduler.last_coverage, scheduler.terminal_coverage):
        if seen is None:
            continue
        n = seen.optimizer_updates
        cursor = projection.bound.cursor(n)
        operators = {g for update in projection.bound.order[:n] for g, _ in update}
        if seen != CommittedCoverage(n, cursor.presentations, cursor.unique_parents, len(operators)):
            raise ValueError("Scheduler observations differ from the committed TRAIN prefix")
    return scheduler


def _check(payload, projection):
    config, cursor, report = payload["run_config"], payload["cursor"], payload["report"]
    bound = projection.bound
    step = bound.restore_cursor(payload["hp_plan_cursor"]).next_update
    if (type(cursor["completed_steps"]) is not int or cursor["completed_steps"] != step
            or config["hp_plan_sha256"] != bound.plan_sha256
            or config["hp_schedule_sha256"] != bound.schedule_sha256
            or config["bank_sha256"] != projection.plan["bank"]["sha256"]
            or not all(isinstance(payload[k], dict) for k in ("model", "optimizer", "rng"))):
        raise ValueError("R3 checkpoint is not bound to the exact TRAIN prefix")
    if "epoch" in cursor:
        offset = cursor["next_update"] if cursor["epoch"] == 1 else len(bound.order)
        if offset != step:
            raise ValueError("Sampler offset differs from completed steps")
    scheduler = _schedule(payload, projection)
    selected = report.get("selected_optimizer_step")
    if _r32(payload) and (
            step > 512 or config.get("resume") is not False or report.get("pilot_passed") is not False
            or report.get("slices_passed") is not (selected is not None)
            or selected is not None and (selected != step or step != 512)):
        raise ValueError("Invalid R3.2 pilot or selection boundary")
    if (scheduler.updates != step or scheduler.run_best_update != selected
            or selected is not None and type(selected) is not int
            or payload["best"] != (float("inf") if selected is None else scheduler.run_best)):
        raise ValueError("Scheduler, selection and optimizer boundary disagree")
    return step


def _r32(payload):
    identity = payload["run_config"].get("identity")
    return isinstance(identity, dict) and identity.get("schema") == "amhf.r32.solver/1"


def verify_state(saved, expected, field="checkpoint"):
    """Compare actual tensors (including moments and RNG), not just summary norms."""
    import torch

    if type(saved) is not type(expected):
        raise ValueError(f"Different R3.2 state type at {field}")
    if isinstance(expected, torch.Tensor):
        actual = saved.detach().cpu()
        if (actual.dtype == expected.dtype and actual.shape == expected.shape
                and (not actual.is_floating_point() or torch.isfinite(actual).all())
                and torch.equal(actual.reshape(-1).contiguous().view(torch.uint8),
                                expected.detach().cpu().reshape(-1).contiguous().view(torch.uint8))):
            return
    elif isinstance(expected, dict):
        if saved.keys() == expected.keys():
            for key, value in expected.items():
                verify_state(saved[key], value, f"{field}.{key}")
            return
    elif isinstance(expected, (list, tuple)):
        if len(saved) == len(expected):
            for i, value in enumerate(expected):
                verify_state(saved[i], value, f"{field}[{i}]")
            return
    elif saved == expected:
        return
    raise ValueError(f"Different R3.2 state at {field}")


def _selection(out, payload, *, verify=False):
    """Resolve the only selected file attested by last.pt, never a speculative stage."""
    report = payload["report"]
    expected = report.get("selected_checkpoint_sha256")
    selected = report.get("selected_optimizer_step")
    if selected is None:
        if expected is not None:
            raise ValueError("Selected hash without a selected step")
        return None
    for name in ("selected.pt", ".selection_pending.pt"):
        path = out / name
        if path.is_file() and _digest(path) == expected:
            if verify:
                saved = _load(path)
                if _r32(payload):
                    # Only step 512 can select. The two files differ solely by
                    # the non-self-referential digest in last.pt.
                    expected_report = report.copy()
                    del expected_report["selected_checkpoint_sha256"]
                    verify_state(saved, dict(payload, report=expected_report))
                if (saved["cursor"]["completed_steps"] != selected
                        or saved["report"]["selected_optimizer_step"] != selected
                        or saved["hp_plan_cursor"]["plan_sha256"] != payload["hp_plan_cursor"]["plan_sha256"]
                        or saved["best"] != payload["best"]
                        or any(saved["scheduler"].get(k) != payload["scheduler"].get(k)
                               for k in ("run_best", "run_best_update", "run_best_rank"))):
                    raise ValueError("Selected R3 checkpoint disagrees with last.pt")
            return path
    raise ValueError("Committed R3 selection is missing or changed")


def _lineage(ledger, payload, projection, digest=None):
    """Bind the preceding receipts; the new receipt cannot contain its own file hash."""
    receipts = ledger["commits"]
    offset = ledger["progress"]["update_offset"]
    step = payload["hp_plan_cursor"]["next_update"]
    carried = payload.get(projection.PARENT_FIELD)
    if carried is not None:
        if not receipts or offset != step or receipts[-1]["checkpoint_sha256"] != carried:
            raise ValueError("Repeated R3 save lost its exact coverage predecessor")
    elif step:
        start = payload["hp_coverage_boundary"]["update_start"]
        if offset == step and digest is not None:
            if not receipts or receipts[-1]["checkpoint_sha256"] != digest:
                raise ValueError("Coverage belongs to a different R3 checkpoint")
            receipts = receipts[:-1]
        elif offset != start:
            raise ValueError("R3 coverage is outside the recoverable prefix")
    elif offset or receipts:
        raise ValueError("Nonempty coverage at step zero")
    return dict(schema=BOUNDARY, prefix_sha256=hp_coverage._digest(receipts))


def _finish(out, payload, projection, digest, *, recovering=False):
    selected = _selection(out, payload, verify=recovering)
    ledger = projection.recover(out / "last.pt", digest, payload)
    if selected is not None and selected.name != "selected.pt":
        selected.replace(out / "selected.pt")
    projection.r3_last_sha256 = digest
    projection.r3_ledger_sha256 = hp_coverage._digest(ledger)
    projection.r3_selection = (payload["report"].get("selected_optimizer_step"),
                               payload["report"].get("selected_checkpoint_sha256"))


def recover_boundary(out, projection):
    """Recover legacy publications. R3.2 permits verified live readback only."""
    out = Path(out)
    if projection.path.parent.resolve() != out.resolve():
        raise ValueError("R3 coverage belongs to a different output")
    last = out / "last.pt"
    digest = _digest(last)
    payload = _load(last)
    step = _check(payload, projection)
    ledger = projection._read_projection()
    if _r32(payload) or getattr(projection, "r32_readback_only", False):
        # A fresh process has no trusted commit. No repair, resume, or
        # publication of a speculative selection from an interrupted R3.2 job.
        if (not _r32(payload) or digest != getattr(projection, "r3_last_sha256", None)
                or digest != _digest(last) or not projection.path.is_file()
                or hp_coverage._digest(ledger) != getattr(projection, "r3_ledger_sha256", None)
                or ledger["progress"]["update_offset"] != step
                or _digest(Path(projection.bound.plan_path)) != projection.bound.plan_sha256
                or (out / ".selection_pending.pt").exists()
                or (out / "selected.pt").exists() != (payload["report"].get("selected_optimizer_step") is not None)):
            raise ValueError("R3.2 requires the verified live boundary, never a resume")
    expected = _lineage(ledger, payload, projection, digest)
    # The trainer can publish a pristine step-zero checkpoint by directory rename.
    if (step or "r3_boundary" in payload) and payload.get("r3_boundary") != expected:
        raise ValueError("R3 checkpoint lineage differs from committed history")
    offset = ledger["progress"]["update_offset"]
    if offset:
        rows = [r for update in projection.plan["window"][:offset] for r in hp_coverage._update_rows(update)]
        committed, _, _ = hp_coverage._apply(projection.seed["committed"], rows)
        if hp_coverage._encode(committed) != hp_coverage._encode(ledger["committed"]):
            raise ValueError("Committed R3 coverage differs from the exact prefix")
    _finish(out, payload, projection, digest, recovering=True)
    return payload


def save_boundary(out, payload, projection, *, select=False):
    """Single writer. Stage selection, atomically replace last.pt, then publish its projections.

    Pass a fresh trainer payload and a run-local HPCheckpointCoverage. On error
    stop the writer. Only legacy routes can recover and retry. The selected file
    records its own step, never a self-referential hash or its predecessor's SHA.
    """
    out = Path(out)
    last = out / "last.pt"
    step = payload["cursor"]["completed_steps"]
    if type(select) is not bool or "r3_boundary" in payload or any(k.startswith("hp_coverage_") for k in payload):
        raise ValueError("Expected a fresh R3 trainer payload")
    if projection.path.parent.resolve() != out.resolve() and (step or projection.path.exists()):
        raise ValueError("R3 coverage belongs to a different output")
    previous = getattr(projection, "r3_last_sha256", None)
    if previous is not None:
        if not last.is_file() or _digest(last) != previous:
            raise ValueError("R3 last.pt changed; recover before saving")
    elif last.exists():
        if _load(last)["cursor"]["completed_steps"] != 0:
            raise ValueError("Recover the existing R3 boundary before saving")
        recover_boundary(out, projection)
    if _digest(Path(projection.bound.plan_path)) != projection.bound.plan_sha256:
        raise ValueError("Pinned R3 plan changed")
    fields = projection.checkpoint_fields(step)
    report = payload["report"].copy()
    if (report.get("selected_optimizer_step"), report.get("selected_checkpoint_sha256")) != getattr(
            projection, "r3_selection", (None, None)):
        raise ValueError("Selection changed outside the R3 transaction")
    # This link advances on every write. The coverage predecessor, by contrast,
    # stays pinned to the original receipt for the entire same-step sequence.
    updated = dict(payload, report=report, r3_previous_last_sha256=getattr(projection, "r3_last_sha256", None),
                   **fields)
    if select:
        if not step or report.get("selected_optimizer_step") == step:
            raise ValueError("R3 selection requires a new observed optimizer step")
        report["selected_optimizer_step"] = step
        report.pop("selected_checkpoint_sha256", None)
    _check(updated, projection)
    ledger = projection._read_projection()
    if (hasattr(projection, "r3_ledger_sha256")
            and projection.r3_ledger_sha256 != hp_coverage._digest(ledger)):
        raise ValueError("R3 ledger changed after the previous commit")
    updated["r3_boundary"] = _lineage(ledger, updated, projection)
    if select:
        staged = out / ".selection_pending.pt"
        _write(staged, updated)
        report["selected_checkpoint_sha256"] = _digest(staged)
    else:
        _selection(out, updated)
    _write(last, updated)
    if _r32(updated):
        verify_state(_load(last), updated)
        if select:
            _selection(out, updated, verify=True)
    _finish(out, updated, projection, _digest(last))
    payload["report"].update(report)
    return updated
