"""Cost-aware solver selection inside the adopted native physical step."""

from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from time import perf_counter
from typing import Callable

import numpy as np

from native_binding import matrix_digest
from native_hook import LinearCandidate, advance_bound
from vkm_world.representations.world0.step_context import StepContext


DIRECT = "AUTHORITATIVE_DIRECT"


@dataclass(frozen=True)
class Cost:
    setup_s: float
    solve_p95_s: float
    uncertainty_s: float
    remaining_rhs: int
    cache_hit: bool
    measured: bool

    def upper(self):
        numbers = (self.setup_s, self.solve_p95_s, self.uncertainty_s)
        if (not self.measured or any(not math.isfinite(x) or x < 0 for x in numbers)
                or self.solve_p95_s <= 0 or self.remaining_rhs < 1):
            return float("inf")
        setup = 0.0 if self.cache_hit else self.setup_s / self.remaining_rhs
        return setup + self.solve_p95_s + self.uncertainty_s


@dataclass(frozen=True)
class TrialSolution:
    value: np.ndarray
    applied: str
    steps: int
    fallback_reason: str | None = None
    learned_effect: float | None = None


@dataclass(frozen=True)
class Route:
    key: str
    kind: str
    matrix_sha256: str
    dt_s: int
    allowed_classes: frozenset[str]
    qualification_path: Path
    qualification_sha256: str
    cost: Cost
    action: Callable[[np.ndarray], TrialSolution] | None = None
    context_action: Callable[[np.ndarray, StepContext], TrialSolution] | None = field(default=None, kw_only=True)

    def __post_init__(self):
        if (self.action is None) == (self.context_action is None):
            raise ValueError("declare exactly one route action")


def _pinned(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _qualification(route):
    if not _pinned(route.qualification_sha256):
        return None
    try:
        raw = Path(route.qualification_path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != route.qualification_sha256:
            return None
        receipt = json.loads(raw)
    except (OSError, UnicodeError, ValueError):
        return None
    if not isinstance(receipt, dict) or (
        receipt.get("status") != "SCOPED_PASS"
        or receipt.get("scope") != "NATIVE_NUMERICAL_DISPATCH_ADMISSION"
        or receipt.get("matrix_sha256") != route.matrix_sha256
        or receipt.get("dt_s") != route.dt_s
        or receipt.get("kind") != route.kind
        or receipt.get("original_operator_guard") is not True
        or (route.kind == "LEARNED_COARSE" and not _pinned(receipt.get("model_sha256")))
    ):
        return None
    return receipt


def _cost_record(cost):
    return {name: None if isinstance(value, (float, np.floating)) and not math.isfinite(value) else value
            for name, value in vars(cost).items()}


def choose_route(matrix_sha, dt_s, capability, direct, routes, *, experiment=None):
    """Use only the exact operator/interval and prequalified routes."""
    direct_upper = direct.upper()
    eligible = []
    decisions = []
    if len({route.key for route in routes}) != len(routes):
        raise ValueError("Duplicate route names")
    for route in routes:
        upper = route.cost.upper()
        qualification = _qualification(route)
        if route.kind not in {"DETERMINISTIC", "LEARNED_COARSE"}:
            why = "UNSUPPORTED_ROUTE"
        elif qualification is None:
            why = "QUALIFICATION_MISSING"
        elif route.matrix_sha256 != matrix_sha or route.dt_s != dt_s:
            why = "WRONG_OPERATOR_OR_INTERVAL"
        elif (capability is None or capability.matrix_sha256 != matrix_sha
              or capability.system_class not in route.allowed_classes
              or (route.kind == "LEARNED_COARSE"
                  and (capability.system_class != "SPD" or capability.method != "PCG"))):
            why = "INCOMPATIBLE_SYSTEM_CLASS"
        elif experiment == route.key:
            why = "ELIGIBLE_MATCHED_EXPERIMENT"
        elif not math.isfinite(upper) or not math.isfinite(direct_upper):
            why = "COST_NOT_SUPPORTED"
        elif upper >= direct_upper:
            why = "AUTHORITATIVE_DIRECT_CHEAPER"
        else:
            why = "ELIGIBLE_BY_COST"
        decisions.append(dict(key=route.key, kind=route.kind, reason=why,
                              proposed_cost=_cost_record(route.cost),
                              upper_s=upper if math.isfinite(upper) else None,
                              qualification_sha256=route.qualification_sha256,
                              model_sha256=None if qualification is None else qualification.get("model_sha256")))
        if why.startswith("ELIGIBLE_"):
            eligible.append((route, upper))
    if experiment is not None:
        selected = next((route for route, _ in eligible if route.key == experiment), None)
    else:
        selected = min(eligible, key=lambda pair: pair[1])[0] if eligible else None
    trace = dict(dt_s=dt_s, matrix_sha256=matrix_sha,
                 system_class=None if capability is None else capability.system_class,
                 selected=DIRECT if selected is None else selected.key,
                 direct_cost=_cost_record(direct), direct_upper_s=direct_upper if math.isfinite(direct_upper) else None,
                 policy="MATCHED_EXPERIMENT" if experiment is not None else "PESSIMISTIC_TOTAL_COST",
                 experiment_requested=experiment, routes=decisions)
    return selected, trace


def put_receipt(path, payload):
    """Write strict JSON atomically, accepting NumPy scalar values."""
    path = Path(path)

    def convert(value):
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"Unsupported receipt value {type(value).__name__}")

    content = json.dumps(payload, ensure_ascii=False, allow_nan=False, default=convert, indent=2)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                         dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(content + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def advance_dispatched(adopted, bound, fields, begin, end, output, *,
                       routes_by_dt, capabilities, direct_costs, accept=None,
                       experiment_by_dt=None, pinned_matrix_sha256=None, factor_overrides=None):
    """Expose the real solver route through the existing guarded step and rollback."""
    missing_cost = Cost(0, 0, 0, 1, False, False)
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    dt = end - begin
    if dt <= 0 or dt % 2 or set(routes_by_dt) - {dt, dt // 2}:
        raise ValueError("Routes must bind the full or half interval of this step")

    dispatch_started = perf_counter()
    attempted = []
    decisions = []
    candidates = {}
    selected_routes = {}
    selected_overrides = {}
    pinned_matrix_sha256 = pinned_matrix_sha256 or {}
    factor_overrides = factor_overrides or {}

    def callback(route):
        def attempt(rhs, context=None):
            start = perf_counter()
            report = dict(dt_s=route.dt_s, key=route.key, kind=route.kind)
            try:
                if route.context_action is None:
                    trial = route.action(rhs)
                else:
                    report["step_context"] = context.provenance()
                    trial = route.context_action(rhs, context)
                if not isinstance(trial, TrialSolution):
                    raise TypeError("Candidate needs explicit provenance")
                report.update(applied=trial.applied, steps=trial.steps,
                              fallback_reason=trial.fallback_reason, learned_effect=trial.learned_effect)
                if (trial.applied != route.kind or trial.fallback_reason is not None or trial.steps < 1):
                    raise ValueError("Candidate made no declared solver contribution")
                if route.kind == "LEARNED_COARSE" and (
                    trial.learned_effect is None or not math.isfinite(trial.learned_effect)
                    or trial.learned_effect <= 128 * np.finfo(np.float64).eps
                ):
                    report["learned_effect"] = None
                    raise ValueError("Learned correction is absent or at the FP64 floor")
                return trial.value
            except (ArithmeticError, MemoryError, RuntimeError, TypeError, ValueError) as error:
                report["rejection"] = f"{type(error).__name__}: {error}"
                raise
            finally:
                report["runtime_s"] = perf_counter() - start
                attempted.append(report)
        return attempt

    for dt_s, routes in routes_by_dt.items():
        digest = pinned_matrix_sha256.get(dt_s)
        if digest is None:
            digest = matrix_digest(bound.factor(dt_s)["A"])
        elif not _pinned(digest):
            raise ValueError("Frozen operator identity is malformed")
        route, choice = choose_route(
            digest, dt_s, capabilities.get(dt_s), direct_costs.get(dt_s, missing_cost), routes,
            experiment=(experiment_by_dt or {}).get(dt_s),
        )
        decisions.append(choice)
        if route is not None:
            selected_routes[dt_s, route.key] = route.kind
            if route.context_action is None:
                candidates[dt_s] = LinearCandidate(route.key, digest, callback(route))
            else:
                candidates[dt_s] = LinearCandidate(route.key, digest, context_action=callback(route))
            factory = factor_overrides.get((dt_s, route.key))
            if factory is not None:
                if route.kind != "DETERMINISTIC" or dt_s not in pinned_matrix_sha256:
                    raise ValueError("A complete alternate factor requires an independently pinned deterministic route")
                selected_overrides[dt_s] = factory

    decision_s = perf_counter() - dispatch_started
    tally_before = dict(bound.tally)
    try:
        hook_arguments = {"factor_overrides": selected_overrides} if selected_overrides else {}
        fields_out, step, provenance = advance_bound(
            adopted, bound, fields, begin, end, output, candidates, accept=accept, **hook_arguments,
        )
    except (ArithmeticError, AssertionError, OSError, RuntimeError, TypeError, ValueError) as error:
        bound.tally = tally_before
        if output.is_dir():
            put_receipt(output / "SOLVER_DISPATCH.json",
                        dict(status="HOLD", error=f"{type(error).__name__}: {error}",
                             decisions=decisions, attempted=attempted,
                             dispatch_timing=dict(route_choice_s=decision_s,
                                                  elapsed_before_receipt_s=perf_counter()-dispatch_started),
                             learned_contribution_committed=False))
        raise

    provenance["dispatch_timing"] = dict(
        route_choice_s=decision_s, elapsed_before_receipt_s=perf_counter()-dispatch_started,
    )
    try:
        return fields_out, step, _seal_dispatch(output, dt, decisions, attempted, selected_routes, accept, provenance)
    except BaseException:
        bound.tally = tally_before
        raise


def _seal_dispatch(output, dt, decisions, attempted, selected_routes, accept, provenance):
    physical_fallback = provenance["route"] == "FALLBACK_AFTER_PHYSICAL_REJECTION"
    calls = []
    retry_start = (len(json.loads((output / "REJECTED_TRIAL.json").read_bytes())["calls"])
                   if physical_fallback else 0)
    for index, call in enumerate(provenance["linear_calls"]):
        accepted = call["kind"] == "CANDIDATE_ACCEPTED"
        learned = accepted and selected_routes[call["dt_s"], call["solver"]] == "LEARNED_COARSE"
        selected_for_commit = call["dt_s"] == dt // 2 and index >= retry_start
        applied = call["solver"] if accepted else (
            "OVERRIDE_REJECTED_BEFORE_RETRY" if call.get("complete_override_rejected") else DIRECT
        )
        calls.append({**call, "applied": applied,
                      "candidate_proposed": call["kind"] != "NO_CANDIDATE",
                      "learned_gate_pass": learned, "learned_used_in_linear_solve": learned,
                      "trial_accepted": index >= retry_start,
                      "selected_substep_for_commit": selected_for_commit,
                      "committed_learned": learned and selected_for_commit,
                      "reverted_by_physical_guard": accepted and physical_fallback})
    receipt = dict(status="PASS", physical_route=provenance["route"],
                   learned_contribution_committed=any(row["committed_learned"] for row in calls),
                   native_factor_used=any(row["applied"] == DIRECT for row in calls),
                   complete_state_guard="APPLIED" if accept is not None else "ORIGINAL_ADOPTED",
                   prior_fields_unchanged=provenance["prior_fields_unchanged"],
                   calendar_write=provenance["calendar_write"],
                   dispatch_timing=provenance["dispatch_timing"], native_step_timing=provenance.get("timing"),
                   decisions=decisions, attempted=attempted, linear_calls=calls)
    put_receipt(output / "SOLVER_DISPATCH.json", receipt)
    return receipt
