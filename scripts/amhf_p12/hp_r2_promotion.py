"""Read-only, fail-closed promotion decision on a pinned independent R2 suite.

The caller verifies receipt file hashes and checkpoint file bytes. Both receipts
must describe the same ordered independent tasks evaluated on the original CSR.
This module returns eligibility only and never promotes or trains a checkpoint.
"""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import fsum, isfinite
import re

import numpy as np

from scripts.amhf_p12.selection import RELATIVE_TOLERANCE

SCHEMA = "vkm.amhf.r2-promotion/1"
SCOPE = "independent_r2_promotion"


def _sha(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def _number(value):
    try:
        return type(value) in (float, int) and isfinite(value) and value >= 0.
    except OverflowError:
        return False


def _digest(document):
    return sha256(json.dumps(document, sort_keys=True, allow_nan=False,
                             separators=(",", ":")).encode("ascii")).hexdigest()


@dataclass(frozen=True)
class PromotionPolicy:
    suite_sha256: str
    incumbent_sha256: str
    inventory_sha256: str
    top_k: int
    rollout_steps: int
    absolute_goal_limit_m: float | None
    goal_inventory_sha256: str | None = None
    strict_closure_limit: float = 1e-10

    def __post_init__(self):
        if not all(map(_sha, (self.suite_sha256, self.incumbent_sha256, self.inventory_sha256))):
            raise ValueError("The independent suite, task inventory and immutable incumbent require SHA-256 pins")
        if any(type(n) is not int or n < 1 for n in (self.top_k, self.rollout_steps)):
            raise ValueError("Top-k and rollout length must be positive integers")
        if (self.absolute_goal_limit_m is None) != (self.goal_inventory_sha256 is None):
            raise ValueError("Preregister the goal inventory and permitted absolute error together")
        if self.absolute_goal_limit_m is not None and (not _number(self.absolute_goal_limit_m)
                                                       or not _sha(self.goal_inventory_sha256)):
            raise ValueError("The goal inventory and absolute goal error require valid pins")
        if not _number(self.strict_closure_limit) or not 0. < self.strict_closure_limit <= 1e-10:
            raise ValueError("The original FP64 closure tolerance cannot exceed 1e-10")

    @property
    def digest(self):
        return _digest(dict(schema=SCHEMA, **asdict(self)))


class MissingEvidence(ValueError):
    """The independent evaluation has no result for a required criterion."""


def _column(rows, key, valid=_number, *, optional=False):
    values = [row.get(key) for row in rows] if optional else [row[key] for row in rows]
    if not values or any(value is None for value in values):
        raise MissingEvidence(f"Missing {key}")
    if not all(valid(value) for value in values):
        raise ValueError(f"Invalid {key}")
    return values


def _anchors(receipt, expected_sha, suite_sha):
    if (receipt.get("scope") != SCOPE or receipt.get("checkpoint_sha256") != expected_sha
            or receipt.get("suite_sha256") != suite_sha):
        raise ValueError("Checkpoint, independent suite or evaluation scope differs from its pin")
    rows = receipt["tasks"]
    return rows, list(zip(_task_keys(rows), _column(rows, "base_residual"), _column(rows, "base_energy"),
                          strict=True))


def _task_keys(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError("Independent tasks must be a nonempty ordered list")
    ids = _column(rows, "task_id", lambda v: isinstance(v, str) and bool(v))
    operators = _column(rows, "operator_sha256", _sha)
    keys = list(zip(operators, ids, strict=True))
    if len(set(keys)) != len(rows):
        raise ValueError("Duplicate independent task identity")
    return keys


def inventory_digest(tasks):
    """Preregister ordered operator/task keys before observing candidate metrics."""
    return _digest(_task_keys(tasks))


def _mean(values):
    return fsum(value / len(values) for value in values)


def _tail(values):
    return dict(p95=float(np.quantile(values, .95)), max=max(values))


def _raw(rows, top_k):
    values = _column(rows, "raw_residual", optional=True)
    if len(values) < top_k:
        raise MissingEvidence("Independent suite does not contain the pinned top-k population")
    return dict(median=float(np.median(values)), **_tail(values),
                top_k_mean=_mean(sorted(values, reverse=True)[:top_k]))


def _guarded(rows):
    base = _column(rows, "base_residual")
    guarded = _column(rows, "guarded_residual", optional=True)
    useful = _column(rows, "resolved_useful", lambda v: type(v) is bool, optional=True)
    gains = [1. - value / reference if reference else 0.
             for value, reference in zip(guarded, base, strict=True)]
    if not all(map(isfinite, gains)):
        raise ValueError("Nonfinite normalized original residual gain")
    if any(resolved and gain <= 0. for resolved, gain in zip(useful, gains, strict=True)):
        raise ValueError("Resolved usefulness contradicts the measured original residual gain")
    return dict(mean_gain=_mean(gains), useful_count=sum(useful),
                nonworsening=all(value <= reference * (1. + RELATIVE_TOLERANCE)
                                 for value, reference in zip(guarded, base, strict=True)))


def _energy(rows):
    values = _column(rows, "guarded_energy", optional=True)
    return dict(mean=_mean(values), **_tail(values))


def _goal_ids(rows):
    return _column(rows, "qualified_goal_ids", lambda v: isinstance(v, list)
                   and all(isinstance(item, str) and bool(item) for item in v) and len(set(v)) == len(v),
                   optional=True)


def goal_inventory_digest(tasks):
    """Preregister one ordered target inventory, including tasks without a valid target."""
    return _digest(list(zip(_task_keys(tasks), _goal_ids(tasks), strict=True)))


def _goals(rows, inventory_sha):
    ids = _goal_ids(rows)
    values = _column(rows, "absolute_goal_errors_m", lambda v: isinstance(v, list) and all(map(_number, v)),
                     optional=True)
    if any(len(names) != len(errors) for names, errors in zip(ids, values, strict=True)):
        raise ValueError("Absolute goal errors do not match the qualified targets")
    flattened = [error for errors in values for error in errors]
    if not flattened:
        raise MissingEvidence("No qualified absolute goal evidence; promotion remains blocked")
    if goal_inventory_digest(rows) != inventory_sha:
        raise ValueError("Qualified goal IDs changed from the preregistered inventory")
    return dict(goals=len(flattened), **_tail(flattened))


def _rollout(rows, steps):
    values = _column(rows, "rollout_guarded_ratios", lambda v: isinstance(v, list)
                     and len(v) == steps and all(map(_number, v)), optional=True)
    tails = [_tail(horizon) for horizon in zip(*values, strict=True)]
    return dict(horizons=tails, nonworsening=all(
        after <= before * (1. + RELATIVE_TOLERANCE)
        for sequence in values for before, after in zip([1., *sequence[:-1]], sequence, strict=True)))


def _physical(rows, limit):
    flags = _column(rows, "fp64_original_csr_admissible", lambda value: type(value) is bool, optional=True)
    closure = _column(rows, "max_original_fp64_closure_relative", optional=True)
    return dict(all_admissible=all(flags) and max(closure) < limit, max_closure=max(closure), limit=limit)


def _not_worse(candidate, incumbent, *keys):
    return all(candidate[key] <= incumbent[key] * (1. + RELATIVE_TOLERANCE) for key in keys)


def _check(candidate, incumbent, measure, judge):
    try:
        current, reference = measure(candidate), measure(incumbent)
        if judge(current, reference):
            return dict(status="PASS", candidate=current, incumbent=reference)
        return dict(status="FAIL", candidate=current, incumbent=reference, reason="Regression or fixed limit exceeded")
    except MissingEvidence as error:
        return dict(status="NOT_RUN", reason=str(error))
    except (ValueError, OverflowError) as error:
        return dict(status="FAIL", reason=str(error))


def _goal_check(candidate, incumbent, policy):
    if policy.goal_inventory_sha256 is None:
        return dict(status="NOT_RUN", reason="No preregistered qualified goals or absolute limit")
    return _check(candidate, incumbent, lambda rows: _goals(rows, policy.goal_inventory_sha256),
                  lambda c, i: c["max"] <= policy.absolute_goal_limit_m and _not_worse(c, i, "p95", "max"))


def _score(checks):
    parts = {}
    for family, key in (("raw", "median"), ("raw", "top_k_mean"), ("energy", "mean")):
        row = checks[family]
        if "candidate" not in row:
            return dict(status="NOT_RUN", reason="Score inputs are absent")
        current, reference = row["candidate"][key], row["incumbent"][key]
        scaled = 1. + (current - reference) / max(reference, RELATIVE_TOLERANCE)
        parts[f"{family}_{key}"] = scaled
    guarded = checks["guarded"]
    if "candidate" not in guarded:
        return dict(status="NOT_RUN", reason="Guarded gain score inputs are absent")
    parts["guarded_gain"] = 1. - (guarded["candidate"]["mean_gain"] - guarded["incumbent"]["mean_gain"])
    if not all(map(isfinite, parts.values())):
        return dict(status="FAIL", reason="Integrated score is nonfinite")
    score = _mean(list(parts.values()))
    status = "PASS" if score < 1. - RELATIVE_TOLERANCE else "FAIL"
    return dict(status=status, candidate=score, incumbent=1., components=parts)


def assess_promotion(policy, *, policy_sha256, candidate_sha256, candidate=None, incumbent=None):
    """Evaluate two authenticated independent receipts without changing any checkpoint.

    Residual and energy values are the original-operator relative norm errors.
    Goal errors are absolute magnitudes in metres. The rollout value at each
    step is the guarded residual norm divided by that task's fixed base norm.
    The FP64 certificate covers the original action and all rollout steps.
    """
    if policy.digest != policy_sha256:
        raise ValueError("R2 promotion policy changed after preregistration")
    if not _sha(candidate_sha256) or candidate_sha256 == policy.incumbent_sha256:
        raise ValueError("The candidate must pin distinct checkpoint bytes")

    result = dict(schema=SCHEMA, policy_sha256=policy_sha256, suite_sha256=policy.suite_sha256,
                  inventory_sha256=policy.inventory_sha256, candidate_sha256=candidate_sha256,
                  incumbent_sha256=policy.incumbent_sha256, top_k=policy.top_k, rollout_steps=policy.rollout_steps,
                  absolute_goal_limit_m=policy.absolute_goal_limit_m, goal_inventory_sha256=policy.goal_inventory_sha256)
    if candidate is None or incumbent is None:
        return dict(result, status="NOT_RUN", eligible=False, reason="Independent paired evidence unavailable")
    try:
        rows, anchors = _anchors(candidate, candidate_sha256, policy.suite_sha256)
        reference, reference_anchors = _anchors(incumbent, policy.incumbent_sha256, policy.suite_sha256)
        if anchors != reference_anchors or inventory_digest(rows) != policy.inventory_sha256:
            raise ValueError("Independent tasks or fixed original-operator anchors changed")
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        return dict(result, status="FAIL", eligible=False, reason=str(error))

    checks = {
        "raw": _check(rows, reference, lambda tasks: _raw(tasks, policy.top_k),
                      lambda c, i: _not_worse(c, i, "p95", "max", "top_k_mean")),
        "guarded": _check(rows, reference, _guarded, lambda c, i:
                          c["nonworsening"] and i["nonworsening"] and c["useful_count"] >= i["useful_count"]
                          and c["mean_gain"] >= i["mean_gain"] - RELATIVE_TOLERANCE),
        "energy": _check(rows, reference, _energy, lambda c, i: _not_worse(c, i, "mean", "p95", "max")),
        "goals": _goal_check(rows, reference, policy),
        "rollout": _check(rows, reference, lambda tasks: _rollout(tasks, policy.rollout_steps), lambda c, i:
                          c["nonworsening"] and i["nonworsening"] and all(
                              _not_worse(a, b, "p95", "max")
                              for a, b in zip(c["horizons"], i["horizons"], strict=True))),
        "physical_fp64": _check(rows, reference, lambda tasks: _physical(tasks, policy.strict_closure_limit),
                                lambda c, i: c["all_admissible"] and i["all_admissible"]),
    }
    checks["score"] = _score(checks)
    statuses = {check["status"] for check in checks.values()}
    status = "FAIL" if "FAIL" in statuses else "NOT_RUN" if "NOT_RUN" in statuses else "PASS"
    return dict(result, status=status, eligible=status == "PASS", tasks=len(rows), checks=checks)
