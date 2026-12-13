"""Advisory ordering only. Native state is read and advanced solely by ForecastRuntime."""
from dataclasses import dataclass
from hashlib import sha256
from math import ceil, isfinite
import re
from typing import Iterable, Mapping

from ..representations.world0.forecast_runtime import (
    ForecastIdentity, ForecastMode, ForecastRuntime, run_forecast,
)


def _number(x):
    return type(x) in (float, int) and isfinite(x)


@dataclass(frozen=True)
class Request:
    """One named program, exact native parent and observation horizon. Weight is optional."""
    identity: ForecastIdentity
    parent_manifest_sha256: str
    origin_s: int
    target_s: int
    side: str
    weight: float | None = None

    def __post_init__(self):
        if not isinstance(self.identity, ForecastIdentity) or not re.fullmatch(
                r"[0-9a-f]{64}", self.parent_manifest_sha256):
            raise ValueError("Invalid native binding")
        if (type(self.origin_s) is not int or type(self.target_s) is not int
                or not 0 <= self.origin_s < self.target_s < 2**63 or (self.target_s - self.origin_s) % 2
                or self.side not in ("PRE", "POST")):
            raise ValueError("Expected a future paired horizon and exact event side")
        if self.weight is not None and (not _number(self.weight) or self.weight < 0):
            raise ValueError("Invalid scenario weight")

    @classmethod
    def from_state(cls, state, *, target_s, side, weight=None):
        return cls(state.identity, state.manifest_sha256, state.clock_s, target_s, side, weight)


@dataclass(frozen=True)
class Estimate:
    """Optional external estimate for the exact request. No estimator is registered here."""
    peak_mm: float
    radius_mm: float
    in_domain: bool | None


@dataclass(frozen=True)
class ResearchPolicy:
    """Conditional research cutoffs, never safety standards."""
    critical_mm: float
    uncertain_mm: float
    control_fraction: float
    seed: int

    def __post_init__(self):
        if (not all(_number(x) and x > 0 for x in
                    (self.critical_mm, self.uncertain_mm, self.control_fraction))
                or self.control_fraction > 1 or type(self.seed) is not int):
            raise ValueError("Invalid research policy")


@dataclass(frozen=True)
class Entry:
    request: Request
    reason: str
    upper_mm: float | None
    estimate: Estimate | None


@dataclass(frozen=True)
class Queue:
    required: tuple[Entry, ...]
    additional: tuple[Entry, ...]
    deferred: tuple[Entry, ...]
    over_budget: int


def _classify(job, estimate, policy):
    if policy is None or estimate is None:
        return Entry(job, "DIRECT", None, None)
    if estimate.in_domain is not True:
        return Entry(job, "OUTSIDE_OR_UNKNOWN", None, None)
    if (not _number(estimate.peak_mm) or not _number(estimate.radius_mm)
            or estimate.radius_mm < 0 or not isfinite(estimate.peak_mm + estimate.radius_mm)):
        return Entry(job, "UNUSABLE", None, None)
    upper = estimate.peak_mm + estimate.radius_mm
    reason = ("CRITICAL" if upper >= policy.critical_mm else
              "UNCERTAIN" if estimate.radius_mm >= policy.uncertain_mm else "RANKED")
    return Entry(job, reason, upper, estimate)


def plan(requests: Iterable[Request], *, budget: int | None = None,
         estimates: Mapping[Request, Estimate] | None = None,
         policy: ResearchPolicy | None = None) -> Queue:
    """A budget is a target, never a veto. Without a model every job is mandatory."""
    jobs = tuple(requests)
    if budget is not None and (type(budget) is not int or budget < 0):
        raise ValueError("Invalid budget")
    # P11 has two recipes with the same trajectory label in distinct stores.
    if len({j.parent_manifest_sha256 for j in jobs}) != len(jobs):
        raise ValueError("One request per detached native parent")
    estimates = {} if estimates is None else estimates
    if set(estimates).difference(jobs):
        raise ValueError("Estimate does not belong to this set of native requests")
    entries = [_classify(j, estimates.get(j), policy) for j in jobs]

    def rank(entry):
        upper = entry.upper_mm
        return (float("-inf") if upper is None else -upper, entry.request.parent_manifest_sha256)

    required = sorted((e for e in entries if e.reason != "RANKED"), key=rank)
    pool = [e for e in entries if e.reason == "RANKED"]
    if pool:
        # Draw before sorting by estimated severity. Independent of input order and outcomes.
        pool.sort(key=lambda e: sha256(
            f"{policy.seed}:{e.request.parent_manifest_sha256}".encode()).digest())
        count = ceil(len(pool) * policy.control_fraction)
        required.extend(Entry(e.request, "CONTROL", e.upper_mm, e.estimate) for e in pool[:count])
        pool = sorted(pool[count:], key=rank)
    available = (len(jobs) if budget is None else budget) - len(required)
    cut = max(0, available)
    return Queue(tuple(required), tuple(pool[:cut]), tuple(pool[cut:]), max(0, -available))


def run_reference(job: Request, runtime: ForecastRuntime, executor, *, step_s, next_event):
    """Explicit direct path. The caller owns a dedicated trajectory and its normal write lock."""
    first = True

    def check_origin(state):
        nonlocal first
        if first and (state.identity, state.manifest_sha256, state.clock_s) != (
                job.identity, job.parent_manifest_sha256, job.origin_s):
            raise ValueError("Native parent changed or belongs to another scenario")
        first = False

    return run_forecast(runtime, executor, target_s=job.target_s, step_s=step_s,
                        mode=ForecastMode.REFERENCE, next_event=next_event, target_event_side=job.side,
                        observer=check_origin)
