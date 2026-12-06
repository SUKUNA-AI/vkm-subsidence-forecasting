"""Causal driver for accepted native mechanics, independent of solver and observation backends."""

from dataclasses import asdict, dataclass
from enum import StrEnum
import json
from pathlib import Path
import re
from types import MappingProxyType
from typing import Mapping, Protocol

import numpy as np

from .checkpoint_generation import commit_generation, reopen_generation, resolve_generation
from .event_state_io import _native_payload, array_digest, load_native_fields, save_native_fields, signature
from .step_context import StepContext


_SCOPE = "AMHF_UNIFIED_FORECAST"
_DIGEST = re.compile(r"[a-f0-9]{64}\Z")


class ForecastMode(StrEnum):
    REFERENCE = "REFERENCE"
    REDUCED = "REDUCED"
    HYBRID = "HYBRID"
    DIAGNOSTIC = "DIAGNOSTIC"


class Transition(StrEnum):
    ORIGIN = "ORIGIN"
    INTERVAL = "INTERVAL"
    EVENT = "EVENT"
    TRANSFER = "TRANSFER"


def _sha(value):
    return isinstance(value, str) and _DIGEST.fullmatch(value) is not None


@dataclass(frozen=True)
class ForecastIdentity:
    trajectory_id: str
    world_id: str
    representation_sha256: str
    recipe_sha256: str
    calendar_sha256: str

    def __post_init__(self):
        if (not self.trajectory_id or not self.world_id or
                not all(_sha(value) for value in (self.representation_sha256,
                                                 self.recipe_sha256, self.calendar_sha256))):
            raise ValueError("The forecast requires an exact world, representation, recipe and calendar binding")


@dataclass(frozen=True)
class ForecastState:
    generation: str
    parent_generation: str | None
    manifest_sha256: str
    clock_s: int
    event_cursor: int
    identity: ForecastIdentity
    fields: Mapping[str, np.ndarray]
    budget: Mapping[str, float]
    admission: Mapping


@dataclass(frozen=True)
class StepRequest:
    end_s: int
    transition: Transition = Transition.INTERVAL
    event_id: str | None = None


@dataclass(frozen=True)
class NativeTrial:
    """The existing mechanical authority supplies the verdict and the full result."""

    identity: ForecastIdentity
    event_cursor: int
    fields: Mapping[str, np.ndarray]
    budget: Mapping[str, float]
    guards: Mapping
    actual_route: str
    phases: tuple[Mapping, ...] = ()
    learned_accepted: bool = False
    physical_accept: bool = True


class TrialRejected(RuntimeError):
    """The authoritative trial or its admitted fallback failed a named gate."""


class NativeExecutor(Protocol):
    def __call__(self, parent: ForecastState, request: StepRequest, mode: ForecastMode) -> NativeTrial: ...


def _hashes(fields):
    return {key: array_digest(value) for key, value in fields.items()}


def _budget(value):
    result = dict(value)
    if not result or any(not isinstance(key, str) or not key or isinstance(cost, bool)
                         or not np.isfinite(cost) or cost < 0 for key, cost in result.items()):
        raise ValueError("A finite nonnegative native numerical budget is required")
    return {key: float(cost) for key, cost in result.items()}


def _exact_second(value):
    return type(value) is int and 0 <= value <= np.iinfo(np.int64).max


def _read_receipt(generation):
    if generation.kind != "native" or generation.admission is None:
        raise ValueError("Use a hash-pinned native state as an explicit forecast origin")
    doc = json.loads(generation.admission.read_text(encoding="utf-8"))
    if doc.get("schema") != "vkm.amhf-native-admission/1" or doc.get("parent") != generation.parent:
        raise ValueError("Admission is not attached to its accepted mechanical parent")
    return doc


def _metadata(receipt):
    return dict(layout=receipt["layout"], clock_s=receipt["clock_s"],
                identity=signature(receipt), scope=_SCOPE)


def _load_state(generation, receipt):
    payload = load_native_fields(generation.payload, **_metadata(receipt))
    if _hashes(payload) != receipt["fields"]:
        raise ValueError("The accepted mechanical fields differ from the admission receipt")
    # Bytes-backed arrays also prevent callers from restoring the write flag.
    fields = {key: np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)
              for key, value in payload.items()}
    return ForecastState(generation.generation, generation.parent, generation.manifest_sha256,
                         receipt["clock_s"], receipt["event_cursor"], ForecastIdentity(**receipt["identity"]),
                         MappingProxyType(fields), MappingProxyType(_budget(receipt["budget"])),
                         MappingProxyType(receipt))


def _bound_parent(parent, generation):
    receipt = _read_receipt(generation)
    if (parent.clock_s != receipt["clock_s"] or parent.event_cursor != receipt["event_cursor"] or
            asdict(parent.identity) != receipt["identity"] or dict(parent.budget) != receipt["budget"] or
            _hashes(parent.fields) != receipt["fields"]):
        raise ValueError("The submitted parent differs from the accepted native fields")
    return _load_state(generation, receipt)


def native_pair(fields, *, begin_s, end_s, recipe_sha256, cursor, cohort_tags, operator_digest, substep):
    """Evaluate the one FULL/HALF1/HALF2 protocol on a bound native tangent family."""
    dt = end_s - begin_s
    if dt <= 0 or dt % 2:
        raise ValueError("A paired physical step needs an even positive duration in seconds")
    middle = begin_s + dt // 2
    phases, summaries = [], []

    def trial(phase, left, right, prior):
        context = StepContext(phase, left, right, recipe_sha256, operator_digest(right - left),
                              cursor, prior, cohort_tags)
        next_fields, summary = substep(context)
        phases.append({**context.provenance(), "cohort_tags": list(context.cohort_tags),
                       "parent_field_sha256": dict(context.field_sha256),
                       "result_field_sha256": _hashes(next_fields)})
        summaries.append(summary)
        return next_fields

    full = trial("FULL", begin_s, end_s, fields)
    half = trial("HALF1", begin_s, middle, fields)
    fine = trial("HALF2", middle, end_s, half)
    return full, fine, tuple(summaries), tuple(phases)


class ForecastRuntime:
    """One detached generation store, with the original native payload and atomic pointer."""

    def __init__(self, root, *, trajectory_id):
        self.root = Path(root)
        if not trajectory_id:
            raise ValueError("A forecast trajectory ID is required")
        self.trajectory_id = trajectory_id

    def _lineage(self):
        generation = resolve_generation(self.root)
        if generation is None:
            return []
        receipt = _read_receipt(generation)
        if receipt["identity"]["trajectory_id"] != self.trajectory_id:
            raise ValueError("Forecast state belongs to a different trajectory")
        current = generation
        node = receipt
        lineage = [(current, node)]
        while current.parent is not None:
            current = reopen_generation(self.root, current.parent, node["parent_manifest_sha256"])
            prior = _read_receipt(current)
            identity = node["identity"]
            if (prior["identity"]["trajectory_id"] != self.trajectory_id or
                    any(identity[key] != prior["identity"][key] for key in ("trajectory_id", "world_id", "calendar_sha256"))
                    or not _check_edge(prior, node)):
                raise ValueError("Invalid native forecast causal chain")
            if node["transition"] == Transition.INTERVAL:
                _check_phases(prior, node)
            node = prior
            lineage.append((current, node))
        if node["transition"] != Transition.ORIGIN or not _sha(node.get("source_sha256")):
            raise ValueError("Forecast chain has no pinned origin")
        return lineage

    def current(self):
        lineage = self._lineage()
        return _load_state(*lineage[0]) if lineage else None

    def accepted_states(self):
        """Stream validated generations in causal order without retaining native arrays."""
        for generation, receipt in reversed(self._lineage()):
            yield _load_state(generation, receipt)

    def _commit(self, fields, receipt, on_phase):
        meta = _metadata(receipt)
        generation = commit_generation(
            self.root, expected_parent=receipt["parent"], kind="native", admission=receipt,
            write_payload=lambda path, _: save_native_fields(path, fields, **meta),
            validate_payload=lambda path: load_native_fields(path, **meta), on_phase=on_phase,
        )
        return _load_state(generation, receipt)

    def initialize(self, fields, *, identity, clock_s, event_cursor, source_sha256, budget, on_phase=None):
        if (identity.trajectory_id != self.trajectory_id or not _sha(source_sha256) or
                not _exact_second(clock_s) or not _exact_second(event_cursor)):
            raise ValueError("Initial state must name an exact accepted source and physical clock")
        return self._commit(fields, self._receipt(fields, identity, clock_s, event_cursor, budget,
                                                 Transition.ORIGIN, source_sha256=source_sha256), on_phase)

    @staticmethod
    def _receipt(fields, identity, clock_s, cursor, budget, transition, parent=None, **details):
        layout = {key: list(np.shape(value)) for key, value in fields.items()}
        verified = _native_payload(fields, layout)
        if not {"U", "Q", "D"} <= set(verified):
            raise ValueError("Native forecast loses displacement, heredity or scaling")
        u, q, d = (verified[key] for key in ("U", "Q", "D"))
        if u.ndim != 1 or not (u.shape == q.shape == d.shape) or not np.all(d > 0):
            raise ValueError("Invalid native displacement, memory or scaling")
        if not (_exact_second(clock_s) and _exact_second(cursor)):
            raise ValueError("Native clock and event cursor require exact integer values")
        return dict(schema="vkm.amhf-native-admission/1", identity=asdict(identity), clock_s=clock_s,
                    event_cursor=cursor, transition=str(transition), fields=_hashes(verified), layout=layout,
                    budget=_budget(budget), parent=None if parent is None else parent.generation,
                    parent_manifest_sha256=None if parent is None else parent.manifest_sha256, **details)

    def advance(self, parent, request, mode, executor: NativeExecutor, *, calendar_boundary_s=None, on_phase=None):
        """Validate one original trial and commit only the admitted, causal endpoint."""
        mode = ForecastMode(mode)
        if mode == ForecastMode.DIAGNOSTIC:
            raise ValueError("Diagnostic results cannot advance the accepted forecast")
        if parent.identity.trajectory_id != self.trajectory_id:
            raise ValueError("The forecast parent is from a different trajectory")
        selected = resolve_generation(self.root)
        if not selected or (selected.generation, selected.manifest_sha256) != (parent.generation, parent.manifest_sha256):
            raise ValueError("Stale forecast parent")
        parent = _bound_parent(parent, selected)
        _check_request(parent, request, calendar_boundary_s)
        trial = executor(parent, request, mode)
        if trial.physical_accept is not True or trial.guards.get("status") != "PASS":
            raise TrialRejected(str(trial.guards.get("reason") or trial.guards.get("errors") or
                                    "The original physical admission did not pass"))
        if trial.learned_accepted and (mode != ForecastMode.HYBRID or trial.actual_route not in
                                       {"RAW_ACCEPTED", "SCALED_COMPLEMENT", "WARM_ITERATIVE"}):
            raise ValueError("An exact or cold fallback cannot be recorded as accepted learned work")
        if any(getattr(trial.identity, key) != getattr(parent.identity, key)
               for key in ("trajectory_id", "world_id", "calendar_sha256")):
            raise ValueError("A forecast transition cannot import another physical history")
        receipt = self._receipt(
            trial.fields, trial.identity, request.end_s, trial.event_cursor, trial.budget,
            request.transition, parent, event_id=request.event_id, mode=str(mode),
            actual_route=trial.actual_route, learned_accepted=trial.learned_accepted,
            original_guards=dict(trial.guards), phases=[dict(phase) for phase in trial.phases],
        )
        if not _check_edge(parent.admission, receipt):
            raise ValueError("Original trial is incompatible with its parent and transition")
        if request.transition == Transition.INTERVAL:
            _check_phases(parent.admission, receipt)
        return self._commit(trial.fields, receipt, on_phase)


@dataclass(frozen=True)
class ForecastEpochRef:
    generation: str
    parent_generation: str
    manifest_sha256: str
    clock_s: int
    event_cursor: int
    transition: str
    actual_route: str


@dataclass(frozen=True)
class ForecastRun:
    requested_clock_s: int
    target_event_side: str
    frontier: ForecastState
    accepted_steps: tuple[ForecastEpochRef, ...]
    stop_reason: str | None
    attempts: tuple[dict, ...]


def run_forecast(runtime, executor, *, target_s, step_s, mode, next_event, observer=None,
                 target_event_side="POST", smaller_step=None):
    """Follow exact events, and apply an event coinciding with the horizon by default."""
    state = runtime.current()
    if (state is None or not _exact_second(target_s) or target_s < state.clock_s or
            not _exact_second(step_s) or step_s <= 0 or step_s % 2):
        raise ValueError("A forecast requires a restored origin and a valid target and paired duration")
    mode = ForecastMode(mode)
    if mode == ForecastMode.DIAGNOSTIC:
        raise ValueError("Use readback for diagnostic results")
    if target_event_side not in ("PRE", "POST"):
        raise ValueError("At an event horizon specify PRE or POST")
    accepted, attempted = [], []
    reason = None
    active_step = step_s
    if observer is not None:
        observer(state)
    while True:
        event = next_event(state)
        if event is not None and (not _exact_second(event[0]) or event[0] < state.clock_s or not event[1]):
            raise ValueError("The scheduled event is incompatible with the current cursor")
        boundary = event[0] if event else None
        if state.clock_s == target_s and (target_event_side == "PRE" or boundary != target_s):
            break
        end = min(target_s, state.clock_s + active_step, boundary if event else target_s)
        if event and boundary == state.clock_s:
            request = StepRequest(end, Transition.EVENT, event[1])
        elif (end - state.clock_s) % 2:
            reason = "The exact endpoint is outside the paired integer-second grid"
            break
        else:
            request = StepRequest(end)
        routes = (mode,) if mode == ForecastMode.REFERENCE else (mode, ForecastMode.REFERENCE)
        for route in routes:
            attempt = dict(parent=state.generation, end_s=end, transition=str(request.transition), mode=str(route))
            attempted.append(attempt)
            try:
                successor = runtime.advance(state, request, route, executor, calendar_boundary_s=boundary)
            except TrialRejected as error:
                reason = attempt["hold"] = str(error)
            else:
                reason = None
                active_step = step_s
                attempt["accepted"] = successor.generation
                state = successor
                accepted.append(ForecastEpochRef(
                    state.generation, state.parent_generation, state.manifest_sha256, state.clock_s,
                    state.event_cursor, state.admission["transition"], state.admission["actual_route"]))
                if observer is not None:
                    observer(state)
                break
        if reason is not None:
            if smaller_step is None or request.transition != Transition.INTERVAL:
                break
            reduced = smaller_step(state, request, reason)
            if reduced is None:
                break
            if not _exact_second(reduced) or reduced % 2 or not 0 < reduced < end - state.clock_s:
                raise ValueError("A qualified retry must strictly reduce the failed paired duration")
            active_step = reduced
    return ForecastRun(target_s, target_event_side, state, tuple(accepted), reason, tuple(attempted))


def _check_request(parent, request, boundary):
    if not _exact_second(request.end_s) or request.transition not in (
            Transition.INTERVAL, Transition.EVENT, Transition.TRANSFER):
        raise ValueError("Invalid forecast transition")
    dt = request.end_s - parent.clock_s
    if request.transition == Transition.INTERVAL:
        if dt <= 0 or dt % 2 or request.event_id is not None or (
                boundary is not None and (not _exact_second(boundary) or request.end_s > boundary)):
            raise ValueError("The paired step must stop at or before the next physical event")
    elif dt != 0 or (request.transition == Transition.EVENT and
                     (not request.event_id or boundary != request.end_s)) or (
                         request.transition == Transition.TRANSFER and request.event_id is not None):
        raise ValueError("Event application and representation transfer require separate zero-time admission")


def _check_edge(prior, current):
    transition = current["transition"]
    advance = current["clock_s"] - prior["clock_s"]
    cursor = current["event_cursor"] - prior["event_cursor"]
    if (not _exact_second(current["clock_s"]) or not _exact_second(current["event_cursor"]) or
            current["original_guards"].get("status") != "PASS" or
            set(prior["budget"]) != set(current["budget"]) or
            any(current["budget"][key] < value for key, value in prior["budget"].items())):
        return False
    if transition == Transition.INTERVAL:
        return (advance > 0 and advance % 2 == 0 and cursor == 0 and
                current["identity"] == prior["identity"] and current["layout"] == prior["layout"])
    if transition == Transition.EVENT:
        old, new = prior["layout"], current["layout"]
        changes = {key: {"before": old.get(key), "after": new.get(key)}
                   for key in old.keys() | new.keys() if old.get(key) != new.get(key)}
        return (advance == 0 and cursor == 1 and bool(current.get("event_id")) and
                changes == current["original_guards"].get("event_layout_changes", {}))
    return (transition == Transition.TRANSFER and advance == 0 and cursor == 0 and
            prior["identity"]["representation_sha256"] != current["identity"]["representation_sha256"] and
            set(prior["layout"]) <= set(current["layout"]) and
            current["original_guards"].get("memory_transfer") == "PASS")


def _check_phases(parent, receipt):
    phases = receipt["phases"]
    first, end = parent["clock_s"], receipt["clock_s"]
    mid = first + (end - first) // 2
    expected = (("FULL", first, end), ("HALF1", first, mid), ("HALF2", mid, end))
    actual = tuple((row["phase"], row["begin_s"], row["end_s"]) for row in phases)
    if actual != expected:
        raise ValueError("Missing or out-of-order native FULL/HALF1/HALF2 receipts")
    keys = parent["layout"].keys()
    cohorts = phases[0].get("cohort_tags")
    if (not isinstance(cohorts, list) or not all(isinstance(tag, str) and tag for tag in cohorts)
            or len(cohorts) != len(set(cohorts))):
        raise ValueError("Invalid native cohort binding")
    for row in phases:
        fields = row["parent_field_sha256"]
        result = row["result_field_sha256"]
        if (row["cohort_tags"] != cohorts or row["dt_s"] != row["end_s"] - row["begin_s"] or
                not _exact_second(row["dt_s"]) or not _exact_second(row["event_cursor"]) or
                fields.keys() != keys or result.keys() != keys or
                not all(_sha(value) for value in (*fields.values(), *result.values())) or
                row["parent_sha256"] != signature(dict(
                    recipe=row["recipe_sha256"], clock_s=row["begin_s"], event_cursor=row["event_cursor"],
                    cohorts=cohorts, fields=fields,
                ))):
            raise ValueError("Invalid native substep context or incomplete mechanical fields")
    full, half, fine = phases
    if (any(row.get("recipe_sha256") != parent["identity"]["recipe_sha256"] or
            row.get("event_cursor") != parent["event_cursor"] or not _sha(row.get("operator_sha256"))
            for row in phases) or full["parent_field_sha256"] != parent["fields"] or
            half["parent_field_sha256"] != full["parent_field_sha256"] or
            fine["parent_field_sha256"] != half["result_field_sha256"] or
            fine["result_field_sha256"] != receipt["fields"]):
        raise ValueError("Substep lineage must include all fields of the actual HALF1 state")
