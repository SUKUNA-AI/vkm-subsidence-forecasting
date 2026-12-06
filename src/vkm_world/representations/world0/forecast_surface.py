"""Accepted-state surface observations on explicitly bound physical supports."""

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy import sparse

from .event_state_io import array_digest, signature


Transition = Literal["ORIGIN", "INTERVAL", "EVENT", "TRANSFER"]


def _immutable(value):
    a = np.ascontiguousarray(value)
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


def _boolean_array(value, shape):
    if value is None:
        return None
    result = np.asarray(value)
    if result.dtype != np.bool_ or result.shape != shape:
        raise ValueError("Surface masks require explicit boolean entries on the exact row support")
    return _immutable(result)


@dataclass(frozen=True, init=False, eq=False)
class SurfaceSupport:
    """Positive-up trace of raw native displacements at fixed physical locations."""

    ids: tuple[str, ...]
    xy_m: np.ndarray
    frame_id: str
    datum_id: str
    _vertical_operator: sparse.csr_matrix = field(repr=False)
    mask: np.ndarray | None = None
    boundary: np.ndarray | None = None
    triangles: np.ndarray | None = None
    constant_mode: np.ndarray | None = None
    location_digest: str = field(init=False)
    operator_digest: str = field(init=False)
    trace_digest: str = field(init=False)
    geometry_digest: str = field(init=False)

    def __init__(self, ids, xy_m, frame_id, datum_id, vertical_operator,
                 mask=None, boundary=None, triangles=None, constant_mode=None):
        ids = tuple(ids)
        xy = np.asarray(xy_m, dtype=np.float64)
        if (not ids or any(not isinstance(key, str) or not key.strip() for key in ids)
                or len(ids) != len(set(ids)) or xy.shape != (len(ids), 2)
                or not np.isfinite(xy).all()):
            raise ValueError("Surface needs unique row IDs and finite physical XY coordinates")
        for value in (frame_id, datum_id):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("Surface frame and datum status must be explicit")
        if frame_id == "UNKNOWN":
            raise ValueError("A declared model coordinate frame is required")
        operator = sparse.csr_matrix(vertical_operator, dtype=np.float64, copy=True)
        operator.check_format(full_check=True)
        operator.sum_duplicates()
        operator.sort_indices()
        operator.eliminate_zeros()
        if operator.shape[0] != len(ids) or not operator.shape[1] or not np.isfinite(operator.data).all():
            raise ValueError("Vertical trace and native support do not agree")
        mask = _boolean_array(mask, (len(ids),))
        if mask is None:
            mask = _immutable(np.ones(len(ids), dtype=bool))
        boundary = _boolean_array(boundary, (len(ids),))
        if triangles is not None:
            triangles = np.asarray(triangles)
            if (triangles.ndim != 2 or triangles.shape[1] != 3 or triangles.dtype.kind not in "iu"
                    or np.any(triangles < 0) or np.any(triangles >= len(ids))
                    or np.any(np.diff(np.sort(triangles, axis=1), axis=1) == 0)):
                raise ValueError("Surface connectivity must use three distinct available row indices")
            triangles = _immutable(triangles)
            if boundary is None:
                edges = np.vstack((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]))
                edges, degree = np.unique(np.sort(edges, axis=1), return_counts=True, axis=0)
                if not len(edges) or np.any(degree > 2):
                    raise ValueError("Surface trace must have one or two incident faces per edge")
                boundary = np.zeros(len(ids), dtype=bool)
                boundary[edges[degree == 1]] = True
                boundary = _immutable(boundary)
        # Reproduce constant motions on covered rows. Signed hierarchical weights
        # are permitted where their complete physical trace has this property.
        mode = constant_mode
        if mode is None:
            constant_trace = np.asarray(operator.sum(axis=1)).ravel()
        else:
            mode = _immutable(np.asarray(mode, dtype=np.float64))
            if mode.shape != (operator.shape[1],) or not np.isfinite(mode).all():
                raise ValueError("Constant mode must be finite on the native displacement")
            constant_trace = operator @ mode
        if not np.allclose(constant_trace[mask], 1., rtol=0., atol=1e-12):
            raise ValueError("Covered vertical rows must preserve constant displacement")
        operator.data = _immutable(operator.data)
        operator.indices = _immutable(operator.indices)
        operator.indptr = _immutable(operator.indptr)
        for name, value in (("ids", ids), ("xy_m", _immutable(xy)), ("frame_id", frame_id),
                            ("datum_id", datum_id), ("mask", mask),
                            ("boundary", boundary), ("triangles", triangles),
                            ("constant_mode", mode), ("_vertical_operator", operator)):
            object.__setattr__(self, name, value)
        object.__setattr__(self, "location_digest",
                           signature(dict(ids=ids, xy=array_digest(xy), frame=frame_id, datum=datum_id)))
        trace_digest = signature([array_digest(x) for x in (operator.indptr, operator.indices, operator.data)])
        object.__setattr__(self, "trace_digest", trace_digest)
        object.__setattr__(self, "operator_digest", signature(dict(shape=operator.shape, trace=trace_digest)))
        object.__setattr__(self, "geometry_digest",
                           signature(dict(location=self.location_digest,
                                          triangles=None if triangles is None else array_digest(triangles),
                                          boundary=None if boundary is None else array_digest(boundary))))

    @property
    def vertical_operator(self):
        """Return a free copy for downstream assembly, preserving the bound operator."""
        return self._vertical_operator.copy()

    def settlement(self, raw_displacement_m):
        u = np.asarray(raw_displacement_m)
        if (u.dtype != np.float64 or u.shape != (self._vertical_operator.shape[1],)
                or not np.isfinite(u).all()):
            raise ValueError("Surface trace requires finite FP64 raw displacements in metres")
        result = -np.asarray(self._vertical_operator @ u)
        if not np.isfinite(result[self.mask]).all():
            raise ValueError("Nonfinite settlement on active support")
        return _immutable(np.where(self.mask, result, np.nan))

    def pullback(self, force):
        """Pull a settlement conjugate covector back to native U."""
        f = np.asarray(force, dtype=np.float64)
        if f.shape != self.mask.shape or not np.isfinite(f[self.mask]).all():
            raise ValueError("Incompatible active surface covector")
        return -np.asarray(self._vertical_operator.T @ np.where(self.mask, f, 0.))

    @classmethod
    def from_raw_nodes(cls, ids, xy_m, frame_id, datum_id, vertical_raw_dofs, raw_size, **kwargs):
        """Bind existing vertical native node addresses without a projection."""
        ids = tuple(ids)
        indices = np.asarray(vertical_raw_dofs)
        if (indices.shape != (len(ids),) or indices.dtype.kind not in "iu"
                or type(raw_size) is not int or raw_size < 1
                or np.any(indices < 0) or np.any(indices >= raw_size)):
            raise ValueError("Raw node addresses must point to the existing native displacement")
        operator = sparse.csr_matrix((np.ones(len(ids)), (np.arange(len(ids)), indices)),
                                     shape=(len(ids), raw_size))
        return cls(ids, xy_m, frame_id, datum_id, operator, **kwargs)


def bind_c1_surfaces(*, xy_m, triangles, frame_id, vertical_raw_dofs, raw_size,
                     station_ids, station_xy_m, station_weights, datum_id="UNKNOWN"):
    """Bind the unrefined C1 nodal field and station trace to one native layout."""
    nodes = np.asarray(xy_m)
    triangles = np.asarray(triangles)
    station_ids = tuple(station_ids)
    trace = sparse.coo_matrix(station_weights, dtype=np.float64)
    if trace.shape != (len(station_ids), len(nodes)):
        raise ValueError("The station weights must address the exact C1 nodal support")
    field = SurfaceSupport.from_raw_nodes((f"C1:{i}" for i in range(len(nodes))), nodes,
                                          frame_id, datum_id, vertical_raw_dofs, raw_size,
                                          triangles=triangles)
    stations_xy = np.asarray(station_xy_m)
    tolerance_m = 32 * np.finfo(np.float64).eps * np.max(np.abs(nodes), initial=1.)
    if (stations_xy.shape != (len(station_ids), 2)
            or not np.allclose(trace @ nodes, stations_xy, atol=tolerance_m, rtol=0.)):
        raise ValueError("Station support must reproduce its declared C1 location")
    operator = sparse.csr_matrix((trace.data, (trace.row, np.asarray(vertical_raw_dofs)[trace.col])),
                                 shape=(len(station_ids), raw_size))
    profile = SurfaceSupport(station_ids, station_xy_m, frame_id, datum_id, operator)
    return field, profile


@dataclass(frozen=True)
class SurfaceEpoch:
    support: SurfaceSupport
    trajectory_id: str
    representation_id: str
    generation: str
    parent_generation: str | None
    clock_s: int
    transition: Transition
    model_settlement_m: np.ndarray
    scope: str
    raw_displacement_m: np.ndarray = field(repr=False, compare=False)


def observe_accepted(support, raw_displacement_m, *, trajectory_id, representation_id, generation,
                     parent_generation, clock_s, transition, accepted, scope="MODEL_ONLY"):
    """Project a physically accepted generation. Admission is asserted by its caller."""
    if accepted is not True:
        raise ValueError("Only accepted native states can emit a forecast surface")
    if any(not isinstance(x, str) or not x.strip()
           for x in (trajectory_id, representation_id, generation, scope)):
        raise ValueError("A forecast output requires exact provenance")
    if type(clock_s) is not int or not 0 <= clock_s <= np.iinfo(np.int64).max:
        raise ValueError("A forecast clock must be an exact nonnegative int64 second")
    if transition not in ("ORIGIN", "INTERVAL", "EVENT", "TRANSFER"):
        raise ValueError("Unknown physical transition")
    if transition == "ORIGIN":
        if parent_generation is not None:
            raise ValueError("Start a separate surface series at its own origin")
    elif not isinstance(parent_generation, str) or not parent_generation or parent_generation == generation:
        raise ValueError("A forecast continuation requires a distinct accepted parent")
    settlement = support.settlement(raw_displacement_m)
    return SurfaceEpoch(support, trajectory_id, representation_id, generation, parent_generation,
                        clock_s, transition, settlement, scope, _immutable(raw_displacement_m))


def _finite_list(values):
    return [float(v) if np.isfinite(v) else None for v in values]


def _maxima(values, support, tolerance):
    index = np.flatnonzero(np.isfinite(values))
    if not len(index):
        return None
    maximum = float(np.max(values[index]))
    ties = index[maximum - values[index] <= tolerance]
    return dict(value_m=maximum, support_ids=[support.ids[i] for i in ties],
                boundary=[None if support.boundary is None else bool(support.boundary[i]) for i in ties],
                tie_tolerance_m=tolerance)


def _validate_pair(previous, current):
    if (current.transition == "ORIGIN" or current.parent_generation != previous.generation
            or current.trajectory_id != previous.trajectory_id or current.scope != previous.scope
            or current.support.location_digest != previous.support.location_digest):
        raise ValueError("Forecast epochs must belong to one causal branch on common physical locations")
    dt = current.clock_s - previous.clock_s
    if (current.transition == "INTERVAL" and dt <= 0) or (current.transition != "INTERVAL" and dt != 0):
        raise ValueError("Interval times must advance; representation transfers and event jumps are instantaneous")
    changed = (current.representation_id != previous.representation_id
               or current.support.operator_digest != previous.support.operator_digest)
    if changed and current.transition == "INTERVAL":
        raise ValueError("Changes to mechanical representation must be recorded before the next interval")
    return dt


def _difference(current, previous):
    support = current.support
    if support.trace_digest == previous.support.trace_digest:
        # Project the small native increment in FP64 before subtracting interpolated values.
        operator = support._vertical_operator
        if operator.shape[1] > previous.support._vertical_operator.shape[1]:
            operator = previous.support._vertical_operator
        width = operator.shape[1]
        delta = -np.asarray(operator @ (current.raw_displacement_m[:width] - previous.raw_displacement_m[:width]))
        return np.where(support.mask & previous.support.mask, delta, np.nan)
    return current.model_settlement_m - previous.model_settlement_m


def surface_series(epochs, *, requested_clock_s, stop_reason=None, tie_tolerance_m=0.):
    """Report only available accepted epochs, preserving jumps and transfer offsets."""
    epochs = tuple(epochs)
    if not epochs or epochs[0].transition != "ORIGIN":
        raise ValueError("A surface series must begin at its own accepted origin")
    if (type(requested_clock_s) is not int or not 0 <= requested_clock_s <= np.iinfo(np.int64).max
            or requested_clock_s < epochs[-1].clock_s or not np.isfinite(tie_tolerance_m)
            or tie_tolerance_m < 0):
        raise ValueError("Invalid requested forecast horizon or maximum tolerance")
    if stop_reason is not None and (not isinstance(stop_reason, str) or not stop_reason.strip()):
        raise ValueError("A forecast stop reason must be nonempty text")
    if requested_clock_s > epochs[-1].clock_s and stop_reason is None:
        raise ValueError("An unmet horizon requires its actual reason")
    origin = epochs[0]
    size = len(origin.support.ids)
    centering_mask = np.logical_and.reduce([epoch.support.mask for epoch in epochs])
    zero = np.zeros(size)
    physical = np.where(origin.support.mask, 0., np.nan)
    rows = []
    geometries = {}
    seen = set()
    previous = None
    for current in epochs:
        if current.generation in seen:
            raise ValueError("Repeated generation in a causal surface series")
        seen.add(current.generation)
        geometry = current.support.geometry_digest
        if geometry not in geometries:
            support = current.support
            geometries[geometry] = dict(triangles=None if support.triangles is None else support.triangles.tolist(),
                                        boundary_mask=None if support.boundary is None else support.boundary.tolist())
        down = current.model_settlement_m
        rate = jump = transfer = None
        dt = 0
        increment = np.where(current.support.mask, zero, np.nan)
        if previous is not None:
            dt = _validate_pair(previous, current)
            increment = _difference(current, previous)
            if current.transition == "INTERVAL":
                rate = _finite_list(increment / dt)
                physical = physical + increment
            elif current.transition == "EVENT":
                jump = _finite_list(increment)
                physical = physical + increment
            else:
                transfer = _finite_list(increment)
                physical = np.where(np.isfinite(increment), physical, np.nan)
        relative = _difference(current, origin)
        mean = float(np.mean(relative[centering_mask])) if centering_mask.any() else None
        centered = np.where(centering_mask, relative - mean, np.nan) if mean is not None else np.full(size, np.nan)
        rows.append(dict(
            generation=current.generation, parent_generation=current.parent_generation,
            representation_id=current.representation_id, operator_digest=current.support.operator_digest,
            geometry_digest=geometry,
            clock_s=current.clock_s, dt_s=dt, transition=current.transition,
            coverage_mask=current.support.mask.tolist(), model_settlement_m=_finite_list(down),
            relative_to_origin_m=_finite_list(relative), relative_mean_m=mean,
            centered_relative_m=_finite_list(centered), physical_change_from_origin_m=_finite_list(physical),
            interval_rate_m_per_s=rate, instantaneous_event_jump_m=jump,
            numerical_transfer_offset_m=transfer,
            max_physical_change=_maxima(physical, current.support, tie_tolerance_m),
        ))
        previous = current
    support = origin.support
    return dict(trajectory_id=origin.trajectory_id, scope=origin.scope, quantity="MODEL_SETTLEMENT_POSITIVE_DOWN",
                units="m", time_units="s", frame_id=support.frame_id, observation_datum=support.datum_id,
                support_digest=support.location_digest, support_ids=list(support.ids),
                boundary_mask=None if support.boundary is None else support.boundary.tolist(),
                triangles=None if support.triangles is None else support.triangles.tolist(),
                geometries=geometries,
                centering_mask=centering_mask.tolist(),
                support_xy_m=support.xy_m.tolist(), requested_clock_s=requested_clock_s,
                achieved_clock_s=epochs[-1].clock_s, stop_reason=stop_reason, epochs=rows)
