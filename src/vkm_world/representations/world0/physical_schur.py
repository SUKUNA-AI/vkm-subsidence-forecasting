"""Original-operator Schur actions, affine sources and port-work accounting."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import re

import numpy as np
from scipy import sparse
from scipy.linalg import cho_solve

from .physical_ports import PackedPhysicalPorts, PortBoundary, PortField
from .scoped_ports import PhysicalPorts


def _fp64(value, width, name):
    v = np.asarray(value)
    if (v.dtype != np.float64 or v.ndim not in (1, 2) or v.shape[0] != width
            or not np.isfinite(v).all()):
        raise ValueError(f"{name} must be finite FP64 on the declared coordinate carrier")
    return v


def _canonical_operator(matrix):
    a = sparse.csr_matrix(matrix, copy=True)
    a.sum_duplicates()
    a.eliminate_zeros()
    a.sort_indices()
    if a.dtype != np.float64 or not np.isfinite(a.data).all() or a.shape[0] != a.shape[1]:
        raise ValueError("A finite square FP64 original operator is required")
    return a


def operator_digest(matrix):
    a = _canonical_operator(matrix)
    return _digest(a)


def _digest(a):
    digest = hashlib.sha256()
    for value, dtype in ((a.shape, "<i8"), (a.indptr, "<i8"), (a.indices, "<i8"), (a.data, "<f8")):
        digest.update(np.asarray(value, dtype=dtype).tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class SchurIdentity:
    matrix_sha256: str
    support_id: str
    dt_s: float
    scaling_id: str
    law_id: str
    topology_id: str
    constraint_id: str
    basis_id: str
    precision: str = "FP64"

    def __post_init__(self):
        if (not re.fullmatch(r"[a-f0-9]{64}", self.matrix_sha256)
                or not np.isfinite(self.dt_s) or self.dt_s < 0 or self.precision != "FP64"
                or any(not isinstance(value, str) or not value.strip() for value in (
                    self.support_id, self.scaling_id, self.law_id,
                    self.topology_id, self.constraint_id, self.basis_id))):
            raise ValueError("A Schur cache needs exact matrix, scope, law, time and FP64 representation identity")


@dataclass(frozen=True)
class AffineSchurSource:
    identity: SchurIdentity
    operator_scope: str
    interior: np.ndarray
    exterior: np.ndarray
    memory_exterior: np.ndarray

    def __post_init__(self):
        for name in ("interior", "exterior", "memory_exterior"):
            arr = np.array(getattr(self, name), copy=True)
            arr.setflags(write=False)
            object.__setattr__(self, name, arr)


class BoundPhysicalSchur:
    """Eliminate only disjoint, source-proved positive interior blocks.

    Every remaining coordinate is retained. The complement includes the
    original opaque root, all contacts and retained physical boundary rows.
    """

    def __init__(self, matrix, internal, groups, identity):
        a = _canonical_operator(matrix)
        if not isinstance(identity, SchurIdentity) or _digest(a) != identity.matrix_sha256:
            raise ValueError("Schur cache identity differs from the original operator")
        interior = np.asarray(internal)
        blocks = tuple(np.asarray(group) for group in groups)
        if (interior.ndim != 1 or interior.dtype.kind not in "iu"
                or any(group.ndim != 1 or group.dtype.kind not in "iu" for group in blocks)):
            raise ValueError("Original interior addresses and partition groups must be integer arrays")
        self.identity = identity
        owner = np.full(len(interior), -1, dtype=np.int64)
        self.physical = PhysicalPorts(a, interior, blocks)
        for k, block in enumerate(blocks):
            owner[block] = k
        tag = hashlib.sha256(np.asarray(interior, dtype="<i8").tobytes())
        tag.update(np.asarray(owner, dtype="<i8").tobytes())
        self.scope_id = tag.hexdigest()
        self.original = self.physical.matrix
        self.exterior = self.physical.exterior
        self.port_rows = self.exterior[self.physical.ports]
        self._bb = self.original[self.exterior, :][:, self.exterior].tocsr()
        for part in (self.original, self._bb, self.physical.coupling, self.physical.lift):
            for value in (part.data, part.indices, part.indptr):
                value.setflags(write=False)

    def apply(self, port_and_root, *, factored=False):
        x = _fp64(port_and_root, len(self.exterior), "Retained Schur coordinates")
        p = self.physical
        on_port = x[p.ports]
        if factored:
            rhs = p.coupling.T @ on_port
            inner = np.empty_like(rhs)
            for block, scaling, factor in p.blocks:
                scale = scaling if rhs.ndim == 1 else scaling[:, None]
                inner[block] = scale * cho_solve(factor, scale * rhs[block], check_finite=False)
        else:
            inner = p.lift @ on_port
        result = self._bb @ x
        result[p.ports] -= p.coupling @ inner
        return result

    def explicit(self):
        p = self.physical
        correction = (p.coupling @ p.lift).tocoo()
        mapped = sparse.coo_matrix((correction.data, (p.ports[correction.row], p.ports[correction.col])),
                                   shape=self._bb.shape)
        return (self._bb - mapped).tocsr()

    def affine_source(self, load, memory):
        p = self.physical
        a = _fp64(load, p.matrix.shape[0], "External or installed force")
        b = _fp64(memory, p.matrix.shape[0], "Full affine history load")
        if a.shape != b.shape:
            raise ValueError("Mechanical and affine history loads must use identical axes")
        particular, g = p.source(a + b)
        _, g_memory = p.source(b)
        return AffineSchurSource(self.identity, self.scope_id, particular, g, g_memory)

    def recover(self, exterior_solution, source):
        if (not isinstance(source, AffineSchurSource) or source.identity != self.identity
                or source.operator_scope != self.scope_id):
            raise ValueError("Affine source belongs to a different Schur factor or support")
        outside = _fp64(exterior_solution, len(self.exterior), "Retained solution")
        if outside.shape != source.exterior.shape:
            raise ValueError("Retained solution differs from affine source shape")
        return self.physical.recover(outside, source.interior)

    def residual(self, reconstructed, load, memory):
        d = self.original.shape[0]
        u = _fp64(reconstructed, d, "Reconstructed original solution")
        a = _fp64(load, d, "Original force")
        b = _fp64(memory, d, "Original affine load")
        if u.shape != a.shape or u.shape != b.shape:
            raise ValueError("Original residual expects matching coordinates and batch size")
        return self.original @ u - a - b


@dataclass(frozen=True)
class PortWork:
    kernel_id: str
    port_id: str
    side: int
    start_s: float
    end_s: float
    method: str
    work_J: float | None
    available_rows: int
    total_rows: int
    source_ref: str
    opaque_remainder: bool
    opposite_kernel_id: str | None = None


def port_work_ledger(ports, increment, effort, *, start_s, end_s, method, source_ref):
    """BE or ramp work on time-quadrature efforts supplied by the owning law.

    The caller supplies correctly integrated spatial covectors and the exact
    step quadrature convention. Unknown rows never contribute fictional work.
    """
    if (not isinstance(ports, PackedPhysicalPorts) or not isinstance(increment, PortField)
            or not isinstance(effort, PortField) or increment.unit != "m" or effort.unit != "N"
            or len(increment.values) != ports.offsets[-1] or len(effort.values) != ports.offsets[-1]
            or not np.isfinite(start_s) or not np.isfinite(end_s) or end_s < start_s
            or not isinstance(method, str) or not method.strip()
            or not isinstance(source_ref, str) or not source_ref.strip()):
        raise ValueError("Per-port work needs declared time quadrature and conjugate physical SI fields")
    for item in (increment, effort):
        if item.offsets is not None and (
            not np.array_equal(item.offsets, ports.offsets) or item.row_labels != ports.row_labels
        ):
            raise ValueError("Per-port work cannot use mismatched field axes")
    combined = effort.valid & increment.valid
    paired = {}
    seen = {}
    for i, item in enumerate(ports.incidences):
        if item.boundary in {PortBoundary.TIED, PortBoundary.CONTACT}:
            key = (item.port_id, item.support_id, item.orientation_id, item.boundary)
            group = seen.setdefault(key, {})
            if item.side in group:
                raise ValueError("Physical work has ambiguous repeated sides of the same interface")
            group[item.side] = i
    for group in seen.values():
        if set(group) == {1, -1}:
            a, b = group[1], group[-1]
            ports._paired(a, b, ports.incidences[a].boundary)
            paired[a], paired[b] = ports.incidences[b].kernel_id, ports.incidences[a].kernel_id
    result = []
    for i, incidence in enumerate(ports.incidences):
        rows = ports.incidence_slice(i)
        valid = combined[rows]
        work = None
        if valid.all():
            work = float(effort.values[rows] @ increment.values[rows])
            if not np.isfinite(work):
                raise ArithmeticError("Finite physical work required")
        result.append(PortWork(incidence.kernel_id, incidence.port_id, incidence.side, start_s, end_s, method,
                               work, int(np.count_nonzero(valid)), len(valid), source_ref,
                               incidence.boundary is PortBoundary.OPAQUE, paired.get(i)))
    return tuple(result)



@dataclass(frozen=True)
class KernelEnergyTerms:
    """All scalar terms come from the physical law or its declared time quadrature."""
    storage_change_J: float | None = None
    external_work_J: float | None = None
    imported_energy_J: float | None = None
    exported_energy_J: float | None = None
    viscous_dissipation_J: float | None = None
    plastic_dissipation_J: float | None = None
    contact_dissipation_J: float | None = None
    numerical_dissipation_J: float | None = None


@dataclass(frozen=True)
class KernelEnergyAudit:
    kernel_id: str
    native_guard_ref: str
    parent_state_id: str
    child_state_id: str
    start_s: float
    end_s: float
    port_work_J: float | None
    terms: KernelEnergyTerms
    residual_J: float | None
    sum_abs_terms_J: float | None
    sum_roundoff_scale_J: float | None


def audit_owned_energy(kernel_id, work, terms, *, parent_state_id, child_state_id, native_guard_ref,
                       start_s, end_s):
    """Combine declared sources with compensated summation, leaving UNKNOWN open.

    The reported roundoff scale covers this scalar summation only. It cannot
    bound errors in the native fields, constitutive law, or time quadrature.
    """
    sides = tuple(work)
    if (not all(isinstance(s, str) and s.strip()
                for s in (kernel_id, parent_state_id, child_state_id, native_guard_ref))
            or not np.isfinite(start_s) or not np.isfinite(end_s) or end_s < start_s
            or not isinstance(terms, KernelEnergyTerms)):
        raise ValueError("Owned energy needs explicit interval and source/step identities")
    addresses = set()
    for side in sides:
        if (not isinstance(side, PortWork) or side.kernel_id != kernel_id
                or side.start_s != start_s or side.end_s != end_s):
            raise ValueError("A port-work term belongs to another owner or time interval")
        key = (side.port_id, side.side)
        if key in addresses:
            raise ValueError("Owned energy would count the same signed port work twice")
        addresses.add(key)
    scalars = vars(terms)
    if any(value is not None and (not np.isfinite(value) or (
            value < 0 and ("dissipation" in name or name in {"exported_energy_J", "imported_energy_J"})))
           for name, value in scalars.items()):
        raise ValueError("Energy ledger contains an invalid scalar or dissipation sign")
    missing_side = any(side.work_J is None for side in sides)
    port = None if missing_side else math.fsum(side.work_J for side in sides)
    result = gross = scale = None
    if not missing_side and all(value is not None for value in scalars.values()):
        signed = [
            terms.storage_change_J, -terms.external_work_J, -terms.imported_energy_J,
            terms.exported_energy_J, terms.viscous_dissipation_J, terms.plastic_dissipation_J,
            terms.contact_dissipation_J, terms.numerical_dissipation_J,
            *(-side.work_J for side in sides),
        ]
        result = math.fsum(signed)
        gross = math.fsum(abs(value) for value in signed)
        scale = np.finfo(float).eps * gross
    return KernelEnergyAudit(kernel_id, native_guard_ref, parent_state_id, child_state_id, start_s, end_s,
                             port, terms, result, gross, scale)

