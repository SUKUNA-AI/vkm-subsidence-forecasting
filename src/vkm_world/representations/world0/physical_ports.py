"""Signed mechanical incidence packets on the original constrained carrier.

The sparse trace is a kinematic map. Its transpose pulls back integrated force
covectors. Side signs for common interfaces and metric adjoints are explicit,
independent operations.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
import json
from types import MappingProxyType
from typing import ClassVar, Mapping

import numpy as np
from scipy import sparse

from .ports import mechanical_port_basis


class PortBoundary(str, Enum):
    TIED = "TIED"
    CONTACT = "CONTACT"
    EXTERNAL = "EXTERNAL"
    OPAQUE = "OPAQUE"


# All values stay in physical SI units. Displacement and memory-trace are
# length-dimensional on these channels, but their semantics are different.
FIELD_UNITS = MappingProxyType({
    "displacement": "m",
    "increment": "m",
    "velocity": "m/s",
    "effort": "N",
    "memory_trace": "m",
    "strain": "1",
    "stress": "Pa",
})
ON_TRACE = frozenset({"displacement", "increment", "velocity", "effort", "memory_trace"})


def _offsets(value, size):
    offsets = np.asarray(value)
    if (offsets.ndim != 1 or offsets.dtype.kind not in "iu" or len(offsets) < 2
            or offsets[0] != 0 or offsets[-1] != size or np.any(offsets[1:] < offsets[:-1])):
        raise ValueError("Invalid int64 incidence offsets for this field")
    return _readonly(offsets, np.int64)


def _readonly(value, dtype):
    result = np.array(value, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


def _vector(value, size, name):
    v = np.asarray(value)
    if np.iscomplexobj(v):
        raise ValueError(f"{name} must be real")
    v = np.asarray(v, dtype=np.float64)
    if v.shape != (size,) or not np.isfinite(v).all():
        raise ValueError(f"{name} must be a finite vector of length {size}")
    return v


@dataclass(frozen=True)
class PortIncidence:
    """One local side of a declared physical support.

    For a trace already in the common frame, `side` is +1 or -1 in the
    jump and the pullback of a common force. `orientation_id` identifies that
    frame. A geometric normal and tangent are optional; algebraic inherited
    port rows may have a native component frame without face quadrature.
    """

    port_id: str
    kernel_id: str
    support_id: str
    basis_id: str
    orientation_id: str
    side: int
    row_labels: tuple[str, ...]
    boundary: PortBoundary
    native_rows: tuple[int, ...] | None = None
    normal: tuple[float, float, float] | None = None
    tangent: tuple[float, float, float] | None = None
    quadrature_m2: tuple[float, ...] | None = None

    def __post_init__(self):
        ids = (self.port_id, self.kernel_id, self.support_id, self.basis_id, self.orientation_id)
        if any(not isinstance(value, str) or not value.strip() for value in ids):
            raise ValueError("Stable port, owner, support, basis and orientation identity required")
        if type(self.side) is not int or self.side not in (-1, 1):
            raise ValueError("Port side must be +1 or -1")
        if not isinstance(self.boundary, PortBoundary):
            raise ValueError("Declare the physical boundary kind")
        rows = tuple(self.row_labels)
        if (not rows or len(set(rows)) != len(rows)
                or any(not isinstance(row, str) or not row for row in rows)):
            raise ValueError("Declare distinct incidence row labels in the original order")
        object.__setattr__(self, "row_labels", rows)
        if self.native_rows is not None:
            v = np.asarray(self.native_rows)
            if (v.shape != (len(rows),) or v.dtype.kind not in "iu"
                    or np.any(v < 0) or len(np.unique(v)) != len(v)):
                raise ValueError("Native addresses must identify every incidence row once")
            object.__setattr__(self, "native_rows", tuple(map(int, v)))
        if (self.normal is None) != (self.tangent is None):
            raise ValueError("Declare both normal and tangent or leave the face frame unavailable")
        if self.normal is not None:
            frame = mechanical_port_basis(self.normal, self.tangent, -np.asarray(self.normal))
            object.__setattr__(self, "normal", tuple(frame[0]))
            object.__setattr__(self, "tangent", tuple(frame[1]))
        if self.quadrature_m2 is not None:
            w = _vector(self.quadrature_m2, len(rows), "Port quadrature")
            if np.any(w <= 0):
                raise ValueError("Port quadrature must have positive area weights")
            object.__setattr__(self, "quadrature_m2", tuple(w))


@dataclass(frozen=True)
class PortField:
    """Read-only FP64 field in one physical ragged order.

    Masked values are canonical NaN. Use the mask for model feature packing.
    Strain and stress can declare their own component rows on every incidence.
    """

    values: np.ndarray
    valid: np.ndarray
    unit: str
    offsets: np.ndarray | None = None
    row_labels: tuple[str, ...] | None = None

    def __post_init__(self):
        values = np.asarray(self.values)
        mask = np.asarray(self.valid)
        if (values.ndim != 1 or np.iscomplexobj(values) or mask.dtype != np.bool_
                or mask.shape != values.shape or not isinstance(self.unit, str) or not self.unit):
            raise ValueError("A physical field needs real packed values, a Boolean mask and units")
        values = np.array(values, dtype=np.float64, copy=True)
        if not np.isfinite(values[mask]).all():
            raise ValueError("Available physical values must be finite")
        values[~mask] = np.nan
        object.__setattr__(self, "values", _readonly(values, np.float64))
        object.__setattr__(self, "valid", _readonly(mask, np.bool_))
        if (self.offsets is None) != (self.row_labels is None):
            raise ValueError("Custom field axes require offsets and row labels together")
        if self.offsets is not None:
            offsets = _offsets(self.offsets, len(values))
            labels = tuple(self.row_labels)
            if len(labels) != len(values) or any(not isinstance(row, str) or not row for row in labels):
                raise ValueError("A custom physical field requires a label per row")
            for lo, hi in zip(offsets[:-1], offsets[1:], strict=True):
                if len(set(labels[lo:hi])) != hi - lo:
                    raise ValueError("Custom component labels repeat on one incidence")
            object.__setattr__(self, "offsets", offsets)
            object.__setattr__(self, "row_labels", labels)

    @classmethod
    def available(cls, values, unit, **axes):
        v = np.asarray(values)
        return cls(v, np.ones(v.shape, dtype=bool), unit, **axes)

    @classmethod
    def unknown(cls, size, unit, **axes):
        return cls(np.full(size, np.nan), np.zeros(size, dtype=bool), unit, **axes)


@dataclass(frozen=True)
class SignedPortPacket:
    """The full physical packet consumed by adapters and encoders."""
    ports: PackedPhysicalPorts
    fields: Mapping[str, PortField]
    dt_s: float | None = None
    schema: ClassVar[str] = "amhf.physical-port-packet/1"

    def __post_init__(self):
        fields = dict(self.fields)
        if set(fields) != set(FIELD_UNITS):
            raise ValueError("Every physical field requires either values or an explicit unknown mask")
        if self.dt_s is not None and (not np.isfinite(self.dt_s) or self.dt_s < 0):
            raise ValueError("Physical duration must be finite and nonnegative")
        offsets = self.ports.offsets
        for key, field in fields.items():
            if not isinstance(field, PortField) or field.unit != FIELD_UNITS[key]:
                raise ValueError(f"Incorrect physical field units for {key}")
            if field.offsets is None:
                if len(field.values) != offsets[-1]:
                    raise ValueError(f"Physical field {key} must cover the full carrier")
            elif len(field.offsets) != len(offsets) or (
                key in ON_TRACE and (not np.array_equal(field.offsets, offsets)
                                     or field.row_labels != self.ports.row_labels)
            ):
                raise ValueError(f"Physical field {key} changes the incidence carrier")
        if fields["velocity"].valid.any() and (self.dt_s is None or self.dt_s <= 0):
            raise ValueError("Available port velocity requires a positive physical interval")
        object.__setattr__(self, "fields", MappingProxyType(fields))

    @property
    def map_id(self):
        return self.ports.map_id

    @property
    def offsets(self):
        return self.ports.offsets


class PackedPhysicalPorts:
    """Sparse full trace map without padding, with explicit work covectors."""

    def __init__(self, trace, offsets, incidences, *, carrier_id):
        if np.iscomplexobj(trace):
            raise ValueError("Physical trace map must be real")
        matrix = sparse.csr_matrix(trace, dtype=np.float64, copy=True)
        matrix.sum_duplicates()
        matrix.eliminate_zeros()
        matrix.sort_indices()
        offsets = _offsets(offsets, matrix.shape[0])
        info = tuple(incidences)
        if not isinstance(carrier_id, str) or not carrier_id.strip():
            raise ValueError("The original operator/support combination requires a carrier identity")
        if (matrix.shape[1] == 0 or not np.isfinite(matrix.data).all()
                or np.any(np.diff(matrix.indptr) == 0) or np.any(np.diff(offsets) <= 0)
                or len(info) != len(offsets) - 1
                or any(not isinstance(port, PortIncidence) for port in info)
                or any(len(port.row_labels) != width for port, width in zip(info, np.diff(offsets), strict=True))):
            raise ValueError("Packed physical incidences, offsets and sparse rows disagree")
        keys = [(port.port_id, port.kernel_id, port.side) for port in info]
        if len(set(keys)) != len(keys):
            raise ValueError("The same port side is declared twice on one owner")
        h = hashlib.sha256()
        identity = [carrier_id, [tuple(vars(row).values()) for row in info], matrix.shape]
        h.update(json.dumps(identity, ensure_ascii=False, allow_nan=False).encode("utf-8"))
        for arr, dtype in ((matrix.indptr, "<i8"), (matrix.indices, "<i8"),
                           (matrix.data, "<f8"), (offsets, "<i8")):
            h.update(np.asarray(arr, dtype=dtype).tobytes())
        for arr in (matrix.indptr, matrix.indices, matrix.data):
            arr.setflags(write=False)
        self.trace = matrix
        self.offsets = offsets
        self.incidences = info
        self.widths = _readonly(np.diff(offsets), np.int64)
        self.carrier_id = carrier_id
        self.map_id = h.hexdigest()
        self.row_labels = tuple(row for item in info for row in item.row_labels)

    @classmethod
    def from_packed_map(cls, packed_map, incidences, *, carrier_id):
        """Wrap an existing PackedPortMap's original rows without changing its API."""
        return cls(packed_map.trace, packed_map.offsets, incidences, carrier_id=carrier_id)

    def gather(self, native_vector):
        return self.trace @ _vector(native_vector, self.trace.shape[1], "Native displacement")

    def scatter_dual(self, integrated_effort):
        return self.trace.T @ _vector(integrated_effort, self.trace.shape[0], "Integrated effort")

    def sample(self, displacement, *, fields=None, dt_s=None):
        """Gather authoritative displacement and attach explicit optional physical values."""
        available = {} if fields is None else dict(fields)
        if not set(available) <= set(FIELD_UNITS) - {"displacement"}:
            raise ValueError("Displacement is gathered from the native vector; unknown field supplied")
        values = {"displacement": PortField.available(self.gather(displacement), "m")}
        values.update({key: available.get(key, PortField.unknown(self.trace.shape[0], unit))
                       for key, unit in FIELD_UNITS.items() if key != "displacement"})
        return SignedPortPacket(self, values, dt_s)

    def integrate_traction(self, traction):
        """Convert Pa samples to N only with declared physical area quadrature."""
        if any(port.quadrature_m2 is None for port in self.incidences):
            raise ValueError("Integrated effort is unavailable without physical area quadrature")
        weights = np.concatenate([port.quadrature_m2 for port in self.incidences])
        return _vector(traction, len(weights), "Traction") * weights

    def incidence_slice(self, incidence):
        if not isinstance(incidence, (int, np.integer)) or not 0 <= incidence < len(self.incidences):
            raise IndexError("Physical incidence index is outside the declared layout")
        return slice(self.offsets[incidence], self.offsets[incidence + 1])

    def _paired(self, left, right, boundary):
        left_slice, right_slice = self.incidence_slice(left), self.incidence_slice(right)
        a, b = self.incidences[left], self.incidences[right]
        if (a.port_id != b.port_id or a.support_id != b.support_id
                or a.orientation_id != b.orientation_id or a.side != 1 or b.side != -1
                or a.kernel_id == b.kernel_id or a.row_labels != b.row_labels
                or a.boundary is not boundary or b.boundary is not boundary):
            raise ValueError("Port pair lacks the same oriented support, opposite sides or declared boundary law")
        if (a.normal is None) != (b.normal is None):
            raise ValueError("Paired sides do not declare compatible physical frames")
        if a.normal is not None and not np.allclose(a.normal, -np.asarray(b.normal), rtol=0., atol=1e-12):
            raise ValueError("Paired outward normals must oppose")
        return left_slice, right_slice

    def aligned_incidence_slices(self, left, right):
        """Validate a tied/contact pair and return its two packed row slices."""
        self.incidence_slice(left)
        kind = self.incidences[left].boundary
        if kind not in {PortBoundary.TIED, PortBoundary.CONTACT}:
            raise ValueError("Shared incidence slices require a qualified tied or contact pair")
        return self._paired(left, right, kind)

    def tied_jump(self, native_vector, left, right):
        """Only for tied sides. Contact jumps retain their declared contact law."""
        a, b = self._paired(left, right, PortBoundary.TIED)
        x = self.gather(native_vector)
        return x[a] - x[b]

    def pullback_common_effort(self, force, left, right):
        """Use one integrated effort with opposite signs in the declared shared frame."""
        kind = self.incidences[left].boundary
        if kind not in {PortBoundary.TIED, PortBoundary.CONTACT}:
            raise ValueError("Common effort requires a qualified tied or contact pair")
        a, b = self._paired(left, right, kind)
        f = _vector(force, a.stop - a.start, "Common integrated force")
        return self.trace[a, :].T @ f - self.trace[b, :].T @ f


