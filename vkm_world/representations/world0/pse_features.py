"""Signed physical fibers and explicit masks for the structured AMHF encoder."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np


PORT_UNITS = MappingProxyType({
    "displacement": "m", "increment": "m", "velocity": "m/s", "effort": "N",
    "memory_trace": "m", "strain": "1", "stress": "Pa",
})
FIBER_GROUPS = frozenset({"kinematic", "operator", "hereditary", "port", "energy", "goal"})


def readonly(values, dtype=None):
    a = np.array(values, dtype=dtype, copy=True, order="C")
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


@dataclass(frozen=True)
class FiberLayout:
    """Canonical owner order with independent mechanical and memory widths."""

    kernel_ids: tuple[str, ...]
    d_ptr: np.ndarray
    m_ptr: np.ndarray

    def __post_init__(self):
        ids = tuple(self.kernel_ids)
        if not ids or any(not isinstance(key, str) or not key for key in ids) or len(set(ids)) != len(ids):
            raise ValueError("Distinct stable physical kernel IDs required")
        object.__setattr__(self, "kernel_ids", ids)
        for name in ("d_ptr", "m_ptr"):
            ptr = np.asarray(getattr(self, name))
            if (ptr.shape != (len(ids) + 1,) or ptr.dtype.kind not in "iu" or ptr[0] != 0
                    or np.any(ptr[1:] < ptr[:-1]) or ptr[-1] > np.iinfo(np.int64).max):
                raise ValueError(f"{name} must partition its own address space")
            object.__setattr__(self, name, readonly(ptr, np.int64))

    @property
    def d_i(self):
        return np.diff(self.d_ptr)

    @property
    def m_i(self):
        return np.diff(self.m_ptr)

    def local_order(self, carrier):
        if carrier == "mechanical":
            return self.d_ptr
        if carrier == "memory":
            return self.m_ptr
        if carrier == "kernel":
            return np.arange(len(self.kernel_ids) + 1, dtype=np.int64)
        raise ValueError("Physical incidence order comes from the signed port packet")


@dataclass(frozen=True)
class FieldSpec:
    name: str
    carrier: str
    group: str
    unit: str
    scale: float

    def __post_init__(self):
        if (not self.name or not self.unit or self.group not in FIBER_GROUPS
                or self.carrier not in {"mechanical", "memory", "kernel", "port"}
                or not np.isfinite(self.scale) or self.scale <= 0):
            raise ValueError("A field requires its carrier, physical group, units and positive fixed scale")
        if self.carrier == "port" and PORT_UNITS.get(self.name) != self.unit:
            raise ValueError("Physical port channel units must match the signed packet")


@dataclass(frozen=True)
class SignedValues:
    values: np.ndarray
    valid: np.ndarray

    def __post_init__(self):
        values = np.asarray(self.values)
        valid = np.asarray(self.valid)
        if (values.ndim != 1 or np.iscomplexobj(values) or valid.shape != values.shape
                or valid.dtype != np.bool_ or not np.isfinite(values[valid]).all()):
            raise ValueError("Signed values require a Boolean validity mask and finite available entries")
        object.__setattr__(self, "values", readonly(np.where(valid, values, np.nan), np.float64))
        object.__setattr__(self, "valid", readonly(valid, bool))

    @classmethod
    def unknown(cls, size):
        return cls(np.full(size, np.nan), np.zeros(size, dtype=bool))

    def scaled(self, scale, *, dtype=np.float32):
        with np.errstate(over="ignore", invalid="ignore"):
            normalized = (np.where(self.valid, self.values, 0.) / scale).astype(dtype)
        if (not np.isfinite(normalized).all()
                or np.any(self.valid & (self.values != 0.) & (normalized == 0.))):
            raise ValueError("The fixed feature scale is outside the working precision range")
        return normalized


def slots(ptr):
    """Deterministic canonical component position, independent of sample magnitude."""
    starts = np.repeat(ptr[:-1], np.diff(ptr))
    spans = np.repeat(np.maximum(np.diff(ptr) - 1, 1), np.diff(ptr))
    is_vector = np.repeat(np.diff(ptr) > 1, np.diff(ptr))
    return np.where(is_vector, 2. * (np.arange(ptr[-1]) - starts) / spans - 1., 0.)


@dataclass(frozen=True)
class FeatureRows:
    spec: FieldSpec
    source: SignedValues
    owners: np.ndarray
    row_slots: np.ndarray

    def model_inputs(self):
        return np.column_stack((self.source.scaled(self.spec.scale), self.source.valid, self.row_slots)).astype(np.float32)


class PhysicalFeatures:
    """Read-only feature projection. Retains the complete authoritative port packet."""

    def __init__(self, layout, packet, fields, specs):
        self.layout = layout
        self.packet = packet
        self.specs = tuple(specs)
        if (not self.specs or len({spec.name for spec in self.specs}) != len(self.specs)
                or {spec.name for spec in self.specs if spec.carrier == "port"} != set(PORT_UNITS)
                or set(fields) != {spec.name for spec in self.specs if spec.carrier != "port"}):
            raise ValueError("All seven port channels and declared non-port fields require explicit entries")
        if packet.schema != "amhf.physical-port-packet/1" or set(packet.fields) != set(PORT_UNITS):
            raise ValueError("A complete signed physical port packet is required")
        kernel_index = {name: index for index, name in enumerate(layout.kernel_ids)}
        try:
            incidence_owner = np.asarray([kernel_index[row.kernel_id] for row in packet.ports.incidences])
        except KeyError as error:
            raise ValueError("Port incidence belongs to a kernel outside the declared physical scope") from error
        owner = np.repeat(incidence_owner, np.diff(packet.offsets))
        self.incidence_owner = readonly(incidence_owner, np.int64)
        self.port_order = readonly(np.argsort(owner, kind="stable"), np.int64)
        self.p_ptr = readonly(np.r_[0, np.cumsum(np.bincount(owner, minlength=len(kernel_index)))], np.int64)
        rows = {}
        for spec in self.specs:
            if spec.carrier == "port":
                item = packet.fields[spec.name]
                if item.unit != spec.unit:
                    raise ValueError(f"Incorrect units for port channel {spec.name}")
                ptr = packet.offsets if item.offsets is None else item.offsets
                source = SignedValues(item.values, item.valid)
                groups = incidence_owner
            else:
                ptr = layout.local_order(spec.carrier)
                source = fields[spec.name]
                groups = np.arange(len(kernel_index))
            if not isinstance(source, SignedValues) or len(source.values) != ptr[-1]:
                raise ValueError(f"{spec.name} does not cover its own physical row space")
            i = np.repeat(groups, np.diff(ptr))
            rows[spec.name] = FeatureRows(spec, source, readonly(i, np.int64), readonly(slots(ptr)))
        self.rows = MappingProxyType(rows)

    @property
    def p_i(self):
        return np.diff(self.p_ptr)


def canonical_fiber_values(raw, ptr, canonical_from_raw, *, covector=False):
    """Transform local fibers before component-wise learning in a fixed canonical frame."""
    values = np.zeros_like(raw.values)
    valid = np.zeros_like(raw.valid)
    if len(canonical_from_raw) != len(ptr) - 1 or ptr[-1] != len(raw.values):
        raise ValueError("Canonical maps and local ragged field differ")
    for lower, upper, item in zip(ptr[:-1], ptr[1:], canonical_from_raw, strict=True):
        transform = np.asarray(item, dtype=np.float64)
        width = upper - lower
        if transform.shape != (width, width) or not np.isfinite(transform).all():
            raise ValueError("A fiber basis change requires a finite square map")
        if width == 0:
            continue
        if np.linalg.cond(transform) > 1e8:
            raise ValueError("Canonical change of basis is rank-deficient or ill-conditioned")
        active = raw.valid[lower:upper]
        if covector:
            transform = np.linalg.solve(transform.T, np.eye(width))
        valid[lower:upper] = np.all((transform == 0.) | active[None, :], axis=1)
        values[lower:upper] = transform @ np.where(active, raw.values[lower:upper], 0.)
    return SignedValues(values, valid)
