"""Immutable causal input for a fixed-operator native material substep."""
from dataclasses import dataclass, field
import re
from types import MappingProxyType
from collections.abc import Mapping

import numpy as np

from .event_state_io import array_digest, signature


def _immutable_fp64(array):
    a = np.asarray(array)
    if a.dtype != np.float64 or not np.isfinite(a).all():
        raise ValueError("native substep fields must be finite FP64")
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


@dataclass(frozen=True, slots=True)
class StepContext:
    """Current parent and fixed binding; no endpoint field enters this view."""

    phase: str
    begin_s: int
    end_s: int
    recipe_sha256: str
    operator_sha256: str
    event_cursor: int
    parent_fields: Mapping[str, np.ndarray] = field(repr=False, compare=False)
    cohort_tags: tuple[str, ...] = ()
    field_sha256: Mapping[str, str] = field(init=False, repr=False, compare=False)
    parent_sha256: str = field(init=False)

    def __post_init__(self):
        if self.phase not in ("FULL", "HALF1", "HALF2"):
            raise ValueError("invalid native substep phase")
        if (type(self.begin_s) is not int or type(self.end_s) is not int
                or not 0 <= self.begin_s <= self.end_s):
            raise ValueError("invalid native substep clock")
        if type(self.event_cursor) is not int or self.event_cursor < 0:
            raise ValueError("invalid native event cursor")
        if any(not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value)
               for value in (self.recipe_sha256, self.operator_sha256)):
            raise ValueError("substep requires an exact operator binding")
        fields = {name: _immutable_fp64(value) for name, value in self.parent_fields.items()}
        if any(not isinstance(name, str) or not name for name in fields) or not {"U", "Q", "D"} <= fields.keys():
            raise ValueError("substep requires full, named native fields including U, Q and D")
        u, q, d = (fields[name] for name in ("U", "Q", "D"))
        if not (u.ndim == q.ndim == d.ndim == 1 and u.shape == q.shape == d.shape) or not np.all(d > 0):
            raise ValueError("invalid native displacement, memory or scaling")
        tags = tuple(self.cohort_tags)
        if any(not isinstance(tag, str) or not tag for tag in tags) or len(tags) != len(set(tags)):
            raise ValueError("invalid native cohort identities")
        hashes = {name: array_digest(value) for name, value in fields.items()}
        object.__setattr__(self, "parent_fields", MappingProxyType(fields))
        object.__setattr__(self, "field_sha256", MappingProxyType(hashes))
        object.__setattr__(self, "cohort_tags", tags)
        object.__setattr__(self, "parent_sha256", signature(dict(
            recipe=self.recipe_sha256, clock_s=self.begin_s, event_cursor=self.event_cursor,
            cohorts=tags, fields=hashes,
        )))

    @property
    def dt_s(self):
        return self.end_s - self.begin_s

    def scaled_uq(self, free=None):
        """Return U/D and Q/D; an optional free-address vector restricts the view."""
        u, q, d = (self.parent_fields[name] for name in ("U", "Q", "D"))
        if free is not None:
            address = np.asarray(free)
            if (address.ndim != 1 or address.dtype.kind not in "iu" or np.any(address < 0)
                    or np.any(address >= len(d)) or len(np.unique(address)) != len(address)):
                raise ValueError("invalid native free addresses")
            u, q, d = u[address], q[address], d[address]
        return _immutable_fp64(u/d), _immutable_fp64(q/d)

    def provenance(self):
        return dict(phase=self.phase, begin_s=self.begin_s, end_s=self.end_s, dt_s=self.dt_s,
                    recipe_sha256=self.recipe_sha256, operator_sha256=self.operator_sha256,
                    event_cursor=self.event_cursor,
                    parent_sha256=self.parent_sha256)
