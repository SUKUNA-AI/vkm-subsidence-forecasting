"""Read-only priorities on the original constrained rows. Never a solver or a mesh decision."""
from dataclasses import dataclass
import hashlib
import json
import re

import numpy as np

from .physical_schur import SchurIdentity


@dataclass(frozen=True)
class Context:
    system: SchurIdentity
    map_sha: str
    checkpoint_sha: str
    weights_sha: str
    features_sha: str
    parent_sha: str
    iterate_sha: str
    recipe_sha: str
    rhs_sha: str

    def __post_init__(self):
        if not isinstance(self.system, SchurIdentity) or any(
                not isinstance(v, str) or not re.fullmatch("[0-9a-f]{64}", v)
                for k, v in vars(self).items() if k != "system"):
            raise ValueError("Incomplete priority binding")


def checked_array(value):
    if np.ma.is_masked(value):
        raise ValueError("Missing or masked input")
    return np.asarray(value)


def digest(*values):
    h = hashlib.sha256()
    for item in values:
        if isinstance(item, np.ndarray):
            item = checked_array(item)
            if item.dtype.hasobject:
                raise ValueError("Not a numeric binding")
            h.update(str((item.shape, item.dtype.str)).encode())
            h.update(np.ascontiguousarray(item).tobytes())
        else:
            h.update(json.dumps(item, sort_keys=True, allow_nan=False).encode())
        h.update(b"\x00")
    return h.hexdigest()


@dataclass(frozen=True)
class Partition:
    """One owner per native DOF. Use an explicit mandatory ID for shared/root rows."""
    ids: tuple[str, ...]
    owner: np.ndarray
    diagonal: np.ndarray
    mandatory: tuple[str, ...] = ()

    def __post_init__(self):
        ids = tuple(self.ids)
        mandatory = tuple(self.mandatory)
        index, d = checked_array(self.owner), checked_array(self.diagonal)
        if (not ids or len(set(ids)) != len(ids) or not all(isinstance(s, str) and s.strip() for s in ids)
                or len(set(mandatory)) != len(mandatory) or not set(mandatory) <= set(ids)
                or index.ndim != 1 or index.dtype.kind not in "iu" or np.any(index >= len(ids))
                or np.any(index < 0) or d.shape != index.shape or d.dtype != np.float64
                or not np.isfinite(d).all() or np.any(d <= 0)):
            raise ValueError("Unbound owner or invalid diagonal")
        index = index.astype(np.int64)
        if np.any(np.bincount(index, minlength=len(ids)) == 0):
            raise ValueError("Empty group")
        object.__setattr__(self, "ids", ids)
        object.__setattr__(self, "mandatory", mandatory)
        for key, value in (("owner", index), ("diagonal", d)):
            object.__setattr__(self, key, np.frombuffer(value.tobytes(), dtype=value.dtype))

    @property
    def sha(self):
        return digest(self.ids, self.owner, self.diagonal, self.mandatory)

    @property
    def eligible(self):
        excluded = set(self.mandatory)
        return np.array([s not in excluded for s in self.ids])

    @classmethod
    def native(cls, domain):
        """Invert the actual packed permutation, never the overlapping patches."""
        blocks = domain.mechanics
        decoder = blocks.decoder
        row = checked_array(domain.permuted_rows)
        n = len(row)
        lift = decoder.lift
        if (row.dtype.kind not in "iu" or row.shape != (n,) or not np.array_equal(np.sort(row), np.arange(n))
                or lift.shape != (n, n) or not np.all(np.diff(lift.indptr) == 1)
                or not np.array_equal(lift.indices[row], np.arange(n))
                or not np.array_equal(lift.data, 1. / domain.coordinate_scale)
                or not np.array_equal(blocks.owner, np.repeat(np.arange(len(decoder.layout.kernel_ids)),
                                                            decoder.layout.d_i))):
            raise ValueError("Expected the bound full-domain native lift")
        owner = np.empty(n, dtype=np.int64)
        owner[row] = blocks.owner
        return cls(decoder.layout.kernel_ids, owner, decoder.matrix.diagonal())


@dataclass(frozen=True)
class Scores:
    eta: np.ndarray
    share: np.ndarray
    size: np.ndarray
    signed: np.ndarray | None

    @property
    def density(self):
        return self.eta / np.sqrt(self.size)


def aggregate(partition, correction, goals=None):
    """Absolute eta and eligible shares in FP64. Reject unresolved arithmetic."""
    v = checked_array(correction)
    d, index = partition.diagonal, partition.owner
    if v.shape != d.shape or v.dtype != np.float64 or not np.isfinite(v).all():
        raise ValueError("Expected a finite native FP64 displacement")
    eligible = partition.eligible
    with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
        # Scale independently per group so a large mandatory remainder cannot hide a local signal.
        z = np.sqrt(d) * v
        peak = np.zeros(len(eligible))
        np.maximum.at(peak, index, np.abs(z))
        exponent = np.frexp(peak)[1]
        scaled = np.ldexp(z, -exponent[index])
        eta = np.ldexp(np.sqrt(np.bincount(index, scaled * scaled)), exponent)
        if not np.isfinite(eta).all() or np.any((v != 0) & (z == 0)):
            raise FloatingPointError("UNRESOLVED")
        scale = np.max(eta[eligible], initial=0.)
        if not scale:
            raise ValueError("ZERO_SIGNAL")
        weights = (eta[eligible] / scale)**2
        share = np.ma.masked_all(len(eta), dtype=np.float64)
        share[eligible] = weights / weights.sum()
        if np.any((eta[eligible] > 0) & (share.data[eligible] == 0)):
            raise FloatingPointError("UNRESOLVED")
        signed = None
        if goals is not None:
            g = checked_array(goals)
            if (g.ndim != 2 or not len(g) or g.shape[1] != len(v)
                    or g.dtype != np.float64 or not np.isfinite(g).all()):
                raise ValueError("Invalid native covectors")
            terms = g * v
            if np.any((g != 0) & (v != 0) & (terms == 0)):
                raise FloatingPointError("Unresolved goal contribution")
            signed = np.stack([np.bincount(index, w) for w in terms])
            if not np.isfinite(signed).all():
                raise FloatingPointError("Invalid goal reduction")
    return Scores(eta, share, np.bincount(index), signed)


def ranking(ids, values):
    """Descending score and ascending stable ID. Ties are exact in the declared representation."""
    a = checked_array(values)
    if a.shape != (len(ids),) or a.dtype.kind not in "uif" or not np.isfinite(a).all() or np.any(a < 0):
        raise ValueError("Invalid ranking")
    return np.lexsort((np.asarray(ids), -a.astype(np.float64)))


@dataclass(frozen=True)
class Advisory:
    status: str
    mandatory: tuple[str, ...]
    optional: tuple[str, ...]
    scores: Scores | None = None


def observe(partition, expected, actual, proposal=None, *, goals=None):
    """Explicit opt-in. Pass only an already decoded proposal, never a step or mutable state."""
    mandatory = partition.mandatory
    if proposal is None:
        return Advisory("OFF", mandatory, ())
    if (not isinstance(expected, Context) or not isinstance(actual, Context)
            or actual != expected or actual.map_sha != partition.sha):
        return Advisory("STALE", mandatory, ())
    try:
        score = aggregate(partition, proposal, goals)
        mask = partition.eligible
        ids = np.asarray(partition.ids)[mask]
        order = ranking(ids, score.eta[mask])
        return Advisory("ADVISORY_ONLY", mandatory, tuple(ids[order].tolist()), score)
    except (ValueError, FloatingPointError, MemoryError) as error:
        return Advisory("ABSTAIN: " + str(error), mandatory, ())
