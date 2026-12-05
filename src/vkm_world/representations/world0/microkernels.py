"""Mechanical microkernel partitions and linear projections on an existing carrier.

Element IDs, contact sides, constraints and native coordinates are supplied by
the caller. The representation changes only mechanical coordinates. Native
material memory contributes to the same full right-hand side and stays outside
the projection. The static Schur operation applies to one assembled step.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from heapq import heappop, heappush

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix, csr_matrix
from scipy.sparse.linalg import splu

from .multiseam_schur import SchurOperator
from .ports import PortKind


def _integer(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _indices(values, name):
    values = tuple(values)
    if any(not _integer(i) or i < 0 for i in values) or len(set(values)) != len(values):
        raise ValueError(f"{name} requires distinct nonnegative integer IDs")
    return tuple(map(int, values))


@dataclass(frozen=True)
class ElementSupport:
    element_id: int
    material_id: str
    law_id: str
    dofs: tuple[int, ...]
    volume: float
    regime_id: str = "default"

    def __post_init__(self):
        if not _integer(self.element_id) or self.element_id < 0:
            raise ValueError("a nonnegative element ID is required")
        dofs = _indices(self.dofs, "element DOFs")
        if not dofs or not np.isfinite(self.volume) or self.volume <= 0:
            raise ValueError("an element requires DOFs and positive volume")
        if not all(isinstance(v, str) and v for v in (self.material_id, self.law_id, self.regime_id)):
            raise ValueError("material, law and regime identifiers are required")
        object.__setattr__(self, "dofs", dofs)

    @property
    def support_key(self):
        return (self.material_id, self.law_id, self.regime_id)


@dataclass(frozen=True)
class PhysicalInterface:
    """One measured mesh adjacency, with both trace coordinate maps declared.

    Mechanical pairs share native coordinate IDs. Contact pairs use distinct
    coordinate IDs and are always retained. The ordering is caller-defined.
    """

    interface_id: str
    left_element: int
    right_element: int
    left_dofs: tuple[int, ...]
    right_dofs: tuple[int, ...]
    kind: PortKind = PortKind.MECHANICAL
    join_allowed: bool = True

    def __post_init__(self):
        if not self.interface_id or len(_indices((self.left_element, self.right_element), "interface sides")) != 2:
            raise ValueError("an interface ID and two distinct elements are required")
        left = _indices(self.left_dofs, "left trace")
        right = _indices(self.right_dofs, "right trace")
        if not left or not right:
            raise ValueError("both sides of a mechanical interface need trace coordinates")
        if self.kind is PortKind.MECHANICAL:
            if self.join_allowed and set(left) != set(right):
                raise ValueError("joining across a tied native face requires matching coordinate identities")
        elif self.kind is PortKind.CONTACT:
            if set(left) & set(right):
                raise ValueError("contact traces must retain independent native coordinates")
        else:
            raise ValueError("the mechanical partition accepts mechanical and contact interfaces")
        object.__setattr__(self, "left_dofs", left)
        object.__setattr__(self, "right_dofs", right)


@dataclass(frozen=True)
class KernelBlock:
    kernel_id: int
    element_ids: tuple[int, ...]
    support_key: tuple[str, str, str]
    interior_dofs: tuple[int, ...]
    port_dofs: tuple[int, ...]
    volume: float


@dataclass(frozen=True)
class KernelPort:
    declaration: PhysicalInterface
    left_kernel: int
    right_kernel: int


@dataclass(frozen=True)
class KernelPartition:
    blocks: tuple[KernelBlock, ...]
    ports: tuple[KernelPort, ...]
    interface_dofs: tuple[int, ...]
    retained_dofs: tuple[int, ...]
    element_ownership: tuple[tuple[int, int], ...]


def partition_elements(
    elements: Sequence[ElementSupport],
    interfaces: Sequence[PhysicalInterface],
    *,
    max_elements: int,
    max_port_dofs: int | None = None,
    protected_dofs: Sequence[int] = (),
) -> KernelPartition:
    """Grow deterministic connected blocks along declared compatible faces.

    A disallowed interface remains a separator even if there is another path
    between its elements. The port-size option is a hard postcondition for this
    greedy partition, rather than a claim that no other feasible partition exists.
    """
    if not _integer(max_elements) or max_elements < 1:
        raise ValueError("positive integer element budget required")
    if max_port_dofs is not None and (not _integer(max_port_dofs) or max_port_dofs < 0):
        raise ValueError("nonnegative integer port budget required")
    by_id = {e.element_id: e for e in elements}
    if not by_id or len(by_id) != len(elements):
        raise ValueError("element IDs must be unique and nonempty")
    if len({face.interface_id for face in interfaces}) != len(interfaces):
        raise ValueError("physical interface IDs must be unique")

    incidence = Counter(i for e in elements for i in e.dofs)
    fixed = set(_indices(protected_dofs, "protected DOFs"))
    if not fixed.issubset(incidence):
        raise ValueError("protected DOFs must belong to the carrier")
    adjacent = defaultdict(set)
    forbidden = defaultdict(set)
    declared_traces = defaultdict(list)
    faces = set()
    for face in interfaces:
        i, j = face.left_element, face.right_element
        if i not in by_id or j not in by_id:
            raise ValueError("an interface references an unknown element")
        if not set(face.left_dofs).issubset(by_id[i].dofs) or not set(face.right_dofs).issubset(by_id[j].dofs):
            raise ValueError("declared traces are not on their element supports")
        key = tuple(sorted(((i, tuple(sorted(face.left_dofs))), (j, tuple(sorted(face.right_dofs))))))
        if key in faces:
            raise ValueError("the same physical traces were declared twice")
        faces.add(key)
        declared_traces[i].append((j, face.left_dofs))
        declared_traces[j].append((i, face.right_dofs))
        if face.kind is PortKind.CONTACT:
            fixed.update(face.left_dofs)
            fixed.update(face.right_dofs)
        can_join = face.kind is PortKind.MECHANICAL and face.join_allowed and by_id[i].support_key == by_id[j].support_key
        links = adjacent if can_join else forbidden
        links[i].add(j)
        links[j].add(i)

    def boundary_dofs(members, local):
        boundary = {i for i, copies in local.items() if i in fixed or copies < incidence[i]}
        for element_id in members:
            for other, trace in declared_traces[element_id]:
                if other not in members:
                    boundary.update(trace)
        return boundary

    ownership = {}
    members_by_kernel = []
    for seed in sorted(by_id):
        if seed in ownership:
            continue
        kernel = len(members_by_kernel)
        members = {seed}
        ownership[seed] = kernel
        counts = Counter(by_id[seed].dofs)
        queued = set(adjacent[seed])
        frontier = sorted(queued)
        while frontier and len(members) < max_elements:
            candidate = heappop(frontier)
            if candidate in ownership or members.intersection(forbidden[candidate]):
                continue
            proposed = counts + Counter(by_id[candidate].dofs)
            if max_port_dofs is not None:
                boundary = boundary_dofs(members, counts)
                if len(boundary_dofs(members | {candidate}, proposed)) > max(max_port_dofs, len(boundary)):
                    continue
            counts = proposed
            members.add(candidate)
            ownership[candidate] = kernel
            for other in adjacent[candidate] - queued - ownership.keys():
                queued.add(other)
                heappush(frontier, other)
        members_by_kernel.append((tuple(sorted(members)), counts))

    blocks = []
    shared = set()
    retained = set()
    for kernel, (members, counts) in enumerate(members_by_kernel):
        interface = {i for i, n in counts.items() if n < incidence[i]}
        ports = boundary_dofs(set(members), counts)
        if max_port_dofs is not None and len(ports) > max_port_dofs:
            raise ValueError(f"partition exceeds port budget in kernel {kernel}")
        shared.update(interface)
        retained.update(ports)
        blocks.append(KernelBlock(kernel, members, by_id[members[0]].support_key,
                                  tuple(sorted(counts.keys() - ports)), tuple(sorted(ports)),
                                  sum(by_id[i].volume for i in members)))
    edges = tuple(KernelPort(face, ownership[face.left_element], ownership[face.right_element])
                  for face in sorted(interfaces, key=lambda x: x.interface_id)
                  if ownership[face.left_element] != ownership[face.right_element])
    return KernelPartition(tuple(blocks), edges, tuple(sorted(shared)), tuple(sorted(retained)),
                           tuple(sorted(ownership.items())))


def partition_basis(partition: KernelPartition, size: int, interior_bases: Mapping[int, np.ndarray]) -> csr_matrix:
    """Pack one coordinate per retained DOF and variable-rank interior bases.

    An omitted block keeps its full interior. An explicit zero-column basis
    omits the corresponding mechanical variation, leaving the affine lift intact.
    """
    if not _integer(size) or size <= 0 or not set(interior_bases).issubset(k.kernel_id for k in partition.blocks):
        raise ValueError("invalid basis size or unknown kernel ID")
    support = (*partition.retained_dofs, *(i for k in partition.blocks for i in k.interior_dofs))
    if len(support) != size or set(support) != set(range(size)):
        raise ValueError("basis expects a compact active native DOF carrier with unique ownership")
    rows = list(partition.retained_dofs)
    cols = list(range(len(rows)))
    values = [1.] * len(rows)
    offset = len(rows)
    for block in partition.blocks:
        ids = block.interior_dofs
        if block.kernel_id not in interior_bases:
            rows.extend(ids)
            cols.extend(range(offset, offset + len(ids)))
            values.extend([1.] * len(ids))
            offset += len(ids)
            continue
        basis = np.asarray(interior_bases[block.kernel_id], dtype=float)
        if basis.ndim != 2 or basis.shape[0] != len(ids) or not np.isfinite(basis).all():
            raise ValueError("basis rows must match the block's ordered interior DOFs")
        rank = basis.shape[1]
        if rank and np.linalg.matrix_rank(basis) != rank:
            raise ValueError("an interior basis must have independent columns")
        r, c = np.nonzero(basis)
        rows.extend(np.asarray(ids, dtype=int)[r])
        cols.extend(c + offset)
        values.extend(basis[r, c])
        offset += rank
    if offset == 0:
        raise ValueError("the basis has no retained mechanical coordinates")
    return csr_matrix((values, (rows, cols)), shape=(size, offset))


def _matrix(value, name):
    a = csc_matrix(value, dtype=float)
    if a.shape[0] != a.shape[1] or not np.isfinite(a.data).all():
        raise ValueError(f"{name} must be a finite square form")
    return a


def _vector(value, size, name):
    x = np.asarray(value, dtype=float)
    if x.shape != (size,) or not np.isfinite(x).all():
        raise ValueError(f"{name} must match its finite coordinate support")
    return x


def assemble_mechanical_forms(elements, matrices, loads, *, size):
    """Assemble each active element form once, including shared nodal DOFs.

    Contact or external interface forms may be added by their existing owner.
    """
    by_id = {e.element_id: e for e in elements}
    if not by_id or len(by_id) != len(elements) or matrices.keys() != by_id.keys() or loads.keys() != by_id.keys():
        raise ValueError("each element must provide one stiffness and load")
    if not _integer(size) or size <= 0 or any(max(e.dofs) >= size for e in elements):
        raise ValueError("invalid native assembly coordinates")
    rows, cols, values = [], [], []
    rhs = np.zeros(size)
    for i, e in sorted(by_id.items()):
        ids = np.asarray(e.dofs, dtype=int)
        a = _matrix(matrices[i], "element stiffness").tocoo()
        if a.shape != (len(ids), len(ids)):
            raise ValueError("stiffness dimensions do not match an element")
        rows.extend(ids[a.row])
        cols.extend(ids[a.col])
        values.extend(a.data)
        rhs[ids] += _vector(loads[i], len(ids), "element load")
    matrix = coo_matrix((values, (rows, cols)), shape=(size, size)).tocsc()
    if not np.isfinite(matrix.data).all() or not np.isfinite(rhs).all():
        raise ValueError("nonfinite assembled element contribution")
    return matrix, rhs


@dataclass(frozen=True)
class ReducedOperators:
    basis: csr_matrix
    lift: np.ndarray
    stiffness: csc_matrix
    rhs: np.ndarray
    forms: Mapping[str, csc_matrix]

    def reconstruct(self, coordinates):
        return self.lift + self.basis @ _vector(coordinates, self.basis.shape[1], "reduced coordinates")

    def solve(self):
        return self.reconstruct(splu(self.stiffness).solve(self.rhs))


def reduce_operators(stiffness, rhs, basis, *, affine=None, forms=None):
    """Apply one common Galerkin basis to every declared coupled form.

    Dissipation and energy inherit the supplied forms under congruence. A
    reduced solution is exact only when the affine span contains the solution.
    """
    k = _matrix(stiffness, "stiffness")
    n = k.shape[0]
    p = csr_matrix(basis, dtype=float)
    if p.shape[0] != n or not 0 < p.shape[1] <= n or not np.isfinite(p.data).all():
        raise ValueError("invalid finite mechanical basis")
    shift = np.zeros(n) if affine is None else _vector(affine, n, "affine lift").copy()
    extras = {}
    for label, item in (forms or {}).items():
        a = _matrix(item, label)
        if a.shape != k.shape:
            raise ValueError(f"{label} is on a different carrier")
        extras[label] = (p.T @ a @ p).tocsc()
    reduced_rhs = p.T @ (_vector(rhs, n, "full RHS") - k @ shift)
    return ReducedOperators(p, shift, (p.T @ k @ p).tocsc(), reduced_rhs, extras)


def condense_ports(stiffness, rhs, interior, *, context):
    """Solve a caller-qualified coercive step with the existing matrix-free Schur map."""
    k = _matrix(stiffness, "stiffness")
    mismatch = k - k.T
    scale = np.max(np.abs(k.data), initial=0.)
    if np.max(np.abs(mismatch.data), initial=0.) > 1e-12 * scale:
        raise ValueError("Schur solve requires symmetric constrained stiffness")
    inner = _indices(interior, "interior DOFs")
    f = _vector(rhs, k.shape[0], "full RHS")
    if not inner:
        raise ValueError("condensation requires an interior and a retained partition")
    operator = SchurOperator(k, inner, context)
    state, ledger = operator.solve(f)
    if not np.isfinite(state).all():
        raise ValueError("nonfinite Schur solution")
    return state, {**ledger, "operator_signature": operator.bound_signature,
                   "retained_dofs": tuple(map(int, operator.r)), "full_residual_linf": float(np.max(np.abs(k @ state - f)))}
