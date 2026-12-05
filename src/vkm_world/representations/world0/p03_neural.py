"""Sparse graph proposals gated by the same mechanical system as the cold solve."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg
import torch
from torch import nn

from .scalar_graph import restriction


def _vector(values, size, name):
    vector = np.asarray(values, dtype=np.float64)
    if vector.shape != (size,) or not np.isfinite(vector).all():
        raise ValueError(f"{name} must be a finite vector of length {size}")
    return vector


def _partition(matrix, native_dofs=None):
    """Match adjacent unassigned operator rows deterministically."""
    labels = np.full(matrix.shape[0], -1, dtype=np.int64)
    members = []
    ordering = range(len(labels)) if native_dofs is None else np.argsort(native_dofs)
    for row in ordering:
        if labels[row] >= 0:
            continue
        label = len(members)
        members.append(row)
        labels[row] = label
        columns = matrix.indices[matrix.indptr[row]:matrix.indptr[row + 1]]
        choices = columns[labels[columns] == -1]
        if choices.size:
            match = choices[0] if native_dofs is None else choices[np.argmin(native_dofs[choices])]
            labels[match] = label
    return labels, np.asarray(members, dtype=np.int64)


def _edges(matrix):
    entries = matrix.tocoo()
    return np.stack((entries.row, entries.col)).astype(np.int64), entries.data


def _torch_sparse(matrix, *, device, dtype):
    edges, values = _edges(matrix)
    return torch.sparse_coo_tensor(
        torch.as_tensor(edges, device=device),
        torch.as_tensor(values, dtype=dtype, device=device),
        size=matrix.shape, check_invariants=False,
    ).coalesce()


@dataclass(frozen=True)
class CoarseLevel:
    prolongation: sparse.csr_matrix
    system: sparse.csr_matrix
    representatives: np.ndarray

    @property
    def restriction(self):
        return self.prolongation.T


class PackedPortMap:
    """Ragged physical traces in explicit incidence order, with a work dual."""

    def __init__(self, trace, offsets):
        self.trace = sparse.csr_matrix(trace, dtype=np.float64, copy=True)
        self.trace.sum_duplicates()
        self.trace.eliminate_zeros()
        self.trace.sort_indices()
        offsets = np.asarray(offsets)
        if (offsets.ndim != 1 or offsets.dtype.kind not in "iu" or offsets.size < 2
                or offsets[0] != 0 or offsets[-1] != self.trace.shape[0]
                or np.any(offsets[1:] <= offsets[:-1])
                or np.any(np.diff(self.trace.indptr) == 0) or not np.isfinite(self.trace.data).all()):
            raise ValueError("Packed port offsets and nonempty finite traces must share the incidence carrier")
        self.offsets = offsets.copy()
        self.widths = np.diff(self.offsets)

    def gather(self, native_vector):
        return self.trace @ _vector(native_vector, self.trace.shape[1], "Port primal input")

    def scatter_dual(self, port_effort):
        return self.trace.T @ _vector(port_effort, self.trace.shape[0], "Port effort")

    def rms(self, packed):
        packed = _vector(packed, self.trace.shape[0], "Packed port feature")
        return np.sqrt(np.add.reduceat(packed * packed, self.offsets[:-1]) / self.widths)


@dataclass(frozen=True)
class TensorGraph:
    graph: object
    edges: torch.Tensor
    coarse_edges: torch.Tensor
    representatives: torch.Tensor
    edge_features: torch.Tensor
    static_features: torch.Tensor
    diagonal: torch.Tensor
    system: torch.Tensor
    coarse_system: torch.Tensor
    coarse_diagonal: torch.Tensor
    prolongation: torch.Tensor
    restriction: torch.Tensor
    damping: float
    mesh_edges: tuple[torch.Tensor, ...]
    mesh_ids: tuple[torch.Tensor, ...]
    row_mask_names: tuple[str, ...]
    edge_kind_names: tuple[str, ...]

    def global_action(self, rhs, sweeps=3):
        coarse_rhs = torch.sparse.mm(self.restriction, rhs)
        solution = torch.zeros_like(coarse_rhs)
        for _ in range(sweeps):
            residual = coarse_rhs - torch.sparse.mm(self.coarse_system, solution)
            solution = solution + self.damping * residual / self.coarse_diagonal
        return torch.sparse.mm(self.prolongation, solution)


class SparseOperatorGraph:
    """An already-constrained operator and an explicit map to native coordinates."""

    def __init__(self, matrix, positions, *, native_dofs=None, native_size=None,
                 partition=None, coarse_levels=None, row_masks=None, edge_kinds=None,
                 message_support=None):
        system = sparse.csr_matrix(matrix, dtype=np.float64, copy=True)
        system.sum_duplicates()
        system.eliminate_zeros()
        system.sort_indices()
        size = system.shape[0]
        if size == 0 or system.shape != (size, size) or not np.isfinite(system.data).all():
            raise ValueError("Nonempty finite square operator required")
        asymmetry = system - system.T
        if np.max(np.abs(asymmetry.data), initial=0.0) > 1e-12 * np.max(abs(system.data), initial=0.0):
            raise ValueError("Symmetric operator required")
        diagonal = system.diagonal()
        if np.any(diagonal <= 0):
            raise ValueError("Positive diagonal required")
        positions = np.asarray(positions, dtype=np.float64)
        if positions.shape != (size, 3) or not np.isfinite(positions).all():
            raise ValueError("Finite positions in stable operator row order required")
        dofs = np.arange(size, dtype=np.int64) if native_dofs is None else np.asarray(native_dofs)
        if dofs.shape != (size,) or dofs.dtype.kind not in "iu" or len(np.unique(dofs)) != size:
            raise ValueError("Native addresses must be unique integer DOFs")
        if native_size is None:
            native_size = int(dofs.max()) + 1
        if not isinstance(native_size, (int, np.integer)) or np.any(dofs < 0) or np.any(dofs >= native_size):
            raise ValueError("Native addresses outside native support")
        # The default uses the original one-level ordering for pinned P03/P05 weights.
        if coarse_levels is not None and (not isinstance(coarse_levels, int) or not 1 <= coarse_levels <= 5):
            raise ValueError("One to five coarse levels required")
        if partition is None:
            partition, representatives = _partition(system, dofs if coarse_levels is not None else None)
            prolongation = restriction(partition, 1)
        else:
            prolongation = restriction(partition, 1)
            if prolongation.shape[0] != size:
                raise ValueError("Partition and operator support differ")
            order = np.arange(size) if coarse_levels is None else np.argsort(dofs)
            first = np.full(prolongation.shape[1], size, dtype=np.int64)
            np.minimum.at(first, prolongation.indices[order], np.arange(size))
            representatives = order[first]
        self.system = system
        self.diagonal = diagonal
        self.positions = positions.copy()
        self.native_dofs = dofs.copy()
        self.native_size = native_size
        self.prolongation = prolongation
        self.coarse_system = (prolongation.T @ system @ prolongation).tocsr()
        self.coarse_system.eliminate_zeros()
        self.representatives = representatives
        self.levels = [CoarseLevel(prolongation, self.coarse_system, representatives)]
        coarse_addresses = dofs[representatives]
        for _ in range(1, coarse_levels or 1):
            previous = self.levels[-1].system
            coarse_partition, coarse_representatives = _partition(previous, coarse_addresses)
            coarse_map = restriction(coarse_partition, 1)
            coarse_matrix = (coarse_map.T @ previous @ coarse_map).tocsr()
            coarse_matrix.eliminate_zeros()
            self.levels.append(CoarseLevel(coarse_map, coarse_matrix, coarse_representatives))
            coarse_addresses = coarse_addresses[coarse_representatives]
        if coarse_levels is not None and any(level.prolongation.shape[1] >= level.prolongation.shape[0]
                                             for level in self.levels):
            raise ValueError("Requested hierarchy cannot coarsen this operator support")
        self.levels = tuple(self.levels)
        self.message_support = None
        if message_support is not None:
            support = sparse.csr_matrix(message_support, dtype=bool, copy=True)
            support.eliminate_zeros()
            if support.shape != system.shape or (support != support.T).nnz or np.any(~support.diagonal()):
                raise ValueError("Physical message support must be symmetric with explicit self edges")
            self.message_support = support
        self.row_masks = {}
        for name, mask in sorted((row_masks or {}).items()):
            mask = np.asarray(mask)
            if mask.shape != (size,) or mask.dtype.kind != "b":
                raise ValueError(f"{name}: Boolean row mask on original support required")
            self.row_masks[name] = mask.copy()
        self.edge_kinds = {}
        allowed = self.system if self.message_support is None else self.message_support
        for name, support in sorted((edge_kinds or {}).items()):
            mask = sparse.csr_matrix(support, dtype=bool, copy=True)
            mask.eliminate_zeros()
            if mask.shape != system.shape or (mask != mask.multiply(allowed != 0)).nnz:
                raise ValueError(f"{name}: edge types must use the declared message support")
            self.edge_kinds[name] = mask
        self._tensor_cache = {}

    def to_native(self, correction):
        native = np.zeros(self.native_size)
        native[self.native_dofs] = _vector(correction, len(self.diagonal), "Correction")
        return native

    def from_native(self, native):
        return _vector(native, self.native_size, "Native vector")[self.native_dofs]

    def tensors(self, device="cpu", dtype=torch.float32):
        from torch_geometric.data import Data

        key = (torch.device(device), dtype)
        if key in self._tensor_cache:
            return self._tensor_cache[key]
        tensor = lambda values: torch.as_tensor(values, dtype=dtype, device=device)
        edges, stiffness = _edges(self.system)
        if self.message_support is not None:
            edges, _ = _edges(self.message_support)
            stiffness = np.asarray(self.system[edges[0], edges[1]]).ravel()
        coarse_edges, _ = _edges(self.coarse_system)
        source, destination = edges
        centered = self.positions - self.positions.mean(axis=0)
        positions = centered / max(np.max(np.linalg.norm(centered, axis=1)), 1.0)
        differences = positions[destination] - positions[source]
        normalized_stiffness = (stiffness / np.sqrt(self.diagonal[source])
                                / np.sqrt(self.diagonal[destination]))
        edge_features = np.column_stack((normalized_stiffness, differences))
        if self.edge_kinds:
            typed = [np.asarray(mask[source, destination]).ravel() for mask in self.edge_kinds.values()]
            edge_features = np.column_stack((edge_features, *typed))
        graph_support = self.system if self.message_support is None else self.message_support
        degree = np.diff(graph_support.indptr)
        static_features = np.column_stack(
            (np.log(self.diagonal / np.median(self.diagonal)), np.log(degree), positions))
        if self.row_masks:
            static_features = np.column_stack((static_features, *self.row_masks.values()))
        coarse_diagonal = self.coarse_system.diagonal()
        if np.any(coarse_diagonal <= 0):
            raise ValueError("Coarse operator must have positive diagonal")
        row_bound = np.asarray(abs(self.coarse_system).sum(axis=1)).ravel() / coarse_diagonal
        damping = float(0.9 / row_bound.max())
        edge_tensor = torch.as_tensor(edges, device=device)
        mesh_edges = (edge_tensor, torch.as_tensor(coarse_edges, device=device),
                      *(torch.as_tensor(_edges(level.system)[0], device=device)
                        for level in self.levels[1:]))
        mesh_ids = tuple(torch.as_tensor(level.representatives, device=device) for level in self.levels)
        view = TensorGraph(
            Data(edge_index=edge_tensor, pos=tensor(positions), num_nodes=len(degree)),
            edge_tensor, torch.as_tensor(coarse_edges, device=device),
            torch.as_tensor(self.representatives, device=device),
            tensor(edge_features), tensor(static_features), tensor(self.diagonal[:, None]),
            _torch_sparse(self.system, device=device, dtype=dtype),
            _torch_sparse(self.coarse_system, device=device, dtype=dtype),
            tensor(coarse_diagonal[:, None]),
            _torch_sparse(self.prolongation, device=device, dtype=dtype),
            _torch_sparse(self.prolongation.T, device=device, dtype=dtype),
            damping, mesh_edges, mesh_ids, tuple(self.row_masks), tuple(self.edge_kinds),
        )
        self._tensor_cache[key] = view
        return view


class OperatorCorrection(nn.Module):
    """One MLP-encoded BiStride model on the residual of a physical operator."""

    def __init__(self, width=32, processor_size=2, *, global_action=True, coarse_levels=1,
                 row_mask_names=(), edge_kind_names=(), field_names=()):
        super().__init__()
        from physicsnemo.models.meshgraphnet.bsms_mgn import BiStrideMeshGraphNet

        self.global_action = global_action
        self.coarse_levels = coarse_levels
        self.row_mask_names = tuple(row_mask_names)
        self.edge_kind_names = tuple(edge_kind_names)
        self.field_names = tuple(field_names)
        if len(set(self.field_names)) != len(self.field_names):
            raise ValueError("Each physical input field needs a distinct name")
        self.network = BiStrideMeshGraphNet(
            input_dim_nodes=7 + len(self.row_mask_names) + len(self.field_names),
            input_dim_edges=4 + len(self.edge_kind_names),
            output_dim=1, processor_size=processor_size, num_mesh_levels=coarse_levels, num_layers_bistride=1,
            hidden_dim_processor=width, hidden_dim_node_encoder=width,
            hidden_dim_edge_encoder=width, hidden_dim_node_decoder=width,
        )

    def forward(self, graph: TensorGraph, residual, fields=None):
        if (len(graph.mesh_ids) != self.coarse_levels or graph.row_mask_names != self.row_mask_names
                or graph.edge_kind_names != self.edge_kind_names):
            raise ValueError("PhysicsNeMo candidate does not match the bound graph schema")
        residual = residual.reshape(-1, 1)
        seed = graph.global_action(residual) if self.global_action else torch.zeros_like(residual)
        local_update = residual / graph.diagonal
        scale = local_update.abs().amax()
        denominator = scale.clamp_min(torch.finfo(local_update.dtype).tiny)
        features = torch.cat((local_update / denominator, seed / denominator,
                              graph.static_features), dim=1)
        if self.field_names:
            if fields is None or fields.shape != (residual.shape[0], len(self.field_names)):
                raise ValueError("Physical field bundle must match the candidate input carrier")
            field_scale = fields.abs().amax(dim=0).clamp_min(torch.finfo(fields.dtype).tiny)
            features = torch.cat((features, fields / field_scale), dim=1)
        elif fields is not None:
            raise ValueError("Candidate has no physical field channels")
        delta = self.network(features, graph.edge_features, graph.graph, graph.mesh_edges, graph.mesh_ids)
        return (seed + scale * delta).flatten()

    @torch.no_grad()
    def propose(self, graph: SparseOperatorGraph, residual, *, fields=None):
        weight = next(self.parameters())
        view = graph.tensors(weight.device, weight.dtype)
        residual = torch.as_tensor(residual, device=weight.device, dtype=weight.dtype)
        field_tensor = None
        if fields is not None:
            if not isinstance(fields, dict) or set(fields) != set(self.field_names):
                raise ValueError("Physical field names differ from the candidate input contract")
            packed = np.column_stack([_vector(fields[name], len(graph.diagonal), name) for name in self.field_names])
            field_tensor = torch.as_tensor(packed, device=weight.device, dtype=weight.dtype)
        return self(view, residual, field_tensor).detach().cpu().double().numpy()


@dataclass(frozen=True)
class WarmStart:
    value: np.ndarray
    accepted: bool
    before: float
    after: float
    scale: float
    reason: str


def gate_candidate(matrix, rhs, initial, propose, *, maximum_scale=1.0, goal=None):
    """An FP64 energy line search, with a second explicit residual decrease gate."""
    size = matrix.shape[0]
    rhs = _vector(rhs, size, "Right-hand side")
    initial = _vector(initial, size, "Initial solution")
    if not np.isfinite(maximum_scale) or maximum_scale <= 0:
        raise ValueError("Positive finite line-search cap required")
    residual = rhs - matrix @ initial
    before = float(np.linalg.norm(residual))
    if not np.isfinite(before):
        raise ValueError("Initial mechanical residual is nonfinite")

    def rejected(reason):
        return WarmStart(initial.copy(), False, before, before, 0.0, reason)

    if propose is None or before == 0:
        return rejected("cold")
    try:
        correction = _vector(propose(residual.copy()), size, "Proposed correction")
    except (ValueError, RuntimeError, FloatingPointError, MemoryError) as error:
        return rejected(f"proposal failure ({type(error).__name__}): {error}")
    action = matrix @ correction
    curvature = float(correction @ action)
    descent = float(correction @ residual)
    if not np.isfinite([curvature, descent]).all() or min(curvature, descent) <= 0:
        return rejected("no positive-curvature energy descent")
    scale = min(maximum_scale, descent / curvature)
    trial = initial + scale * correction
    after = float(np.linalg.norm(rhs - matrix @ trial))
    if not np.isfinite(after) or after >= before:
        return rejected("mechanical residual did not decrease")
    if goal is not None and not goal(trial):
        return rejected("candidate failed the optional goal gate")
    return WarmStart(trial, True, before, after, scale, "accepted warm start")


@dataclass(frozen=True)
class CorrectedSolution:
    value: np.ndarray
    warm_start: WarmStart
    residual: float
    iterations: int
    fallback: bool
    elapsed_s: float


def solve_corrected(graph, rhs, *, propose=None, initial=None, rtol=1e-10, maxiter=None):
    """Conventional FP64 CG with fixed diagonal preconditioner on the original system."""
    if not np.isfinite(rtol) or rtol <= 0:
        raise ValueError("Positive finite solver tolerance required")
    started = perf_counter()
    matrix = graph.system
    rhs = _vector(rhs, matrix.shape[0], "Right-hand side")
    initial = np.zeros_like(rhs) if initial is None else initial
    start = gate_candidate(matrix, rhs, initial, propose)
    preconditioner = sparse.diags(1.0 / graph.diagonal)
    norm_rhs = np.linalg.norm(rhs)
    iterations = 0

    def count(_):
        nonlocal iterations
        iterations += 1

    def correct(x0):
        value, info = cg(matrix, rhs, M=preconditioner, x0=x0, rtol=rtol / 2,
                         maxiter=maxiter, callback=count)
        defect = np.linalg.norm(rhs - matrix @ value)
        relative = float(defect / norm_rhs) if norm_rhs > 0 else float(defect)
        return value, relative, info == 0 and np.isfinite(relative) and relative <= rtol

    value, residual, accepted = correct(start.value)
    fallback = propose is not None and not start.accepted
    if not accepted and start.accepted:
        fallback = True
        value, residual, accepted = correct(initial)
    if not accepted:
        raise RuntimeError(f"Original-system solver failed its residual gate ({residual:.3g})")
    return CorrectedSolution(value, start, residual, iterations, fallback, perf_counter() - started)


@dataclass(frozen=True)
class PhysicalAdvance:
    step: object
    warm_start: WarmStart | None
    fallback: bool


def advance_physical(graph, old, force, dt_s, *, proposal=None, rtol=1e-12,
                     acceptance_tolerance=1e-8):
    """Precompute the existing BE tangent for a proposal; commit via ScalarGraph.advance."""
    kwargs = dict(rtol=rtol, acceptance_tolerance=acceptance_tolerance)
    graph.validate_state(old)
    force = _vector(force, len(old.q), "Nodal force")
    if not np.isfinite(dt_s) or dt_s < 0:
        raise ValueError("Physical time step must be finite and nonnegative")
    if dt_s == 0 or proposal is None:
        return PhysicalAdvance(graph.advance(old, force, dt_s, **kwargs), None, False)
    operators = graph.operators()
    branches = operators["B"]
    stiffness = operators["km"] / (1 + dt_s * operators["inv_tau"])
    tangent = (operators["K0"] + branches.T @ sparse.diags(stiffness) @ branches).tocsr()
    rhs = force + branches.T @ (stiffness * old.memory)
    warm = gate_candidate(tangent, rhs, old.q, lambda residual: proposal(tangent, residual))
    if warm.accepted:
        try:
            step = graph.advance(old, force, dt_s, warm_start=warm.value, **kwargs)
            return PhysicalAdvance(step, warm, False)
        except (RuntimeError, ValueError, FloatingPointError):
            pass
    return PhysicalAdvance(graph.advance(old, force, dt_s, **kwargs), warm, True)
