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


def _partition(matrix):
    """Match adjacent unassigned operator rows deterministically."""
    labels = np.full(matrix.shape[0], -1, dtype=np.int64)
    members = []
    for row in range(len(labels)):
        if labels[row] >= 0:
            continue
        label = len(members)
        members.append(row)
        labels[row] = label
        columns = matrix.indices[matrix.indptr[row]:matrix.indptr[row + 1]]
        choices = columns[labels[columns] == -1]
        if choices.size:
            labels[choices[0]] = label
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
                 partition=None):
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
        if partition is None:
            partition, representatives = _partition(system)
            prolongation = restriction(partition, 1)
        else:
            prolongation = restriction(partition, 1)
            if prolongation.shape[0] != size:
                raise ValueError("Partition and operator support differ")
            representatives = np.full(prolongation.shape[1], size, dtype=np.int64)
            np.minimum.at(representatives, prolongation.indices, np.arange(size))
        self.system = system
        self.diagonal = diagonal
        self.positions = positions.copy()
        self.native_dofs = dofs.copy()
        self.native_size = native_size
        self.prolongation = prolongation
        self.coarse_system = (prolongation.T @ system @ prolongation).tocsr()
        self.coarse_system.eliminate_zeros()
        self.representatives = representatives
        self._tensor_cache = {}

    def to_native(self, correction):
        native = np.zeros(self.native_size)
        native[self.native_dofs] = _vector(correction, len(self.diagonal), "Correction")
        return native

    def tensors(self, device="cpu", dtype=torch.float32):
        from torch_geometric.data import Data

        key = (torch.device(device), dtype)
        if key in self._tensor_cache:
            return self._tensor_cache[key]
        tensor = lambda values: torch.as_tensor(values, dtype=dtype, device=device)
        edges, stiffness = _edges(self.system)
        coarse_edges, _ = _edges(self.coarse_system)
        source, destination = edges
        centered = self.positions - self.positions.mean(axis=0)
        positions = centered / max(np.max(np.linalg.norm(centered, axis=1)), 1.0)
        differences = positions[destination] - positions[source]
        normalized_stiffness = (stiffness / np.sqrt(self.diagonal[source])
                                / np.sqrt(self.diagonal[destination]))
        edge_features = np.column_stack((normalized_stiffness, differences))
        degree = np.diff(self.system.indptr)
        static_features = np.column_stack(
            (np.log(self.diagonal / np.median(self.diagonal)), np.log(degree), positions))
        coarse_diagonal = self.coarse_system.diagonal()
        if np.any(coarse_diagonal <= 0):
            raise ValueError("Coarse operator must have positive diagonal")
        row_bound = np.asarray(abs(self.coarse_system).sum(axis=1)).ravel() / coarse_diagonal
        damping = float(0.9 / row_bound.max())
        edge_tensor = torch.as_tensor(edges, device=device)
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
            damping,
        )
        self._tensor_cache[key] = view
        return view


class OperatorCorrection(nn.Module):
    """One MLP-encoded BiStride model on the residual of a physical operator."""

    def __init__(self, width=32, processor_size=2, *, global_action=True):
        super().__init__()
        from physicsnemo.models.meshgraphnet.bsms_mgn import BiStrideMeshGraphNet

        self.global_action = global_action
        self.network = BiStrideMeshGraphNet(
            input_dim_nodes=7, input_dim_edges=4, output_dim=1,
            processor_size=processor_size, num_mesh_levels=1, num_layers_bistride=1,
            hidden_dim_processor=width, hidden_dim_node_encoder=width,
            hidden_dim_edge_encoder=width, hidden_dim_node_decoder=width,
        )

    def forward(self, graph: TensorGraph, residual):
        residual = residual.reshape(-1, 1)
        seed = graph.global_action(residual) if self.global_action else torch.zeros_like(residual)
        local_update = residual / graph.diagonal
        scale = local_update.abs().amax()
        denominator = scale.clamp_min(torch.finfo(local_update.dtype).tiny)
        features = torch.cat((local_update / denominator, seed / denominator,
                              graph.static_features), dim=1)
        delta = self.network(features, graph.edge_features, graph.graph,
                             (graph.edges, graph.coarse_edges), (graph.representatives,))
        return (seed + scale * delta).flatten()

    @torch.no_grad()
    def propose(self, graph: SparseOperatorGraph, residual):
        weight = next(self.parameters())
        view = graph.tensors(weight.device, weight.dtype)
        residual = torch.as_tensor(residual, device=weight.device, dtype=weight.dtype)
        return self(view, residual).detach().cpu().double().numpy()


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
