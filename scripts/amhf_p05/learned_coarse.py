"""Operator-only BiStride coarse basis and fixed Galerkin qualification."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.linalg import cho_solve, eigvalsh
from scipy.sparse.csgraph import reverse_cuthill_mckee
import torch
from torch import nn


class FixedCoarseBasis(nn.Module):
    """The candidate basis is generated before any solve RHS is known."""

    def __init__(self, rank=4, width=16, processor_size=1, *, protected_prefix=0):
        super().__init__()
        from physicsnemo.models.meshgraphnet.bsms_mgn import BiStrideMeshGraphNet

        if rank < 2:
            raise ValueError("A coarse block requires at least two directions")
        if not isinstance(protected_prefix, int) or not 0 <= protected_prefix < rank:
            raise ValueError("Protected local directions must leave learned capacity")
        self.rank = rank
        self.protected_prefix = protected_prefix
        self.network = BiStrideMeshGraphNet(
            input_dim_nodes=5 + 2 * rank, input_dim_edges=4, output_dim=rank,
            processor_size=processor_size, num_mesh_levels=1, num_layers_bistride=1,
            hidden_dim_processor=width, hidden_dim_node_encoder=width,
            hidden_dim_edge_encoder=width, hidden_dim_node_decoder=width,
        )

    def forward(self, graph, anchors):
        global_modes = graph.global_action(anchors)
        scales = global_modes.abs().amax(dim=0).clamp_min(torch.finfo(anchors.dtype).eps)
        global_modes = global_modes / scales
        features = torch.cat((graph.static_features, anchors, global_modes), dim=1)
        update = self.network(features, graph.edge_features, graph.graph,
                              (graph.edges, graph.coarse_edges), (graph.representatives,))
        proposal = anchors + 0.1 * update
        if self.protected_prefix:
            count = self.protected_prefix
            return torch.cat((anchors[:, :count], proposal[:, count:]), dim=1)
        return proposal


def algebraic_supports(matrix, target_rows):
    """Deterministic disjoint RCM coordinate blocks, with no physical ownership claim."""
    if target_rows < 32 or matrix.shape[0] < target_rows:
        raise ValueError("Algebraic block target outside the operator support")
    ordering = reverse_cuthill_mckee(matrix, symmetric_mode=True)
    return tuple(np.sort(rows) for rows in np.array_split(ordering, int(np.ceil(len(ordering) / target_rows))))


def classical_directions(matrix, rank, sweeps=12):
    """Equal-rank deterministic smoothed modes for the learned comparison."""
    n = matrix.shape[0]
    if not 1 <= rank < n or sweeps < 1:
        raise ValueError("Invalid deterministic modes or smoothing length")
    phase = (np.arange(n, dtype=np.float64) + 0.5) * np.pi / n
    anchors = np.cos(phase[:, None] * np.arange(rank))
    diagonal = matrix.diagonal()
    row_bound = np.max(np.asarray(abs(matrix).sum(axis=1)).ravel() / diagonal)
    for _ in range(sweeps):
        anchors -= (0.8 / row_bound) * (matrix @ anchors) / diagonal[:, None]
    maxima = np.max(np.abs(anchors), axis=0)
    if np.min(maxima) <= 0 or not np.isfinite(anchors).all():
        raise ValueError("Degenerate deterministic coarse basis")
    return anchors / maxima


def manufactured_slow_modes(matrix, count, seed, *, family):
    """Generate distinct equilibrium-compatible errors without field observations."""
    if count < 1 or family not in {"smooth_random", "tapered_bands", "coupled_bands"}:
        raise ValueError("Unregistered manufactured family or nonpositive sample count")
    n = matrix.shape[0]
    rng = np.random.default_rng(seed)
    axis = np.linspace(0, 1, n, endpoint=False)[:, None]
    random_error = rng.standard_normal((n, count))
    if family == "smooth_random":
        errors = random_error
        sweeps = 18
    else:
        phase = rng.uniform(0, 2 * np.pi, size=count)
        frequency = rng.integers(1, 25, size=count)
        errors = np.cos(axis * (np.pi * frequency) + phase) + 0.2 * random_error
        if family == "tapered_bands":
            errors *= np.exp(-((axis - rng.uniform(0.1, 0.9, size=count))
                               / rng.uniform(0.08, 0.35, size=count)) ** 2)
        else:
            errors += 0.5 * np.sin(axis * (np.pi * frequency / 3) - phase)
        sweeps = 24
    row_bound = np.max(np.asarray(abs(matrix).sum(axis=1)).ravel() / matrix.diagonal())
    for _ in range(sweeps):
        errors -= (0.8 / row_bound) * (matrix @ errors) / matrix.diagonal()[:, None]
    return errors


def energy_capture(graph, directions, error):
    """Train in a differentiable low-dimensional Galerkin solve with relative energy."""
    az = torch.sparse.mm(graph.system, directions)
    ae = torch.sparse.mm(graph.system, error)
    gram = directions.T @ az
    gram = (gram + gram.T) * 0.5
    scale = gram.diagonal().abs().mean().detach()
    diagonal = torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
    # This smooth FP32 training stabilizer is absent from authoritative qualification.
    weights = torch.linalg.solve(gram + (1e-5 * scale) * diagonal, directions.T @ ae)
    error_after = error - directions @ weights
    deficit = (error_after * torch.sparse.mm(graph.system, error_after)).sum(dim=0)
    energy = (error * ae).sum(dim=0)
    return (deficit / energy.clamp_min(torch.finfo(error.dtype).tiny)).mean()


def assemble_fixed_basis(blocks, size):
    """Lift disjoint complete row blocks to a sparse full-carrier basis."""
    all_rows = []
    coordinates = []
    columns = []
    values = []
    column = 0
    for rows, directions in blocks:
        rows = np.asarray(rows)
        directions = np.asarray(directions, dtype=np.float64)
        if (rows.ndim != 1 or rows.dtype.kind not in "iu" or directions.ndim != 2
                or directions.shape[0] != len(rows) or not 1 <= directions.shape[1] < len(rows)
                or np.any(rows < 0) or np.any(rows >= size) or not np.isfinite(directions).all()):
            raise ValueError("A basis block is incompatible with its declared row support")
        basis, triangular = np.linalg.qr(directions, mode="reduced")
        singular = np.linalg.svd(triangular, compute_uv=False)
        if singular[-1] <= 1e-10 * singular[0]:
            raise ValueError("A block basis has unsupported numerical rank")
        width = basis.shape[1]
        all_rows.append(rows)
        coordinates.append(np.repeat(rows, width))
        columns.append(np.tile(np.arange(column, column + width), len(rows)))
        values.append(basis.ravel())
        column += width
    if not all_rows or not np.array_equal(np.sort(np.concatenate(all_rows)), np.arange(size)):
        raise ValueError("A global basis must bind the entire fixed row carrier exactly once")
    return sparse.csr_matrix((np.concatenate(values),
                              (np.concatenate(coordinates), np.concatenate(columns))),
                             shape=(size, column))


@dataclass(frozen=True)
class GalerkinFactor:
    lower: np.ndarray
    eigenvalue_min: float
    eigenvalue_max: float
    condition: float
    symmetry_defect: float
    factor_residual: float


def checked_gram(matrix, basis):
    """Verify FP64 rank, symmetry, positivity and a Cholesky reconstruction."""
    if basis.shape[0] != matrix.shape[0] or not 1 <= basis.shape[1] < basis.shape[0]:
        raise ValueError("Coarse basis shape is incompatible")
    gram = (basis.T @ (matrix @ basis)).toarray()
    if not np.isfinite(gram).all():
        raise ValueError("Nonfinite Galerkin Gram operator")
    scale = np.linalg.norm(gram, ord=np.inf)
    defect = np.linalg.norm(gram - gram.T, ord=np.inf) / scale if scale else float("inf")
    if defect > 256 * np.finfo(np.float64).eps:
        raise ValueError("Galerkin matrix is not symmetric to FP64 rounding scale")
    symmetric = 0.5 * (gram + gram.T)
    smallest, largest = eigvalsh(symmetric, subset_by_index=[0, 0])[0], eigvalsh(
        symmetric, subset_by_index=[gram.shape[0] - 1, gram.shape[0] - 1])[0]
    if not 0 < 1e-10 * largest < smallest:
        raise ValueError("The fixed coarse operator is near singular or indefinite")
    lower = np.linalg.cholesky(symmetric)
    residual = np.linalg.norm(lower @ lower.T - symmetric, ord=np.inf) / scale
    if residual > 256 * np.finfo(np.float64).eps:
        raise ValueError("Galerkin Cholesky failed its FP64 reconstruction")
    return GalerkinFactor(lower, float(smallest), float(largest), float(largest / smallest),
                          float(defect), float(residual))


def additive_inverse(matrix, basis, factor, *, device, cached_inverse_layout=None):
    """Construct the fixed linear SPD inverse preconditioner on the selected device."""
    diagonal = matrix.diagonal()
    if np.any(diagonal <= 0) or not np.isfinite(diagonal).all():
        raise ValueError("Jacobi term must be SPD")

    def tensor(matrix):
        rows = torch.as_tensor(matrix.indptr, dtype=torch.int32, device=device)
        columns = torch.as_tensor(matrix.indices, dtype=torch.int32, device=device)
        values = torch.as_tensor(matrix.data, dtype=torch.float64, device=device)
        return torch.sparse_csr_tensor(rows, columns, values, matrix.shape, device=device)

    z = tensor(basis.tocsr())
    zt = tensor(basis.T.tocsr())
    inverse_diagonal = torch.as_tensor(1.0 / diagonal, dtype=torch.float64, device=device)[:, None]

    if cached_inverse_layout is None:
        lower = torch.as_tensor(factor.lower, dtype=torch.float64, device=device)

        def project(block):
            coarse = torch.sparse.mm(zt, block)
            projected = torch.cholesky_solve(coarse, lower, upper=False)
            return torch.sparse.mm(z, projected)
    else:
        from vkm_world.representations.world0.batched_native_pcg import csr_matmul

        if cached_inverse_layout not in {"row", "column", "matvec_columns"}:
            raise ValueError("Unknown qualified layout for the fixed coarse inverse")
        identity = np.eye(factor.lower.shape[0])
        inverse = cho_solve((factor.lower, True), identity)
        inverse = (inverse + inverse.T) * 0.5
        gram = factor.lower @ factor.lower.T
        defect = np.linalg.norm(gram @ inverse - identity, ord=np.inf)
        if not (defect <= 1e-10 and eigvalsh(inverse, subset_by_index=[0, 0])[0] > 0):
            raise ValueError("Cached inverse failed its FP64 SPD reconstruction")
        resident_inverse = torch.as_tensor(inverse, dtype=torch.float64, device=device)

        def project(block):
            coarse = csr_matmul(zt, block, layout=cached_inverse_layout)
            projected = resident_inverse @ coarse
            return csr_matmul(z, projected, layout=cached_inverse_layout)

    def apply(block):
        if block.ndim != 2 or block.shape[0] != basis.shape[0] or block.dtype != torch.float64:
            raise ValueError("Expected FP64 column block on the fixed equilibrated carrier")
        return inverse_diagonal * block + project(block)

    return apply
