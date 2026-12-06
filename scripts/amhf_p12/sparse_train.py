"""Sparse FP64 training operators and exact optimizer-boundary checkpoints."""

from collections import OrderedDict
from pathlib import Path
import os
import random

import numpy as np
from scipy import sparse
import torch


class NonfiniteTraining(FloatingPointError):
    """A minibatch cannot be committed to the training state."""


def _csr_tensor(matrix, device):
    matrix = sparse.csr_matrix(matrix, dtype=np.float64, copy=True)
    matrix.sum_duplicates()
    matrix.sort_indices()
    if not np.isfinite(matrix.data).all():
        raise ValueError("A sparse training operator contains a nonfinite coefficient")
    index_dtype = torch.int32 if max(*matrix.shape, matrix.nnz) <= np.iinfo(np.int32).max else torch.int64
    return torch.sparse_csr_tensor(
        torch.as_tensor(matrix.indptr, dtype=index_dtype, device=device),
        torch.as_tensor(matrix.indices, dtype=index_dtype, device=device),
        torch.as_tensor(matrix.data, dtype=torch.float64, device=device),
        size=matrix.shape, check_invariants=True,
    )


class _LinearCSR(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rows, operator, adjoint):
        ctx.save_for_backward(adjoint)
        return torch.sparse.mm(operator, rows.T.contiguous()).T

    @staticmethod
    def backward(ctx, residual):
        adjoint, = ctx.saved_tensors
        return torch.sparse.mm(adjoint, residual.T.contiguous()).T, None, None


class CSRAction:
    """Frozen sparse row-batch action with an explicitly stored CSR adjoint."""

    def __init__(self, matrix, device, *, symmetric=False):
        self.matrix = _csr_tensor(matrix, device)
        if symmetric:
            if matrix.shape[0] != matrix.shape[1] or (matrix - matrix.T).nnz != 0:
                raise ValueError("Reuse of a sparse adjoint requires exact symmetry")
            self.adjoint = self.matrix
        else:
            self.adjoint = _csr_tensor(matrix.T, device)

    def __call__(self, rows):
        if rows.ndim != 2 or rows.shape[1] != self.matrix.shape[1] or rows.dtype != torch.float64:
            raise ValueError("Sparse application requires FP64 rows in the original coordinates")
        return _LinearCSR.apply(rows, self.matrix, self.adjoint)

    def transpose(self, rows):
        if rows.ndim != 2 or rows.shape[1] != self.adjoint.shape[1] or rows.dtype != torch.float64:
            raise ValueError("Sparse transpose requires FP64 rows on the output support")
        return _LinearCSR.apply(rows, self.adjoint, self.matrix)


def _matrix_if_present(value, columns, device):
    if value is None:
        return None
    if not sparse.issparse(value):
        value = sparse.csr_matrix(value)
    if value.shape[1] != columns:
        raise ValueError("Observation support and mechanical coordinates differ")
    return CSRAction(value, device)


class SparseObjective:
    """Project and measure on the original constrained system in FP64."""

    def __init__(self, decoder, *, device, goals=None, ports=None, goal_indices=None,
                 port_weights=None, weights=None, goal_floor_m=None):
        self.operator = CSRAction(decoder.matrix, device)
        self.lift_action = CSRAction(decoder.lift, device)
        self.protected = CSRAction(decoder.protected, device)
        self.cholesky = torch.tensor(decoder.lower, device=device, dtype=torch.float64)
        self.invdiag = torch.as_tensor(1. / decoder.matrix.diagonal(), device=device)
        if not (torch.isfinite(self.invdiag) & (self.invdiag > 0.)).all():
            raise ValueError("The original operator has an invalid stiffness scale")
        self.root_invdiag = self.invdiag.sqrt()
        self.protected_norm2 = float(decoder.protected.power(2).sum())
        n = decoder.matrix.shape[0]
        self.goals = _matrix_if_present(goals, n, device)
        self.ports = _matrix_if_present(ports, n, device)
        self.goal_indices = None if goal_indices is None else torch.as_tensor(goal_indices, device=device)
        self.port_weights = None if port_weights is None else torch.as_tensor(port_weights, device=device)
        self.weights = {} if weights is None else dict(weights)
        if goal_floor_m is not None and (not np.isfinite(goal_floor_m) or goal_floor_m <= 0.):
            raise ValueError("Training goal resolution must be a positive distance in metres")
        self.goal_floor_m = goal_floor_m

    def correction(self, coefficients):
        return self.complement(self.lift_action(coefficients))

    def complement(self, motion):
        effort = self.protected.transpose(self.operator(motion))
        projected = torch.cholesky_solve(effort.T.contiguous(), self.cholesky).T
        return motion - self.protected(projected)

    def protected_base(self, rhs):
        effort = self.protected.transpose(rhs)
        return self.protected(torch.cholesky_solve(effort.T.contiguous(), self.cholesky).T)

    @staticmethod
    def _ratio(numerator, denominator):
        valid = denominator > 0.
        return numerator / torch.where(valid, denominator, 1.)

    def errors(self, value, rhs, target, *, training=False):
        error = value - target
        residual = self.operator(value) - rhs
        norm2 = lambda x: x.square().sum(1)
        rhs2, target2 = norm2(rhs), norm2(target)
        energy_ref = (self.operator(target) * target).sum(1)
        zeros = torch.zeros_like(rhs2)
        surface = zeros
        if self.goals is not None:
            goal_error = self.goals(error)
            goal_target2 = norm2(self.goals(target))
            if training and self.goal_floor_m is not None:
                goal_target2 = goal_target2.clamp_min(goal_error.shape[1] * self.goal_floor_m**2)
            surface = self._ratio(norm2(goal_error), goal_target2)
        elif self.goal_indices is not None:
            surface = self._ratio(error[:, self.goal_indices].square().mean(1), target.square().mean(1))
        ports = zeros
        if self.ports is not None:
            ports = self._ratio(norm2(self.ports(error)), norm2(self.ports(target)))
        elif self.port_weights is not None:
            ports = self._ratio((error.square() * self.port_weights).sum(1),
                                (target.square() * self.port_weights).sum(1))
        return dict(
            residual=self._ratio(norm2(residual), rhs2),
            weighted_residual=self._ratio(norm2(residual * self.root_invdiag), norm2(rhs * self.root_invdiag)),
            motion=self._ratio(norm2(error), target2),
            energy=self._ratio((self.operator(error) * error).sum(1).clamp_min(0.), energy_ref),
            surface=surface, ports=ports,
            protected=self._ratio(norm2(self.protected.transpose(residual)), rhs2 * self.protected_norm2),
        )

    def loss(self, value, rhs, target):
        errors = self.errors(value, rhs, target, training=True)
        return sum(weight * errors[name] for name, weight in self.weights.items()).mean()


class ResidentCache:
    """Bound cache admission by explicit per-workset reservations."""

    def __init__(self, budget_bytes):
        if type(budget_bytes) is not int or budget_bytes <= 0:
            raise ValueError("The resident cache needs a positive byte budget")
        self.budget_bytes = budget_bytes
        self.reserved_bytes = 0
        self.evictions = 0
        self.entries = OrderedDict()

    def get(self, key, reservation, build):
        if key in self.entries:
            amount, resident = self.entries[key]
            if amount != reservation:
                raise ValueError("A resident key was rebound to a different memory reservation")
            self.entries.move_to_end(key)
            return resident
        if type(reservation) is not int or not 0 < reservation <= self.budget_bytes:
            raise MemoryError("A single sparse carrier exceeds the resident cache byte budget")
        while self.reserved_bytes + reservation > self.budget_bytes:
            _, (amount, _) = self.entries.popitem(last=False)
            self.reserved_bytes -= amount
            self.evictions += 1
        resident = build()
        self.entries[key] = reservation, resident
        self.reserved_bytes += reservation
        return resident

    def clear(self):
        self.entries.clear()
        self.reserved_bytes = 0


class NativeSparseBatch:
    """Recreate only the requested teacher rows on a certified whole-domain carrier."""

    def __init__(self, family, model, device, plan, cache, *, partition_size, goal_floor_m):
        from vkm_world.representations.world0.solver_capability import matrix_fingerprint

        self.family, self.device, self.cache = family, device, cache
        self.partition_size = partition_size
        self.goal_floor_m = goal_floor_m
        self.n = family.task_count
        digest = matrix_fingerprint(family.matrix)
        if family.capability.matrix_sha256 != digest or family.capability.system_class != "SPD" or self.n < 1:
            raise ValueError("The native sparse bank requires a qualified exact SPD operator")
        n = family.matrix.shape[0]
        self.weights = dict(plan["loss"])
        record = getattr(family, "record", {})
        self.scope = dict(carrier=getattr(family, "carrier_id", record.get("family", digest[:12])),
                          n=self.n, dofs=n,
                          operator_sha256=digest, nnz=family.matrix.nnz, dt_s=family.dt_s,
                          data_source="MANUFACTURED" if getattr(family, "manufactured", False) else "NATIVE_DERIVED",
                          full_domain=True, lazy_physical_samples=True, reference_operator="ORIGINAL_CSR",
                          train_goal_floor_m=goal_floor_m,
                          metrics_supported={"surface": getattr(family, "goals", None) is not None, "ports": False})
        if not self.scope["metrics_supported"]["surface"]:
            self.weights.pop("surface", None)
        self.weights.pop("ports", None)
        self.reservation = int(family.matrix.nnz * 64 + n * 640)
        self.model_signature = model.signature

    def workset(self, model):
        from vkm_world.representations.world0.pse_full_domain import build_full_domain

        if model.signature != self.model_signature:
            raise ValueError("Comparisons on a native workset require an explicit separately bound model")

        def build():
            case = self.family
            domain = build_full_domain(case.matrix, case.raw_addresses, protected=case.protected,
                                       coordinate_scale=case.coordinate_scale, xyz=case.xyz,
                                       history_mask=getattr(case, "history_mask", None), partition_size=self.partition_size, levels=model.signature["levels"],
                                       carrier_id=self.scope["carrier"])
            resident = domain.resident(model, device=self.device, capability=case.capability)
            frame = domain.frame(case.U, case.Q, dt_s=case.dt_s)
            goals = getattr(case, "goals", None)
            if goals is not None and goals.shape[1] != case.matrix.shape[0] and goals.shape[0] == case.matrix.shape[0]:
                goals = goals.T
            objective = SparseObjective(domain.binding.decoder, device=self.device, goals=goals, weights=self.weights,
                                        goal_floor_m=self.goal_floor_m)
            return resident, frame, objective

        key = self.scope["operator_sha256"], id(self.family), model.schema.digest
        return self.cache.get(key, self.reservation, build)

    def prepare(self, model, indices):
        carrier, frame, physics = self.workset(model)
        rows = [self.family.sample(int(i)) for i in indices.cpu().tolist()]
        rhs, teacher = [np.stack(arm) for arm in zip(*rows, strict=True)]
        if not all(np.isfinite(arr).all() for arr in (rhs, teacher)):
            raise NonfiniteTraining("A generated native teacher or load is nonfinite")
        r = torch.as_tensor(rhs, dtype=torch.float64, device=self.device)
        target = torch.as_tensor(teacher, dtype=torch.float64, device=self.device)
        base = physics.protected_base(r)
        residual = r - physics.operator(base)
        prepared = carrier.pack((frame,) * len(rows), residual.cpu().numpy(), time_step_s=self.family.dt_s)
        return carrier, prepared, target, r, base, residual, physics

    def loss(self, model, indices):
        carrier, prepared, target, rhs, base, _, physics = self.prepare(model, indices)
        value = base + physics.correction(model(carrier, prepared).double())
        return physics.loss(value, rhs, target)


def clip_fp64_gradients(model, max_norm=1.):
    """Apply one global clip with original FP32 values and FP64 norm accumulation."""
    named_gradients = [(name, parameter.grad) for name, parameter in model.named_parameters()
                       if parameter.grad is not None]
    if not named_gradients:
        raise NonfiniteTraining("Physical objective did not produce any model gradients")
    gradients = [gradient.detach() for _, gradient in named_gradients]
    component_norms = torch.stack([torch.linalg.vector_norm(gradient, dtype=torch.float64)
                                   for gradient in gradients])
    norm = torch.linalg.vector_norm(component_norms)
    norm_value = norm.item()
    if not np.isfinite(norm_value):
        bad = (~torch.isfinite(component_norms)).cpu().tolist()
        bad_names = [name for (name, _), failed in zip(named_gradients, bad, strict=True) if failed]
        raise NonfiniteTraining(f"Nonfinite parameter gradients: {', '.join(bad_names[:8])}")
    if norm_value > max_norm:
        # Two normal FP32 factors retain direction even when the combined
        # scalar would otherwise be subnormal on a CUDA execution path.
        factor = max_norm / norm_value
        if factor < np.finfo(np.float32).tiny:
            factor = factor**0.5
            torch._foreach_mul_(gradients, factor)
        torch._foreach_mul_(gradients, factor)
    return norm_value


def capture_rng(device):
    generator, values, position, has_gaussian, gaussian = np.random.get_state()
    return dict(python=random.getstate(), torch_cpu=torch.random.get_rng_state(),
                torch_cuda=torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                numpy_global=(generator, values.tolist(), position, has_gaussian, gaussian))


def restore_rng(state, device):
    random.setstate(state["python"])
    torch.random.set_rng_state(state["torch_cpu"].cpu())
    generator, values, position, gaussian, cached = state["numpy_global"]
    np.random.set_state((generator, np.asarray(values, dtype=np.uint32), position, gaussian, cached))
    cuda = state["torch_cuda"]
    if bool(cuda) != (device.type == "cuda"):
        raise ValueError("An exact optimizer restart cannot switch between CPU and CUDA")
    if cuda:
        if len(cuda) != torch.cuda.device_count():
            raise ValueError("Visible CUDA devices changed on exact restart")
        torch.cuda.set_rng_state_all([item.cpu() for item in cuda])


def epoch_schedule(sizes, seed, epoch, batch_size, accumulation):
    """Store the reproducible ragged order until the entire epoch is committed."""
    rng = np.random.default_rng(seed + epoch)
    updates = []
    for group in rng.permutation(len(sizes)):
        group = int(group)
        sample_order = rng.permutation(sizes[group]).tolist()
        batches = [sample_order[i:i+batch_size] for i in range(0, len(sample_order), batch_size)]
        updates.extend([[(group, indices) for indices in batches[i:i+accumulation]]
                        for i in range(0, len(batches), accumulation)])
    return updates, rng.bit_generator.state


def write_checkpoint(path, payload):
    path = Path(path)
    pending = path.with_suffix(".tmp")
    with pending.open("wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(path)
