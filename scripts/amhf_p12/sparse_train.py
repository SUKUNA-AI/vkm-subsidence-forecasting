"""Sparse FP64 training operators and exact optimizer-boundary checkpoints."""

from collections import OrderedDict
from pathlib import Path
import os
import random

import numpy as np
from scipy import sparse
import torch


NATIVE_CURRICULUM = "full_domain_fixed_partition_v1"
# Keep half the tasks on the inference anchor; alternate short and later PCG iterates.
NATIVE_ITERATIONS = (0, 2, 0, 6)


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

    def errors(self, value, rhs, target, *, training=False, energy_ref=None):
        error = value - target
        residual = self.operator(value) - rhs
        norm2 = lambda x: x.square().sum(1)
        rhs2, target2 = norm2(rhs), norm2(target)
        if energy_ref is None:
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

    def loss(self, value, rhs, target, *, robust_raw_residual=False):
        errors = self.errors(value, rhs, target, training=True)
        if robust_raw_residual:
            # The deployed safeguard treats these raw directions as proposals.
            # Preserve a penalty on every true residual without letting one
            # poorly scaled raw direction dominate the optimizer update.
            errors["residual"] = errors["residual"].log1p()
        return sum(weight * errors[name] for name, weight in self.weights.items()).mean()

    def paired_loss(self, raw, guarded, rhs, target):
        """One batched sparse action per physical term, with a shared teacher energy."""
        energy_ref = (self.operator(target) * target).sum(1)
        errors = self.errors(torch.cat((raw, guarded)), torch.cat((rhs, rhs)),
                             torch.cat((target, target)), training=True, energy_ref=energy_ref.repeat(2))
        raw_residual, guarded_residual = errors["residual"].chunk(2)
        errors["residual"] = torch.cat((raw_residual.log1p(), guarded_residual))
        return sum(weight * errors[name] for name, weight in self.weights.items()).mean()


@torch.no_grad()
def _mode_scales(physics, residual, fine, coarse, *, packed=False):
    """Nonnegative original-force least squares, with zero and rank-one boundaries."""
    if packed:
        images = torch.stack(physics.operator(torch.cat((fine, coarse))).chunk(2), dim=1)
    else:
        images = torch.stack((physics.operator(fine), physics.operator(coarse)), dim=1)
    norms = torch.linalg.vector_norm(images, dim=2)
    usable = (norms > 0) & torch.isfinite(norms)
    safe_norms = torch.where(usable, norms, 1.)
    units = torch.where(usable[..., None], images / safe_norms[..., None], 0.)
    u, v = units.unbind(1)
    correlation = (u * v).sum(1).clamp(-1., 1.)
    orthogonal = v - correlation[:, None] * u
    orthogonal2 = orthogonal.square().sum(1)
    right = (units * residual[:, None]).sum(2)
    first, second = right.unbind(1)
    # For normalized columns, the smaller/larger singular-value ratio is
    # sin(angle) / (1 + |cos(angle)|). Match the runtime rank threshold.
    rank_two = usable.all(1) & (orthogonal2.sqrt() > 1e-10 * (1. + correlation.abs()))
    b = (orthogonal * residual).sum(1) / torch.where(rank_two, orthogonal2, 1.)
    a = first - correlation * b
    joint = torch.stack((a, b), dim=1)
    zeros = torch.zeros_like(first)
    candidates = torch.stack((
        torch.zeros_like(right),
        torch.stack((first.clamp_min(0.), zeros), dim=1),
        torch.stack((zeros, second.clamp_min(0.)), dim=1),
        joint,
    ), dim=1)
    scales = candidates / safe_norms[:, None]
    valid = torch.isfinite(scales).all(2)
    valid[:, 3] &= rank_two & (joint > 0.).all(1)
    candidates = torch.where(valid[..., None], candidates, 0.)
    first_coeff, second_coeff = candidates.unbind(2)
    # Evaluate the explicit residual per option to avoid catastrophic
    # cancellation of the quadratic form for nearly parallel columns.
    errors = torch.stack([
        torch.linalg.vector_norm(residual - x[:, None] * u - y[:, None] * v, dim=1)
        for x, y in zip(first_coeff.unbind(1), second_coeff.unbind(1), strict=True)
    ], dim=1)
    choice = errors.masked_fill(~valid, torch.inf).argmin(1)
    return scales[torch.arange(len(choice), device=choice.device), choice]


class ResidentCache:
    """Bound cache admission by explicit per-workset reservations."""

    def __init__(self, budget_bytes):
        if type(budget_bytes) is not int or budget_bytes <= 0:
            raise ValueError("The resident cache needs a positive byte budget")
        self.budget_bytes = budget_bytes
        self.reserved_bytes = 0
        self.evictions = 0
        self.entries = OrderedDict()
        self.staging = None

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


class PinnedStaging:
    """Two bounded staging slots. CUDA events guard host reuse and device ordering."""

    def __init__(self, device, budget_bytes=64 * 1024**2):
        self.device = device
        self.capacity = budget_bytes // 16
        self.stream = torch.cuda.Stream(device=device)
        self.slots = [None, None]
        self.cursor = 0

    def copy(self, rows):
        shape = (len(rows), *rows[0].shape)
        count = int(np.prod(shape))
        if count > self.capacity:
            raise MemoryError("A native batch exceeds the bounded pinned staging slots")
        previous = self.slots[self.cursor]
        if previous is not None:
            buffer, event = previous
            event.synchronize()  # This slot's H2D only, never a device-wide synchronization.
        if previous is None or buffer.numel() < count:
            buffer = torch.empty(count, dtype=torch.float64, pin_memory=True)
            event = torch.cuda.Event()
        values = buffer[:count].view(shape)
        for destination, source in zip(values, rows, strict=True):
            destination.copy_(torch.from_numpy(source))
        with torch.cuda.stream(self.stream):
            result = values.to(device=self.device, non_blocking=True)
            event.record(self.stream)
        consumer = torch.cuda.current_stream(self.device)
        consumer.wait_event(event)
        result.record_stream(consumer)
        self.slots[self.cursor] = buffer, event
        self.cursor = (self.cursor + 1) % len(self.slots)
        return tuple(result.unbind(0))


def partition_global_action(mechanics, capability):
    """Deploy the existing Galerkin action on the carrier's coarsened unity modes."""
    from scipy import sparse
    from vkm_world.representations.world0.global_mechanics import GlobalAction

    overlap = mechanics.two_level
    _, component = mechanics.kernel_components()
    starts = np.cumsum(np.r_[0, overlap.patch_ranks[:-1]])
    # Keep disconnected components separate and bound the whole-domain Gram.
    # P12's partition order already groups nearby coordinates in each component.
    groups = np.empty(len(component), dtype=np.int64)
    column = 0
    for label in np.unique(component):
        owners = np.flatnonzero(component == label)
        ids = np.arange(len(owners)) // 32
        groups[owners] = column + ids
        column += int(ids[-1]) + 1
    if column > 1024:
        raise ValueError("Too many independent aggregates for the bounded global Galerkin action")
    aggregate = sparse.csr_matrix((np.ones(len(starts)), (np.arange(len(starts)), groups)),
                                  shape=(len(starts), column))
    packed = overlap.basis[:, starts] @ aggregate
    decoder = mechanics.decoder
    native = decoder.lift @ sparse.diags(mechanics.inverse_stiffness_root) @ packed
    return GlobalAction(decoder.matrix, capability, native)


class NativeSparseBatch:
    """Recreate only the requested teacher rows on a certified whole-domain carrier."""

    def __init__(self, family, model, device, plan, cache, *, partition_size, goal_floor_m, native_curriculum=None,
                 execution_policy="reference"):
        from vkm_world.representations.world0.solver_capability import matrix_fingerprint

        self.family, self.device, self.cache = family, device, cache
        if native_curriculum not in (None, NATIVE_CURRICULUM):
            raise ValueError("Unknown native residual curriculum")
        self.native_curriculum = native_curriculum
        self.execution_policy = execution_policy
        self.resident_hot_path = execution_policy != "reference"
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
        if self.resident_hot_path:
            self.scope["execution_policy"] = execution_policy
        if self.native_curriculum:
            self.scope.update(native_curriculum=native_curriculum, pcg_iteration_stages=NATIVE_ITERATIONS,
                              global_partition_seed=("bound" if getattr(family, "global_action", None) is not None
                                                     else "partition_galerkin_unity"))
        if not self.scope["metrics_supported"]["surface"]:
            self.weights.pop("surface", None)
        self.weights.pop("ports", None)
        self.reservation = int(family.matrix.nnz * 64 + n * 640)
        if self.native_curriculum:
            self.reservation += int(family.matrix.nnz * 16 + n * 128)
        self.model_signature = model.signature

    def workset(self, model):
        from vkm_world.representations.world0.pse_full_domain import build_full_domain

        if model.signature != self.model_signature:
            raise ValueError("Comparisons on a native workset require an explicit separately bound model")

        def build():
            case = self.family
            material = getattr(case, "material_context", None)
            context = {} if material is None else {"material_context": material}
            domain = build_full_domain(case.matrix, case.raw_addresses, protected=case.protected,
                                       coordinate_scale=case.coordinate_scale, xyz=case.xyz,
                                       history_mask=getattr(case, "history_mask", None) if material is None else None,
                                       partition_size=self.partition_size, levels=model.signature["levels"],
                                       carrier_id=self.scope["carrier"], **context)
            resident = domain.resident(model, device=self.device, capability=case.capability)
            frame = domain.frame(case.U, case.Q, dt_s=case.dt_s)
            goals = getattr(case, "goals", None)
            if goals is not None and goals.shape[1] != case.matrix.shape[0] and goals.shape[0] == case.matrix.shape[0]:
                goals = goals.T
            objective = SparseObjective(domain.binding.decoder, device=self.device, goals=goals, weights=self.weights,
                                        goal_floor_m=self.goal_floor_m)
            return resident, frame, objective, self._curriculum_operators(domain.mechanics), domain, OrderedDict()

        key = (self.scope["operator_sha256"], id(self.family), model.schema.digest, self.native_curriculum,
               self.execution_policy)
        return self.cache.get(key, self.reservation, build)

    def _curriculum_operators(self, mechanics):
        if not self.native_curriculum:
            return None
        from run_hybrid_b23 import EquilibratedPcg
        from vkm_world.representations.world0.forecast_learning import FixedPartitionSeed

        global_action = getattr(self.family, "global_action", None)
        if global_action is None:
            global_action = partition_global_action(mechanics, self.family.capability)
        seed = FixedPartitionSeed(mechanics, global_action)
        pcg = EquilibratedPcg(self.family.matrix, self.family.capability, max(NATIVE_ITERATIONS),
                              partition_mechanics=mechanics)
        return seed, pcg

    def host_rows(self, indices):
        if hasattr(self.family, "sample_batch"):
            rhs, teacher = self.family.sample_batch(indices)
        else:
            rows = [self.family.sample(int(i)) for i in indices]
            rhs, teacher = (np.stack(arm) for arm in zip(*rows, strict=True))
        if not all(np.isfinite(arr).all() for arr in (rhs, teacher)):
            raise NonfiniteTraining("A generated native teacher or load is nonfinite")
        return rhs, teacher

    def prepare(self, model, indices, *, epoch=None, host_rows=None):
        carrier, frame, physics, curriculum, domain, resident_frames = self.workset(model)
        if self.resident_hot_path and isinstance(indices, torch.Tensor) and indices.device.type != "cpu":
            raise ValueError("Resident training sample IDs must be selected on the host")
        selected = indices.tolist() if isinstance(indices, torch.Tensor) else list(indices)
        with torch.profiler.record_function("AMHF.host_examples"):
            rhs, teacher = self.host_rows(selected) if host_rows is None else host_rows
        arrays = (rhs, teacher)
        if curriculum is not None:
            seed, pcg = curriculum
            baselines = []
            for index, load in zip(selected, rhs, strict=True):
                initial = seed(load, operator_sha256=seed.operator_sha256)
                iterations = 0 if epoch is None else NATIVE_ITERATIONS[(index + epoch) % len(NATIVE_ITERATIONS)]
                if iterations:
                    trial = pcg.bounded_iterate(load, initial, iterations)
                    if pcg.last_run["status"] > 0:
                        # Recover protected work after truncation. Once PCG has
                        # converged, use the anchor rather than fitting its noise.
                        initial, _ = seed.mechanics.complement_rhs(load, trial)
                baselines.append(initial)
            arrays += (np.stack(baselines),)
        with torch.profiler.record_function("AMHF.batch_ingress"):
            if self.resident_hot_path and self.device.type == "cuda":
                if self.cache.staging is None:
                    self.cache.staging = PinnedStaging(self.device)
                transferred = self.cache.staging.copy(arrays)
            else:
                transferred = tuple(torch.as_tensor(a, dtype=torch.float64, device=self.device) for a in arrays)
        r, target = transferred[:2]
        base = transferred[2] if curriculum is not None else physics.protected_base(r)
        residual = r - physics.operator(base)
        frames = (frame,) * len(selected)
        if self.resident_hot_path:
            def staged(index):
                u, q = (self.family.sample_state(index) if self.native_curriculum and hasattr(self.family, "sample_state")
                        else (self.family.U, self.family.Q))
                is_default = u is self.family.U and q is self.family.Q
                key = None if is_default else index
                if key not in resident_frames:
                    physical = frame if is_default else domain.frame(u, q, dt_s=self.family.dt_s)
                    resident_frames[key] = carrier.stage_frame(physical, time_step_s=self.family.dt_s)
                    if len(resident_frames) > 32:
                        resident_frames.popitem(last=False)
                resident_frames.move_to_end(key)
                return resident_frames[key]

            with torch.profiler.record_function("AMHF.resident_pack"):
                prepared = carrier.pack_device(tuple(staged(index) for index in selected), residual)
            return carrier, prepared, target, r, base, residual, physics
        if self.native_curriculum and hasattr(self.family, "sample_state"):
            frames = []
            for index in selected:
                U, Q = self.family.sample_state(index)
                frames.append(frame if U is self.family.U and Q is self.family.Q
                              else domain.frame(U, Q, dt_s=self.family.dt_s))
        with torch.profiler.record_function("AMHF.reference_pack_roundtrip"):
            prepared = carrier.pack(frames, residual.cpu().numpy(), time_step_s=self.family.dt_s)
        return carrier, prepared, target, r, base, residual, physics

    def _decoded_modes(self, model, carrier, prepared, physics):
        with torch.autocast(self.device.type, dtype=torch.bfloat16,
                            enabled=self.execution_policy == "resident-bf16"):
            precision = {"neural_precision": "bf16-static"} if self.execution_policy == "resident-bf16-static" else {}
            modes = model(carrier, prepared, separate_overlap=True, **precision)
        if self.resident_hot_path:
            return physics.correction(torch.cat(modes).double()).chunk(2)
        return tuple(physics.correction(mode.double()) for mode in modes)

    def loss(self, model, indices, *, epoch=0, host_rows=None):
        carrier, prepared, target, rhs, base, residual, physics = self.prepare(model, indices, epoch=epoch,
                                                                               host_rows=host_rows)
        if not self.native_curriculum:
            return physics.loss(base + physics.correction(model(carrier, prepared).double()), rhs, target)
        fine, coarse = self._decoded_modes(model, carrier, prepared, physics)
        scales = _mode_scales(physics, residual, fine, coarse, packed=self.resident_hot_path)
        trial = fine * scales[:, 0, None] + coarse * scales[:, 1, None]
        correction_target = target - base
        if self.resident_hot_path:
            return physics.paired_loss(fine + coarse, trial, residual, correction_target)
        # Train both deployed directions and calibrated raw action. A zero
        # nonnegative step remains learnable through the raw objective.
        return .5 * (physics.loss(fine + coarse, residual, correction_target, robust_raw_residual=True)
                     + physics.loss(trial, residual, correction_target))

    @torch.no_grad()
    def selection_rows(self, model, indices):
        """Pair all development metrics with the same deterministic original-force anchor."""
        from vkm_world.representations.world0.forecast_learning import best_residual_modes, measure_seed_gain

        if not self.native_curriculum:
            raise ValueError("Full development selection requires the fixed-partition anchor")
        carrier, prepared, target, rhs, base, _, physics = self.prepare(model, indices)
        fine, coarse = self._decoded_modes(model, carrier, prepared, physics)
        matrix = self.family.matrix
        guarded, resolved = [], []
        for load, anchor, f, c in zip(rhs.cpu().numpy(), base.cpu().numpy(),
                                      fine.cpu().numpy(), coarse.cpu().numpy(), strict=True):
            update, _ = best_residual_modes(matrix, load, anchor, (f, c))
            candidate = anchor + update
            resolved.append(measure_seed_gain(matrix, load, anchor, candidate, min_gain=1e-8)["accepted"])
            guarded.append(candidate)
        result = {"resolved_gain": torch.as_tensor(resolved, dtype=torch.bool)}
        candidates = {"base": base, "raw": base + fine + coarse,
                      "guarded": torch.as_tensor(np.stack(guarded), dtype=torch.float64, device=self.device)}
        for name, value in candidates.items():
            result.update({f"{name}_{metric}": values.sqrt().cpu()
                           for metric, values in physics.errors(value, rhs, target).items()})
        if self.resident_hot_path and physics.goals is not None:
            result["guarded_surface_m"] = physics.goals(candidates["guarded"] - target).abs().amax(1).cpu()
        return result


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


def epoch_schedule(sizes, seed, epoch, batch_size, accumulation, *, native_strata=None):
    """Store the reproducible ragged order until the entire epoch is committed."""
    rng = np.random.default_rng(seed + epoch)
    updates = []
    probes = []
    for group in rng.permutation(len(sizes)):
        group = int(group)
        sample_order = rng.permutation(sizes[group]).tolist()
        if native_strata is not None and native_strata[group] is not None:
            original, predictors = native_strata[group]
            strata = [[], [], []]
            for index in sample_order:
                strata[0 if index < original else 1 if index < original + predictors else 2].append(index)
            # Start each native family with both new load types. Spread the
            # rest through its full original permutation, once per epoch.
            leading = [stratum.pop() for stratum in strata[1:] if stratum]
            new = [index for stratum in strata[1:] for index in stratum]
            rng.shuffle(new)
            sample_order = strata[0]
            for offset, index in enumerate(new, 1):
                position = offset * original // (len(new) + 1) + offset - 1
                sample_order.insert(position, index)
            starters = [leading[i:i+batch_size] for i in range(0, len(leading), batch_size)]
            probes.extend([[(group, indices) for indices in starters[i:i+accumulation]]
                           for i in range(0, len(starters), accumulation)])
        batches = [sample_order[i:i+batch_size] for i in range(0, len(sample_order), batch_size)]
        updates.extend([[(group, indices) for indices in batches[i:i+accumulation]]
                        for i in range(0, len(batches), accumulation)])
    return probes + updates, rng.bit_generator.state


def write_checkpoint(path, payload):
    path = Path(path)
    pending = path.with_suffix(".tmp")
    with pending.open("wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(path)
