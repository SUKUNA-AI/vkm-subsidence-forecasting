"""Sparse FP64 training operators and exact optimizer-boundary checkpoints."""

from collections import OrderedDict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from operator import index as integer_index
from pathlib import Path
from threading import Lock, get_ident
import os
import random

import numpy as np
from scipy import sparse
import torch

from scripts.amhf_p12.deterministic_csr import csr_rows
from scripts.amhf_p12.hp_preparation_cache import HPPreparationCache


NATIVE_CURRICULUM = "full_domain_fixed_partition_v1"
# Keep half the tasks on the inference anchor; alternate short and later PCG iterates.
NATIVE_ITERATIONS = (0, 2, 0, 6)
HP_POLICIES = ("resident-fp32-hp", "resident-bf16-static-hp")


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
    """FP64 CSR row action; CUDA uses the deterministic per-row cuSPARSE SpMV route."""

    @staticmethod
    def forward(ctx, rows, operator, adjoint):
        ctx.save_for_backward(adjoint)
        return csr_rows(operator, rows)

    @staticmethod
    def backward(ctx, residual):
        adjoint, = ctx.saved_tensors
        return csr_rows(adjoint, residual), None, None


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


def _is_c1_config(config):
    if not isinstance(config, str):
        return False
    from scripts.amhf_p12.hp_objective import C1_REVISION

    if config != C1_REVISION:
        raise ValueError("Unknown versioned HP objective")
    return True


class SparseObjective:
    """Project and measure on the original constrained system in FP64."""

    def __init__(self, decoder, *, device, goals=None, ports=None, goal_indices=None,
                 port_weights=None, weights=None, goal_floor_m=None, fast_project=False):
        self.operator = CSRAction(decoder.matrix, device)
        self.lift_action = CSRAction(decoder.lift, device)
        self.protected = CSRAction(decoder.protected, device)
        self.protected_force = (CSRAction(decoder.protected.T @ decoder.matrix, device)
                                if fast_project else None)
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
        effort = (self.protected.transpose(self.operator(motion)) if self.protected_force is None
                  else self.protected_force(motion))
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
        if energy_ref is None:
            energy_ref = (self.operator(target) * target).sum(1)
        return self._errors_from_forces(error, rhs, target, residual, self.operator(error),
                                       energy_ref, training=training)

    def _errors_from_forces(self, error, rhs, target, residual, error_force, energy_ref, *, training):
        norm2 = lambda x: x.square().sum(1)
        rhs2, target2 = norm2(rhs), norm2(target)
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
            energy=self._ratio((error_force * error).sum(1).clamp_min(0.), energy_ref),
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
        return self._paired_weighted_loss(errors)

    def _paired_weighted_loss(self, errors):
        raw_residual, guarded_residual = errors["residual"].chunk(2)
        errors["residual"] = torch.cat((raw_residual.log1p(), guarded_residual))
        return sum(weight * errors[name] for name, weight in self.weights.items()).mean()

    def protected_pair(self, fine, coarse, rhs, target, *, hp_config=None, parent_rhs=None, eligible=None,
                       goal_eligible=None):
        """Keep the original guard and reuse its FP64 actions for the requested objective."""
        c1 = _is_c1_config(hp_config)
        if goal_eligible is not None and not c1:
            raise ValueError("An explicit observation mask requires the C1 objective")
        with torch.no_grad():
            fine_force, coarse_force, target_force = self.operator(torch.cat((fine, coarse, target))).chunk(3)
            images = torch.stack((fine_force, coarse_force), dim=1)
            scales = _scales_from_images(rhs, images)
            teacher_defect = target_force - rhs
            energy_ref = (target_force * target).sum(1)

        guarded = fine * scales[:, 0, None] + coarse * scales[:, 1, None]
        values = torch.cat((fine + coarse, guarded))
        paired_target, paired_rhs = target.repeat(2, 1), rhs.repeat(2, 1)
        # Evaluate A(v - d*) directly. Both energy and residual use this action and
        # its single CSR adjoint. Neither depends on subtracting two large A images.
        error = values - paired_target
        error_force = self.operator(error)
        residual = error_force + teacher_defect.repeat(2, 1)
        with torch.no_grad():
            norm = lambda rows: torch.linalg.vector_norm(rows, dim=1)
            rhs_norm = norm(rhs).repeat(2)
            force_scale = norm(error_force) + norm(target_force).repeat(2) + rhs_norm
            sensitive = (norm(residual) <= torch.maximum(1e-10 * rhs_norm,
                         256 * torch.finfo(torch.float64).eps * force_scale))
        # Around the strict residual scale, keep the direct original-force evaluation.
        if bool(sensitive.any()):
            residual = torch.where(sensitive[:, None], self.operator(values) - paired_rhs, residual)
        if c1:
            objective = self._c1_objective(-residual, rhs, parent_rhs, target, error, error_force, energy_ref,
                                            eligible=eligible, goal_eligible=goal_eligible)
            return objective, guarded
        if hp_config is not None:
            from scripts.amhf_p12.hp_objective import hp_objective, relative_energy, relative_norm

            raw_residual, guarded_residual = (-residual).chunk(2)
            # The detached coefficients minimize the original residual on
            # their active set, not energy, motion or preweighted residual.
            raw_error = error.chunk(2)[0]
            raw_error_force = error_force.chunk(2)[0]
            if eligible is None:
                eligible = torch.ones_like(energy_ref, dtype=torch.bool)
            weighted = relative_norm(raw_residual * self.root_invdiag, rhs * self.root_invdiag,
                                     eligible=eligible)
            energy = relative_energy((raw_error * raw_error_force).sum(1), energy_ref,
                                     eligible=eligible)
            motion = relative_norm(raw_error, target, eligible=eligible)
            objective = hp_objective(raw_residual, guarded_residual, rhs, parent_rhs,
                                     weighted=weighted, energy=energy, motion=motion, goal=None,
                                     eligible=eligible, config=hp_config)
            return objective, guarded
        errors = self._errors_from_forces(error, paired_rhs, paired_target, residual, error_force,
                                         energy_ref.repeat(2), training=True)
        return self._paired_weighted_loss(errors), guarded

    def _c1_objective(self, residual, rhs, parent_rhs, target, errors, error_forces, energy_ref, *,
                      eligible, goal_eligible):
        from scripts.amhf_p12.hp_objective import c1_objective, relative_energy, relative_norm

        raw_residual, guarded_residual = residual.chunk(2)
        guarded_error = errors.chunk(2)[1]
        guarded_error_force = error_forces.chunk(2)[1]
        if eligible is None:
            eligible = torch.ones_like(energy_ref, dtype=torch.bool)
        weighted_rhs = rhs * self.root_invdiag
        weighted_raw = relative_norm(raw_residual * self.root_invdiag, weighted_rhs, eligible=eligible)
        weighted_guarded = relative_norm(guarded_residual * self.root_invdiag, weighted_rhs, eligible=eligible)
        energy = relative_energy((guarded_error * guarded_error_force).sum(1), energy_ref, eligible=eligible)
        motion = relative_norm(guarded_error, target, eligible=eligible)
        goal = None
        if goal_eligible is not None:
            if (not isinstance(goal_eligible, torch.Tensor) or goal_eligible.dtype != torch.bool
                    or goal_eligible.shape != eligible.shape or goal_eligible.device != eligible.device):
                raise ValueError("C1 observation eligibility must be a bool vector on the batch device")
            if bool((goal_eligible & ~eligible).any()):
                raise ValueError("C1 observation cannot enable an excluded supervised recipe")
            if bool(goal_eligible.any()):
                if self.goals is None:
                    raise ValueError("An active C1 observation mask requires qualified observation rows")
                goal = relative_norm(self.goals(guarded_error), self.goals(target), eligible=goal_eligible)
        return c1_objective(raw_residual, guarded_residual, rhs, parent_rhs,
                            weighted_raw=weighted_raw, weighted_guarded=weighted_guarded, guarded_energy=energy,
                            guarded_motion=motion, guarded_goal=goal, eligible=eligible)


@torch.no_grad()
def _mode_scales(physics, residual, fine, coarse, *, packed=False):
    """Nonnegative original-force least squares, with zero and rank-one boundaries."""
    if packed:
        images = torch.stack(physics.operator(torch.cat((fine, coarse))).chunk(2), dim=1)
    else:
        images = torch.stack((physics.operator(fine), physics.operator(coarse)), dim=1)
    return _scales_from_images(residual, images)


@torch.no_grad()
def _scales_from_images(residual, images):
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

    def __init__(self, budget_bytes, *, host_budget_bytes=None, hp_rows_budget_bytes=None):
        if type(budget_bytes) is not int or budget_bytes <= 0:
            raise ValueError("The resident cache needs a positive byte budget")
        self.budget_bytes = budget_bytes
        self.host_budget_bytes = budget_bytes if host_budget_bytes is None else host_budget_bytes
        if type(self.host_budget_bytes) is not int or self.host_budget_bytes <= 0:
            raise ValueError("The host cache needs a positive byte budget")
        self.reserved_bytes = 0
        self.evictions = 0
        self.entries = OrderedDict()
        self.staging = None
        self._host_lock = Lock()
        self.host_entries = OrderedDict()
        self.host_reserved_bytes = 0
        self.host_evictions = 0
        row_budget = (min(self.host_budget_bytes // 8, 64 * 1024**2)
                      if hp_rows_budget_bytes is None else hp_rows_budget_bytes)
        self.hp_preparation = HPPreparationCache(row_budget)

    def get_host(self, key, reservation, build):
        """Bound immutable CPU worksets separately from the device store."""
        if type(reservation) is not int or not 0 < reservation <= self.host_budget_bytes:
            raise MemoryError("A native mechanical workset exceeds the host cache reservation")
        with self._host_lock:
            if key in self.host_entries:
                amount, values = self.host_entries[key]
                if amount != reservation:
                    raise ValueError("A host workset key was rebound to a different memory reservation")
                self.host_entries.move_to_end(key)
                return values
            while self.host_reserved_bytes + reservation > self.host_budget_bytes:
                _, (amount, _) = self.host_entries.popitem(last=False)
                self.host_reserved_bytes -= amount
                self.host_evictions += 1
            values = build()
            self.host_entries[key] = reservation, values
            self.host_reserved_bytes += reservation
            return values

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
        with self._host_lock:
            self.host_entries.clear()
            self.host_reserved_bytes = 0
        self.hp_preparation.clear()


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


@dataclass
class _InputSlot:
    ticket: object = None
    active: bool = False
    future: Future | None = None
    consumer: torch.cuda.Stream | None = None
    pinned: torch.Tensor | None = None
    device: torch.Tensor | None = None
    copied: torch.cuda.Event | None = None
    consumed: torch.cuda.Event | None = None
    h2d_error: BaseException | None = None


@dataclass(frozen=True, eq=False)
class _NativeBatchTicket:
    slot: _InputSlot
    batch: object
    indices: tuple[int, ...]
    epoch: int | None


@dataclass(frozen=True)
class NativeDeviceRows:
    """Borrowed inputs valid until the consumer has queued the complete backward pass."""

    ticket: _NativeBatchTicket

    def for_batch(self, batch, indices, epoch):
        ticket = self.ticket
        if (not ticket.slot.active or ticket.slot.ticket is not ticket or ticket.batch is not batch
                or ticket.indices != tuple(indices) or ticket.epoch != epoch):
            raise ValueError("Prefetched inputs do not bind this active physical minibatch")
        return ticket.slot.future.result()


class NativeBatchPipeline:
    """Single-owner, ordered two-slot ingress with one host worker."""

    def __init__(self, device, budget_bytes=64 * 1024**2):
        if type(budget_bytes) is not int or budget_bytes < 16:
            raise ValueError("The pipeline requires a positive two-slot byte budget")
        self.device = torch.device(device)
        self.capacity = budget_bytes // 16
        self.stream = torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None
        self.slots = [_InputSlot(), _InputSlot()]
        self.pending = deque()
        self.owner = get_ident()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="amhf-native-curriculum")
        self.closed = False
        self.transferred_bytes = 0
        self.reused_device_slots = 0

    def _check_owner(self):
        if get_ident() != self.owner:
            raise RuntimeError("The native batch pipeline has a single controller thread")

    def _check_h2d(self):
        for slot in self.slots:
            if slot.h2d_error is not None:
                raise RuntimeError("The native copy stream has a quarantined input slot") from slot.h2d_error

    def submit(self, batch, indices, *, epoch=None):
        self._check_owner()
        if self.closed:
            raise RuntimeError("The native batch pipeline has closed")
        self._check_h2d()
        slot = next((item for item in self.slots if item.ticket is None), None)
        if slot is None:
            raise RuntimeError("Both input slots are leased")
        selected = tuple(indices)
        if not selected or any(isinstance(index, (bool, np.bool_)) for index in selected):
            raise ValueError("An input lease requires exact physical task indices")
        selected = tuple(integer_index(index) for index in selected)
        reservation = getattr(batch, "host_preparation_nbytes", None)
        if reservation is not None and reservation(len(selected)) > self.capacity * 8:
            raise MemoryError("A native minibatch exceeds the bounded input slots")
        ticket = _NativeBatchTicket(slot, batch, selected, epoch)
        slot.future = self.pool.submit(self._preload, slot, batch, selected, epoch)
        slot.ticket = ticket
        self.pending.append(ticket)
        return ticket

    def _preload(self, slot, batch, selected, epoch):
        self._check_h2d()  # A lookahead may have been queued before a worker faulted.
        with torch.profiler.record_function("AMHF.host_curriculum"):
            arrays = batch.prepare_host(selected, epoch=epoch)
        if not arrays or any(row.dtype != np.float64 or row.shape != arrays[0].shape for row in arrays):
            raise ValueError("Native minibatch staging requires identical FP64 row carriers")
        shape = (len(arrays), *arrays[0].shape)
        count = int(np.prod(shape))
        if count > self.capacity:
            raise MemoryError("A native minibatch exceeds the bounded input slots")
        if self.stream is None:
            return tuple(torch.from_numpy(row) for row in arrays)

        if slot.copied is not None:
            # DMA must release the host bytes before writes or reallocation.
            slot.copied.synchronize()
        if slot.pinned is None or slot.device is None or slot.pinned.numel() < count:
            if slot.consumed is not None:
                # The old allocation may still be read by backward.
                slot.consumed.synchronize()
            slot.pinned = slot.device = None
            slot.pinned = torch.empty(count, dtype=torch.float64, pin_memory=True)
            with torch.cuda.stream(self.stream):
                slot.device = torch.empty(count, dtype=torch.float64, device=self.device)
        elif slot.copied is not None:
            self.reused_device_slots += 1
        host = slot.pinned[:count].view(shape)
        for destination, source in zip(host, arrays, strict=True):
            destination.copy_(torch.from_numpy(source))
        try:
            with torch.profiler.record_function("AMHF.prefetched_H2D"), torch.cuda.stream(self.stream):
                if slot.consumed is not None:
                    self.stream.wait_event(slot.consumed)
                on_device = slot.device[:count].view(shape)
                on_device.copy_(host, non_blocking=True)
                copied = torch.cuda.Event()
                copied.record(self.stream)
        except BaseException as error:
            # DMA may already own the pinned bytes even if no event was
            # recorded. Drain only the copy stream, or retain both buffers.
            try:
                self.stream.synchronize()
            except BaseException as drain_error:
                slot.h2d_error = error
                error.add_note(f"Native copy stream could not be drained: {drain_error}")
            else:
                slot.copied = None
            raise
        slot.copied = copied
        self.transferred_bytes += count * 8
        return tuple(on_device.unbind(0))

    def _release(self, ticket):
        slot = ticket.slot
        if slot.h2d_error is None:
            self.pending.remove(ticket)
            slot.future = None
            slot.ticket = None

    def discard(self, ticket):
        """Cancel queued lookahead or drain its worker before returning the slot."""
        self._check_owner()
        slot = ticket.slot
        if (self.closed or not any(slot is item for item in self.slots) or slot.ticket is not ticket
                or slot.active or slot.consumer is not None):
            raise RuntimeError("Input slot cannot be discarded")
        future = slot.future
        error = None if future.cancel() or future.cancelled() else future.exception()
        self._release(ticket)
        return error

    @contextmanager
    def consume(self, ticket):
        self._check_owner()
        slot = ticket.slot
        if (self.closed or not self.pending or self.pending[0] is not ticket
                or slot.ticket is not ticket or slot.active or slot.consumer is not None):
            raise RuntimeError("Input slot is not leased to this ordered consumer")
        slot.active = True
        try:
            slot.future.result()
            if self.stream is not None:
                slot.consumer = torch.cuda.current_stream(self.device)
                slot.consumer.wait_event(slot.copied)
            yield NativeDeviceRows(ticket)
        finally:
            slot.active = False
            if slot.consumer is not None:
                # The context includes backward. A failed event record leaves
                # the slot quarantined for close rather than recycling it.
                slot.consumed = torch.cuda.Event()
                slot.consumed.record(slot.consumer)
                slot.consumer = None
            self._release(ticket)

    def close(self):
        self._check_owner()
        if self.closed and not self.slots:
            return
        if any(slot.active for slot in self.slots):
            raise RuntimeError("Exit the active input lease before closing the pipeline")
        self.closed = True
        self.pool.shutdown(wait=True, cancel_futures=True)
        if self.stream is not None:
            try:
                self.stream.synchronize()
                for slot in self.slots:
                    if slot.consumer is not None:
                        slot.consumer.synchronize()
                    elif slot.consumed is not None:
                        slot.consumed.synchronize()
            except BaseException:
                for slot in self.slots:
                    if slot.h2d_error is not None:
                        raise slot.h2d_error
                raise
        for slot in self.slots:
            slot.future = slot.ticket = slot.consumer = slot.h2d_error = None
            slot.pinned = slot.device = slot.copied = slot.consumed = None
        self.pending.clear()
        self.slots.clear()


def partition_unity_basis(mechanics):
    """Build the same bounded native basis for seed reconstruction and R3."""
    from scipy import sparse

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
    return decoder.lift @ sparse.diags(mechanics.inverse_stiffness_root) @ packed


def partition_global_action(mechanics, capability):
    """Deploy the existing Galerkin action on the carrier's coarsened unity modes."""
    from vkm_world.representations.world0.global_mechanics import GlobalAction

    return GlobalAction(mechanics.decoder.matrix, capability, partition_unity_basis(mechanics))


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
        self.explicit_stages = tuple(record.get("solver_stages", ()))
        if self.explicit_stages:
            if not self.native_curriculum or not callable(getattr(family, "sample_solver_stage", None)):
                raise ValueError("An explicit native curriculum requires its task-stage ledger")
            if any(type(stage) is not int and stage not in ("protected", "global", "local")
                   or type(stage) is int and stage not in (0, 4, 12, 24, 48) for stage in self.explicit_stages):
                raise ValueError("Unknown explicit native curriculum stage")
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
        if self.explicit_stages:
            self.scope.update(explicit_solver_stages=self.explicit_stages, untagged_parent_base="protected")
        if not self.scope["metrics_supported"]["surface"]:
            self.weights.pop("surface", None)
        self.weights.pop("ports", None)
        self.reservation = int(family.matrix.nnz * 64 + n * 640)
        if self.native_curriculum:
            self.reservation += int(family.matrix.nnz * 16 + n * 128)
        self.model_signature = model.signature
        self._host_build_lock = Lock()
        self._cpu_solver_lock = Lock()
        # This token identifies one loaded immutable operator binding. It
        # cannot collide with a rebuilt family or keep old worksets alive.
        self._hp_cache_scope = object()

    def _host_workset(self):
        from vkm_world.representations.world0.pse_full_domain import build_full_domain

        def build():
            case = self.family
            material = getattr(case, "material_context", None)
            context = {} if material is None else {"material_context": material}
            domain = build_full_domain(case.matrix, case.raw_addresses, protected=case.protected,
                                       coordinate_scale=case.coordinate_scale, xyz=case.xyz,
                                       history_mask=getattr(case, "history_mask", None) if material is None else None,
                                       partition_size=self.partition_size, levels=self.model_signature["levels"],
                                       carrier_id=self.scope["carrier"], **context)
            frame = domain.frame(case.U, case.Q, dt_s=case.dt_s)
            return domain, frame, self._curriculum_operators(domain.mechanics)

        key = (self.scope["operator_sha256"], id(self), self.native_curriculum)
        with self._host_build_lock:
            return self.cache.get_host(key, self.reservation, build)

    def workset(self, model):
        if model.signature != self.model_signature:
            raise ValueError("Comparisons on a native workset require an explicit separately bound model")

        def build():
            case = self.family
            domain, frame, curriculum = self._host_workset()
            try:
                resident = domain.resident(model, device=self.device, capability=case.capability)
            finally:
                # The device workset owns these tensors after construction.
                # Host-only worksets must not pin stale device cache entries.
                domain.binding.graph._tensor_cache.clear()
                domain.binding._port_tensors.clear()
            goals = getattr(case, "goals", None)
            if goals is not None and goals.shape[1] != case.matrix.shape[0] and goals.shape[0] == case.matrix.shape[0]:
                goals = goals.T
            objective = SparseObjective(domain.binding.decoder, device=self.device, goals=goals, weights=self.weights,
                                        goal_floor_m=self.goal_floor_m, fast_project=self.execution_policy in HP_POLICIES)
            if getattr(self, "r3_enabled", False):
                from scripts.amhf_p12.hp_r3_action import bind_balance

                if self.device.type == "cuda":
                    from vkm_world.representations.world0 import p12_cuda_native as native

                    resident._init_device_restriction()
                    if (resident._native_residual is not native.prepare_residual
                            or not native.r3_available(self.device)):
                        raise RuntimeError("R3 requires pinned native normalization and a bijective lift")
                    resident._native_residual = native.prepare_residual_r3
                bind_balance(self, resident, objective)
            return resident, frame, objective, curriculum, domain, OrderedDict()

        key = (self.scope["operator_sha256"], id(self), model.schema.digest, self.native_curriculum,
               self.execution_policy, getattr(self, "r3_enabled", False))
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
        cap = max((*NATIVE_ITERATIONS, *(stage for stage in self.explicit_stages if type(stage) is int)))
        pcg = EquilibratedPcg(self.family.matrix, self.family.capability, cap,
                              partition_mechanics=mechanics)
        return seed, pcg

    def _trial_state(self, load, index, epoch, seed, pcg):
        explicit = bool(self.explicit_stages) and epoch is not None
        if explicit:
            from vkm_world.representations.world0.forecast_learning import best_residual_line

            stage = self.family.sample_solver_stage(index)
            if isinstance(stage, bool) or (stage is not None and stage not in self.explicit_stages):
                raise ValueError("A task refers to a native stage outside the bound curriculum")
            if stage is None or isinstance(stage, str):
                mechanics = seed.mechanics
                protected, remaining = mechanics.complement_rhs(load)
                if stage in (None, "protected"):
                    return protected
                if stage == "global":
                    candidate = seed.global_action(load, operator_sha256=seed.operator_sha256)
                else:
                    candidate = protected + mechanics.local_precondition(remaining)
                projected, _ = mechanics.complement_rhs(load, candidate)
                return best_residual_line(mechanics.decoder.matrix, load, protected, projected - protected)
            iterations = stage
        else:
            iterations = 0 if epoch is None else NATIVE_ITERATIONS[(index + epoch) % len(NATIVE_ITERATIONS)]
        anchor = seed(load, operator_sha256=seed.operator_sha256)
        if not iterations:
            return anchor
        with self._cpu_solver_lock:
            trial = pcg.bounded_iterate(load, anchor, iterations)
            stopped_at_cap = pcg.last_run["status"] > 0
        if explicit or stopped_at_cap:
            # Recover exact protected work after truncation. For the legacy
            # rotating sampler, use the anchor if PCG has already converged.
            trial, _ = seed.mechanics.complement_rhs(load, trial)
            return trial
        return anchor

    def host_preparation_nbytes(self, samples):
        return samples * self.scope["dofs"] * 8 * (3 if self.native_curriculum else 2)

    def host_rows(self, indices):
        hp_data = getattr(self.family, "hp_data", None)
        if hp_data is not None:
            shape = (self.scope["dofs"],)
            rhs = np.empty((len(indices), *shape), dtype=np.float64)
            teacher = np.empty_like(rhs)
            for i, index in enumerate(indices):
                parent = self.family.sample_parent_index(index)
                key = (self._hp_cache_scope, "parent", parent)

                def load_parent():
                    rows = hp_data.sample_parent(parent)
                    if any(row.shape != shape or row.dtype != np.float64 or not np.isfinite(row).all()
                           for row in rows):
                        raise NonfiniteTraining("A bound HP teacher or load is outside finite FP64")
                    return rows

                pair = self.cache.hp_preparation.get(key, 2 * rhs[i].nbytes, load_parent)
                rhs[i], teacher[i] = pair
                del pair
            return rhs, teacher
        if hasattr(self.family, "sample_batch"):
            rhs, teacher = self.family.sample_batch(indices)
        else:
            rows = [self.family.sample(int(i)) for i in indices]
            rhs, teacher = (np.stack(arm) for arm in zip(*rows, strict=True))
        if not all(np.isfinite(arr).all() for arr in (rhs, teacher)):
            raise NonfiniteTraining("A generated native teacher or load is nonfinite")
        return rhs, teacher

    def prepare_host(self, indices, *, epoch=None, host_rows=None):
        """Resolve teachers and deterministic trial motion entirely on the host."""
        selected = tuple(indices)
        hp_scope = self.native_curriculum and getattr(self.family, "hp_data", None) is not None
        if hp_scope:
            if epoch is None:
                raise ValueError("An exact HP recipe requires an explicit epoch")
            eligible = self.family.supervised_indices()
            if any(index not in eligible for index in selected):
                raise ValueError("A physical parent is not an HP supervised recipe")
        with torch.profiler.record_function("AMHF.host_examples"):
            rhs, teacher = self.host_rows(selected) if host_rows is None else host_rows
        arrays = (rhs, teacher)
        if hp_scope:
            if host_rows is None and self.cache.hp_preparation.budget_bytes:
                return (*arrays, self._cached_hp_stage_iterates(selected, rhs, teacher, epoch))
            baselines = self._hp_stage_iterates(selected, rhs, teacher, epoch)
            return (*arrays, np.stack(baselines))
        if self.native_curriculum:
            cached = getattr(self.family, "sample_cached_iterate", None) if epoch is not None else None
            baselines = [cached(index) for index in selected] if cached else [None] * len(selected)
            if any(baseline is None for baseline in baselines):
                _, _, (seed, pcg) = self._host_workset()
                baselines = [self._trial_state(load, index, epoch, seed, pcg) if base is None else base
                             for base, index, load in zip(baselines, selected, rhs, strict=True)]
            arrays += (np.stack(baselines),)
        return arrays

    def _cached_hp_stage_iterates(self, selected, rhs, teacher, epoch):
        """Reuse only reconstructed stages. Materialized arrays stay shard-backed."""
        from scripts.amhf_p12.hp_storage import MODEL_STAGES

        baselines = np.empty_like(rhs)
        for i, index in enumerate(selected):
            _, stage, _ = self.family.hp_data.recipe(index)

            def verify():
                return tuple(self._hp_stage_iterates((index,), rhs[i:i+1], teacher[i:i+1], epoch))

            if stage is not None and "vector_row" not in stage and stage["stage"] not in MODEL_STAGES:
                key = (self._hp_cache_scope, "iterate", index, stage["iterate_sha256"])
                baselines[i], = self.cache.hp_preparation.get(key, rhs[i].nbytes, verify)
            else:
                baselines[i], = verify()
        return baselines

    def _hp_stage_iterates(self, selected, rhs, teacher, epoch):
        from scripts.amhf_p12.hp_storage import MODEL_STAGES, _stage_certificate, _vector_sha, classical_stage_trajectory

        if epoch is None:
            raise ValueError("An exact HP recipe requires an explicit epoch")
        eligible = self.family.supervised_indices()
        baselines = []
        workset = None
        trajectories = {}
        for index, load, solution in zip(selected, rhs, teacher, strict=True):
            if index not in eligible:
                raise ValueError("A physical parent is not an HP supervised recipe")
            parent, stage, _ = self.family.hp_data.recipe(index)
            if stage is None or stage["certificate"]["resolved"] is not True:
                raise ValueError("An HP recipe lacks a resolved stage certificate")
            state = self.family.sample_cached_iterate(index)
            reconstructed = state is None
            if reconstructed:
                if stage["stage"] in MODEL_STAGES:
                    raise ValueError("An HP model-generated recipe must have a materialized iterate")
                if workset is None:
                    _, _, workset = self._host_workset()
                state = self._trial_state(load, index, epoch, *workset)
                if _vector_sha(state) != stage["iterate_sha256"]:
                    if parent not in trajectories:
                        with self._cpu_solver_lock:
                            trajectories[parent] = classical_stage_trajectory(self, load)
                    state = trajectories[parent][stage["stage"]]
            label = f"{self.scope['carrier']}/{self.family.dt_s} index={index} stage={stage['stage']}"
            if (state.shape != load.shape or state.dtype != np.float64
                    or not np.isfinite(state).all() or _vector_sha(state) != stage["iterate_sha256"]):
                raise ValueError(f"{label}: the exact HP iterate differs from its stage certificate")
            if (reconstructed or getattr(self, "r3_enabled", False)) and not _stage_certificate(
                    self.family.matrix, load, solution, state)["resolved"]:
                raise ValueError(f"{label}: the reconstructed HP iterate failed original CSR closure")
            baselines.append(state)
        return baselines

    def prepare(self, model, indices, *, epoch=None, host_rows=None, device_rows=None, retain_staged_frames=False,
                defer_r31_pack=False):
        if defer_r31_pack and not (self.resident_hot_path and retain_staged_frames
                                  and getattr(self, "r31_enabled", False)):
            raise ValueError("Delayed packing requires a bound resident R3.1 stage")
        carrier, frame, physics, curriculum, domain, resident_frames = self.workset(model)
        if self.resident_hot_path and isinstance(indices, torch.Tensor) and indices.device.type != "cpu":
            raise ValueError("Resident training sample IDs must be selected on the host")
        selected = indices.tolist() if isinstance(indices, torch.Tensor) else list(indices)
        if device_rows is not None:
            if host_rows is not None:
                raise ValueError("Choose one physical input source per minibatch")
            transferred = device_rows.for_batch(self, selected, epoch)
        else:
            arrays = self.prepare_host(selected, epoch=epoch, host_rows=host_rows)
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
                parent = self.family.sample_parent_index(index) if hasattr(self.family, "sample_parent_index") else index
                u, q = (self.family.sample_state(index) if self.native_curriculum and hasattr(self.family, "sample_state")
                        else (self.family.U, self.family.Q))
                is_default = u is self.family.U and q is self.family.Q
                key = None if is_default else parent
                if key not in resident_frames:
                    physical = frame if is_default else domain.frame(u, q, dt_s=self.family.dt_s)
                    resident_frames[key] = carrier.stage_frame(physical, time_step_s=self.family.dt_s)
                    if len(resident_frames) > 32:
                        resident_frames.popitem(last=False)
                resident_frames.move_to_end(key)
                return resident_frames[key]

            with torch.profiler.record_function("AMHF.resident_pack"):
                staged_frames = tuple(staged(index) for index in selected)
                prepared = None if defer_r31_pack else carrier.pack_device(staged_frames, residual)
            result = carrier, prepared, target, r, base, residual, physics
            return (*result, staged_frames) if retain_staged_frames else result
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
            options = {}
            if self.execution_policy in ("resident-bf16-static", "resident-bf16-static-hp"):
                options["neural_precision"] = "bf16-static"
            if self.execution_policy in HP_POLICIES:
                options["fast_graph"] = True
            modes = model(carrier, prepared, separate_overlap=True, **options)
        if self.resident_hot_path:
            return physics.correction(torch.cat(modes).double()).chunk(2)
        return tuple(physics.correction(mode.double()) for mode in modes)

    def loss(self, model, indices, *, epoch=0, host_rows=None, device_rows=None, unroll_steps=0,
             reuse_actions=False, hp_config=None, hp_observer=None, hp_goal_eligible=None):
        c1 = _is_c1_config(hp_config)
        if hp_goal_eligible is not None and not c1:
            raise ValueError("An explicit observation mask requires the C1 objective")
        if hp_config is not None and (not reuse_actions or self.execution_policy != "resident-fp32-hp"):
            raise ValueError("The robust objective requires the FP32 HP sparse-action path")
        if type(unroll_steps) is not int or unroll_steps not in (0, 1, 2):
            raise ValueError("Native rollout permits zero, one or two additional corrector steps")
        if c1 and unroll_steps:
            raise ValueError("The R2 C1 objective is defined for one action")
        if unroll_steps and (self.execution_policy not in HP_POLICIES or not self.native_curriculum):
            raise ValueError("Additional native corrector steps require the HP protected curriculum")
        if reuse_actions and (self.execution_policy not in HP_POLICIES or not self.native_curriculum):
            raise ValueError("Sparse action reuse requires the HP protected curriculum")
        carrier, prepared, target, rhs, base, residual, physics, *staged = self.prepare(
            model, indices, epoch=epoch, host_rows=host_rows, device_rows=device_rows,
            retain_staged_frames=bool(unroll_steps))
        if not self.native_curriculum:
            return physics.loss(base + physics.correction(model(carrier, prepared).double()), rhs, target)
        losses = []
        for step in range(unroll_steps + 1):
            correction_target = target - base
            eligible = None
            if hp_config is not None and step:
                solved = (residual == 0.).all(dim=1) & (correction_target == 0.).all(dim=1)
                eligible = ~solved
                if not bool(eligible.any()):
                    break
            fine, coarse = self._decoded_modes(model, carrier, prepared, physics)
            if reuse_actions:
                if hp_config is None:
                    loss, trial = physics.protected_pair(fine, coarse, residual, correction_target)
                else:
                    goal_option = {} if hp_goal_eligible is None else {"goal_eligible": hp_goal_eligible}
                    objective, trial = physics.protected_pair(
                        fine, coarse, residual, correction_target, hp_config=hp_config, parent_rhs=rhs,
                        eligible=eligible, **goal_option)
                    if hp_observer is not None:
                        hp_observer(step, objective)
                    loss = objective.loss
                losses.append(loss)
            else:
                scales = _mode_scales(physics, residual, fine, coarse, packed=self.resident_hot_path)
                trial = fine * scales[:, 0, None] + coarse * scales[:, 1, None]
                if self.resident_hot_path:
                    losses.append(physics.paired_loss(fine + coarse, trial, residual, correction_target))
                else:
                    # The raw objective also trains modes whose safeguarded step is zero.
                    losses.append(.5 * (physics.loss(fine + coarse, residual, correction_target, robust_raw_residual=True)
                                        + physics.loss(trial, residual, correction_target)))
            if step < unroll_steps:
                base = base + trial.detach()
                residual = rhs - physics.operator(base)
                prepared = carrier.pack_device(staged[0], residual)
        return torch.stack(losses).mean() if unroll_steps else losses[0]

    @torch.no_grad()
    def selection_rows(self, model, indices, *, epoch=None, energy_trace=None):
        """Pair all development metrics with the same deterministic original-force anchor."""
        from vkm_world.representations.world0.forecast_learning import best_residual_modes, measure_seed_gain

        if not self.native_curriculum:
            raise ValueError("Full development selection requires the fixed-partition anchor")
        carrier, prepared, target, rhs, base, _, physics = self.prepare(model, indices, epoch=epoch)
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
        if energy_trace is not None:
            energy_trace.extend(base_energy_trace(physics, rhs, target, base))
        return result


@torch.no_grad()
def base_energy_trace(physics, rhs, target, base):
    """Diagnostic bit identity of the FP64 base-energy pipeline, one record per row.

    Recomputes the sparse actions of SparseObjective.errors after the measured
    metrics, repeats them once at the same width and once per single row.
    """
    from hashlib import sha256

    def digest(row):
        return sha256(row.detach().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]

    error = base - target
    actions = dict(A_target=physics.operator(target), A_error=physics.operator(error),
                   A_base=physics.operator(base))
    repeated = dict(A_target=physics.operator(target), A_error=physics.operator(error))
    numerator = (actions["A_error"] * error).sum(1)
    denominator = (actions["A_target"] * target).sum(1)
    records = []
    for i in range(rhs.shape[0]):
        record = {name: digest(value[i]) for name, value in
                  dict(rhs=rhs, target=target, base=base, **actions).items()}
        record.update({f"{name}_repeat_equal": bool(torch.equal(value[i], actions[name][i]))
                       for name, value in repeated.items()})
        record["A_target_width1_equal"] = bool(torch.equal(physics.operator(target[i:i + 1])[0],
                                                           actions["A_target"][i]))
        record.update(numerator=numerator[i].item().hex(), denominator=denominator[i].item().hex(),
                      width=int(rhs.shape[0]), target_stride=list(target.stride()),
                      target_offset=int(target.storage_offset()), target_align=int(target.data_ptr() % 512))
        records.append(record)
    return records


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
