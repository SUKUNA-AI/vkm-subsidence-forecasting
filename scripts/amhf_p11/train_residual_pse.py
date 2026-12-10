"""Train and independently assess the resident residual-conditioned physical operator."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict, replace
from hashlib import file_digest, sha256
from math import cos, pi
import json
import os
from pathlib import Path
import random
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter
from types import SimpleNamespace

# The R1 stage producer used one BLAS/OpenMP thread. Apply that setting in
# the child CLI before numerical libraries are imported, never in workers.
_HP_CLI = __name__ == "__main__" and any(
    arg == "--hp-prepared" or arg.startswith("--hp-prepared=") for arg in sys.argv[1:])
if _HP_CLI:
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np
from scipy import linalg, sparse
import torch

_SCRIPTS = Path(__file__).resolve().parent
sys.path[:0] = [str(_SCRIPTS), str(_SCRIPTS.parents[1]), str(_SCRIPTS.parent / "amhf_p08"), str(_SCRIPTS.parent / "amhf_p12"),
                str(_SCRIPTS.parent / "amhf_p04")]
from pse_elastic_fixture import DT_S, make_elastic_case
from selection import POLICY as FULL_DEV_POLICY, CURRICULUM, adjudicate, frontier_scores, summarize_development
from sparse_train import (NativeSparseBatch, NonfiniteTraining, ResidentCache, SparseObjective,
                          capture_rng, clip_fp64_gradients, epoch_schedule, restore_rng, write_checkpoint)
from scripts.amhf_p12.hp_checkpoint import CHECKPOINT_STEP, matches_selected_checkpoint
from scripts.amhf_p12.hp_objective import HPObjectiveConfig
from scripts.amhf_p12.hp_plan_binding import HPCheckpointCoverage, load_hp_plan
from scripts.amhf_p12.hp_schedule import REVISION as PLATEAU_REVISION, PlateauConfig, WarmupPlateau
from scripts.amhf_p12.optimizer import build_optimizer
from scripts.amhf_p12.sampling import (
    PROTECTED_TRAIN_CARRIERS, REVISION as STRATIFIED_POLICY, STAGE_REVISION,
    load_teacher_admission, stratified_epoch,
)

from vkm_world.representations.world0.global_mechanics import GlobalAction
from vkm_world.representations.world0.pse_decoder import ResidentPrecisionError
from vkm_world.representations.world0.solver_capability import CholeskyBinding, classify, matrix_fingerprint
from vkm_world.representations.world0.structured_pse import ResidentPSECarrier, UnifiedPhysicsPSE


MODEL = dict(width=24, levels=2, processor_size=2, residual_conditioned=True)
ARMS = {
    "train": ("laminated", "skew", "staggered", "slope"),
    "dev": ("twist", "pinched"),
    "independent": ("arch", "offset"),
}
SHAPES = ((2, 2, 2), (3, 2, 2), (3, 3, 2), (3, 3, 3), (4, 3, 3), (4, 4, 3))
CONTRASTS = (1., 3., 12., 50., 200., 1000., 5000., 50000.)
AMPLITUDES = (1e-10, 1e-7, 1e-4, .01, 1., 10., 100., 1000.)
METRICS = ("residual", "weighted_residual", "motion", "energy", "surface", "ports", "protected")
EXECUTION_POLICIES = ("reference", "resident-fp32", "resident-bf16", "resident-bf16-static",
                      "resident-fp32-hp", "resident-bf16-static-hp")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load_training_library(path, expected, device):
    from vkm_world.representations.world0.native_core import load_resident_ops
    from vkm_world.representations.world0.p12_cuda_native import available

    if path is None or expected is None or digest(path) != expected:
        raise ValueError("A native resident library requires its exact SHA-256")
    with ExitStack() as stack:
        if os.name == "nt":
            cuda_path = os.environ.get("CUDA_PATH")
            directories = [path.parent]
            if cuda_path:
                directories.append(Path(cuda_path) / "bin" / "x64")
            for directory in directories:
                if directory.is_dir():
                    stack.enter_context(os.add_dll_directory(str(directory)))
        load_resident_ops(path)
    if not available(device):
        raise ValueError("The bound native extension lacks the resident preparation kernel")


def put(path, data):
    pending = path.with_suffix(".tmp")
    with pending.open("w", encoding="utf-8") as stream:
        stream.write(json.dumps(data, indent=2, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(path)


def register(scale, *, independent_round=0, architecture="v3"):
    profiles = {
        "smoke": (1, 1, 1, 8),
        "development": (8, 3, 3, 32),
        "full": (16, 6, 6, 64),
    }
    counts = profiles[scale]
    split = {}
    for role_index, (role, families) in enumerate(ARMS.items()):
        group = []
        for family_index, family in enumerate(families):
            for i in range(counts[role_index]):
                seed = 261211000 + role_index * 1000000 + family_index * 100000 + i * 1000
                if role == "independent":
                    seed += 10000000 * independent_round
                group.append(dict(carrier=f"p11:{role}:{family}:{i}", family=family,
                                  shape=SHAPES[(i * 3 + family_index + i // 2 + role_index) % len(SHAPES)],
                                  contrast=CONTRASTS[(i + 2 * family_index + role_index) % len(CONTRASTS)],
                                  seed=seed, samples=list(range(seed + 1, seed + 1 + counts[-1]))))
        split[role] = group
    if architecture == "v5":
        model = {**MODEL, "full_domain": True, "odd_gated": True}
    elif architecture == "v4":
        model = {**MODEL, "full_domain": True}
    elif architecture == "v2":
        model = {"width": MODEL["width"], "levels": MODEL["levels"], "processor_size": MODEL["processor_size"],
                 "residual_scaled": True}
    else:
        model = MODEL
    result = dict(schema="amhf.p11.training/1", scope="CONSTRAINED_3D_MANUFACTURED_TET_ELASTIC_MAXWELL",
                scale=scale, seed=261211, dt_s=DT_S, sources=split, model=model,
                normalization="FP64 remaining RHS, stiffness-whitened graph direction, per-RHS amplitudes",
                loss=dict(weighted_residual=.35, residual=.35, energy=.18, motion=.07, surface=.025, ports=.025),
                split_rule="Entire independently generated topology families are disjoint, including teacher, "
                           "operator and seed identities. No observations, native applied forecast or field truth.")
    if independent_round:
        result["independent_round"] = independent_round
    if architecture != "v3":
        result["architecture"] = architecture
    return result


def source_sample(fixture, seed, index):
    frame, rhs, state_solution = fixture.sample(seed)
    if index % 4:
        rng = np.random.default_rng(seed)
        positions = fixture.vertices[fixture.free // 3]
        if index % 4 == 1:
            axis = rng.normal(size=3)
            direction = rng.normal(size=3)[fixture.free % 3]
            phase = np.pi * positions @ axis / (1. + np.linalg.norm(axis))
            forcing = np.cos(phase) * direction
        elif index % 4 == 2:
            center = positions[rng.integers(len(positions))]
            radius = np.linalg.norm(positions - center, axis=1)
            forcing = np.exp(-2. * radius**2) * rng.normal(size=3)[fixture.free % 3]
        else:
            forcing = rng.choice((-1., 1.), size=len(positions))
        # Comparable force magnitudes, with a compatible mixture of inherited
        # and independently applied signed loading on the same operator.
        forcing *= np.linalg.norm(rhs) / np.linalg.norm(forcing)
        rhs = 0.35 * rhs + forcing
    return frame, rhs, state_solution


def fixed_pcg(a, rhs, start, invdiag, steps, rtol=0.):
    """Matched batched diagonal CG with a frozen initial vector per system."""
    action_a = a if callable(a) else lambda values: values @ a
    x = start.clone()
    residual = rhs - action_a(x)
    p = residual * invdiag
    inner = (residual * p).sum(dim=1)
    iterations = torch.zeros(rhs.shape[0], dtype=torch.int64, device=rhs.device)
    limit = (rhs.square().sum(dim=1) * rtol**2) if rtol else None
    for iteration in range(steps):
        active = inner > 0.
        if limit is not None:
            active = active & (residual.square().sum(dim=1) > limit)
            if not active.any().item():
                break
        action = action_a(p)
        curvature = (p * action).sum(dim=1)
        active = active & (curvature > 0.)
        alpha = torch.where(active, inner / torch.where(active, curvature, 1.), 0.)
        x = x + alpha[:, None] * p
        residual = residual - alpha[:, None] * action
        iterations += active.to(iterations.dtype)
        projected = residual * invdiag
        next_inner = (residual * projected).sum(dim=1)
        beta = torch.where(active, next_inner / torch.where(active, inner, 1.), 0.)
        p = projected + beta[:, None] * p
        inner = torch.where(active, next_inner, 0.)
        if limit is not None and (iteration + 1) % 20 == 0:
            # Only a suspected false convergence needs a residual replacement.
            apparent = residual.square().sum(dim=1) <= limit
            actual = rhs - action_a(x)
            replace_rows = apparent & (actual.square().sum(dim=1) > limit)
            residual = torch.where(replace_rows[:,None], actual, residual)
            replacement = residual * invdiag
            p = torch.where(replace_rows[:,None], replacement, p)
            inner = torch.where(replace_rows, (replacement * residual).sum(dim=1), inner)
    return x, iterations


class PhysicalBatch:
    def __init__(self, source, model, device, plan, *, train, sparse_mode=False):
        started = perf_counter()
        is_native = "native_case" in source
        if is_native:
            from train_native_teachers import load_native_case

            fixture = load_native_case(source, model.signature["levels"])
        else:
            fixture = make_elastic_case(source)
        decoder = fixture.binding.decoder
        matrix = decoder.matrix.toarray()
        if matrix.shape[0] > 576:
            raise ValueError("Dense reference is confined to bounded manufactured fixture matrices")
        eig, modes = linalg.eigh(matrix, subset_by_index=[0, 3], check_finite=False)
        max_eig = linalg.eigvalsh(matrix, subset_by_index=[len(matrix)-1, len(matrix)-1], check_finite=False)[0]
        if is_native:
            symmetric = .5 * (matrix + matrix.T)
            lower = linalg.cholesky(symmetric, lower=True, check_finite=False)
            defect = np.linalg.norm(lower @ lower.T - matrix, ord=np.inf) / np.linalg.norm(matrix, ord=np.inf)
            certification = CholeskyBinding(
                matrix_fingerprint(decoder.matrix), sha256(lower.tobytes()).hexdigest(),
                source["full_operator_sha256"], source["native_case"]["sha256"], source["dt_s"],
                matrix.shape, float(np.min(lower.diagonal()**2) / np.max(matrix.diagonal())),
                float(defect), 5e-14)
            capability = classify(decoder.matrix, cholesky=certification, dt_s=source["dt_s"])
        else:
            capability = classify(decoder.matrix)
        if capability.system_class != "SPD" or eig[0] <= 0. or max_eig / eig[0] >= 1e12:
            raise ValueError(f"{source['carrier']}: original SPD qualification failed: {capability.proof}")
        strategy = GlobalAction(decoder.matrix, capability, modes)
        if is_native:
            frames, right, _ = zip(*(fixture.sample(seed) for seed in source["samples"]), strict=True)
            rhs = np.stack(right)
        else:
            frames, right, _ = zip(*(source_sample(fixture, seed, i)
                                     for i, seed in enumerate(source["samples"])), strict=True)
            amplitudes = np.resize(AMPLITUDES, len(right))
            rhs = np.stack(right) * amplitudes[:, None]
        factored_at = perf_counter()
        equilibration = 1. / np.sqrt(matrix.diagonal())
        symmetric = .5 * (matrix + matrix.T)
        equilibrated = symmetric * (equilibration[:, None] * equilibration[None, :])
        cholesky = linalg.cho_factor(equilibrated, lower=True, check_finite=False)
        factor_s = perf_counter() - factored_at
        def direct(load):
            return linalg.cho_solve(cholesky, (load * equilibration).T, check_finite=False).T * equilibration

        target = direct(rhs)
        teacher_error = np.full(len(rhs), np.inf)
        best = target.copy()
        magnitude = np.linalg.norm(rhs, axis=1)
        for _ in range(5):
            residual = rhs - (decoder.matrix @ target.T).T
            current = np.linalg.norm(residual, axis=1) / magnitude
            improved = current < teacher_error
            best[improved] = target[improved]
            teacher_error[improved] = current[improved]
            target += direct(residual)
        target = best
        if np.max(teacher_error) >= 1e-9:
            raise ValueError(f"{source['carrier']}: teacher relative residual {max(teacher_error):.3g} "
                             "failed the independent FP64 operator check")
        seeds = [strategy(r, operator_sha256=decoder.operator_sha256) for r in rhs]
        base, remaining = map(np.stack, zip(*(fixture.mechanics.complement_rhs(r, g)
                                             for r, g in zip(rhs, seeds, strict=True)), strict=True))
        lift, protected = decoder.lift.toarray(), decoder.protected.toarray()
        projector = lift - protected @ linalg.cho_solve(
            (decoder.lower, True), protected.T @ matrix @ lift, check_finite=False
        )
        self.started = started
        self.scope = dict(carrier=source["carrier"], family=source["family"], shape=source["shape"],
                          operator_sha256=decoder.operator_sha256, n=len(rhs), dofs=len(matrix),
                          tetrahedra=len(fixture.tetra), ports=len(fixture.binding.ports.incidences),
                          dt_s=source.get("dt_s", plan["dt_s"]), condition=float(max_eig/eig[0]), factor_s=factor_s,
                          native_principal=is_native, objective_support="local vertical modes" if is_native else
                                                                        "manufactured surface vertical modes",
                          max_teacher_residual=float(np.max(teacher_error)))
        self.capability, self.fixture, self.strategy = capability, fixture, strategy
        self.frames = tuple(replace(frame, schema_sha256=model.schema.digest) for frame in frames)
        self.remaining = remaining
        self.carriers = {}
        self.n = len(rhs)
        self.device = device
        tensor = lambda value: torch.as_tensor(np.array(value, copy=True), dtype=torch.float64, device=device)
        self.base, self.rhs, self.target = map(tensor, (base, rhs, target))
        self.invdiag = tensor(1. / np.diag(matrix))
        self.inv_root = self.invdiag.sqrt()
        self.objective = plan["loss"]
        xyz = fixture.vertices[fixture.free // 3]
        self.goals = torch.as_tensor(np.flatnonzero((fixture.free % 3 == 2) &
                                      (xyz[:, 2] >= np.quantile(xyz[:, 2], .80))), device=device)
        trace = fixture.binding.ports.trace
        self.interface_weight = tensor(np.asarray(trace.power(2).sum(axis=0)).ravel())
        self.sparse_objective = None
        if sparse_mode:
            self.sparse_objective = SparseObjective(
                decoder, device=device, goal_indices=self.goals, port_weights=self.interface_weight, weights=self.objective)
            self.a = self.sparse_objective.operator
            self.scope["device_operator_storage"] = "CSR_FP64"
        else:
            self.a, self.protected, self.projector = map(tensor, (matrix, protected, projector))
        self.jacobi = self.base + tensor((remaining @ lift / fixture.mechanics.diagonal) @ projector.T)
        self.cofactor = cholesky if not train else None
        self.equilibration = equilibration
        self.scope["prepare_s"] = perf_counter() - started

    def prepared(self, model):
        key = model.schema.digest
        if key not in self.carriers:
            carrier = ResidentPSECarrier(model.schema, self.fixture.binding, self.fixture.mechanics,
                                         device=self.device, capability=self.capability)
            frames = tuple(replace(frame, schema_sha256=key) for frame in self.frames)
            if model.schema.residual_conditioned:
                context = carrier.pack(frames, self.remaining, time_step_s=self.scope["dt_s"])
            else:
                context = carrier.pack(frames, self.remaining)
            self.carriers[key] = carrier, context
        return self.carriers[key]

    def result(self, model, indices):
        carrier, context = self.prepared(model)
        coords = model(carrier, context.select(indices)).double()
        return self.base[indices] + self.correction(coords)

    def correction(self, coefficients):
        if self.sparse_objective is not None:
            return self.sparse_objective.correction(coefficients)
        return coefficients @ self.projector.T

    def errors(self, value, indices):
        r, t = self.rhs[indices], self.target[indices]
        if self.sparse_objective is not None:
            return self.sparse_objective.errors(value, r, t)
        error = value - t
        residual = value @ self.a.T - r
        return dict(
            residual=residual.square().sum(1) / r.square().sum(1),
            weighted_residual=(residual * self.inv_root).square().sum(1) / (r * self.inv_root).square().sum(1),
            motion=error.square().sum(1) / t.square().sum(1),
            energy=(error @ self.a * error).sum(1).clamp_min(0.) / (t @ self.a * t).sum(1),
            surface=error[:, self.goals].square().mean(1) / t.square().mean(1),
            ports=(error.square() * self.interface_weight).sum(1) / (t.square() * self.interface_weight).sum(1),
            protected=(residual @ self.protected).square().sum(1) /
                      (r.square().sum(1) * self.protected.square().sum()),
        )

    def loss(self, model, indices):
        errors = self.errors(self.result(model, indices), indices)
        return sum(weight * errors[name] for name, weight in self.objective.items()).mean()

    def metrics(self, value):
        indices = torch.arange(self.n, device=self.device)
        return {key: array.sqrt().detach().cpu().numpy() for key, array in self.errors(value, indices).items()}

    def safeguarded(self, value):
        update = value - self.base
        action = self.a if callable(self.a) else lambda row: row @ self.a
        magnitude = (action(update) * update).sum(1)
        work = (update * (self.rhs - action(self.base))).sum(1)
        useful = (work > 0.) & (magnitude > 0.)
        factor = torch.where(useful, work / torch.where(useful, magnitude, 1.), 0.)
        return self.base + factor[:, None] * update

    def baseline(self, *, timed):
        started = sync_time(self.device)
        pcg4, _ = fixed_pcg(self.a, self.rhs, self.base, self.invdiag, 4)
        metrics = {"coarse_protected": self.metrics(self.base), "projected_jacobi": self.metrics(self.jacobi),
                   "pcg4": self.metrics(pcg4)}
        if timed:
            elapsed = sync_time(self.device) - started
            metrics["direct"] = self.metrics(self.target)
            rhs_cpu = self.rhs.cpu().numpy() * self.equilibration
            start = perf_counter()
            computed = linalg.cho_solve(self.cofactor, rhs_cpu.T, check_finite=False).T * self.equilibration
            ready = perf_counter() - start
            check = np.linalg.norm((self.fixture.binding.decoder.matrix @ computed.T).T
                                   - self.rhs.cpu().numpy(), axis=1) / np.linalg.norm(self.rhs.cpu().numpy(), axis=1)
            return metrics, dict(pcg4_and_assessment_wall_s=elapsed, ready_direct_cpu_wall_s=ready,
                                 ready_direct_cpu_max_original_residual=float(np.max(check)))
        return metrics, {}

    def structure(self, model):
        first, second = self.remaining[:2]
        scale = -7.5
        residuals = np.stack((first, -first, scale*first, second, first+second, np.zeros_like(first)))
        carrier, _ = self.prepared(model)
        frame = replace(self.frames[0], schema_sha256=model.schema.digest)
        if model.schema.residual_conditioned:
            data = carrier.pack((frame,)*len(residuals), residuals, time_step_s=self.scope["dt_s"])
        else:
            data = carrier.pack((frame,)*len(residuals), residuals)
        a, neg, scaled, b, joint, zero = self.correction(model(carrier, data).double())
        positive = a.norm().clamp_min(1e-100)
        return dict(zero_abs=float(zero.norm().item()), odd_relative=float(((a+neg).norm()/positive).item()),
                    homogeneity_relative=float(((scaled-scale*a).norm()/(abs(scale)*positive)).item()),
                    superposition_relative=float(((joint-a-b).norm()/(positive+b.norm())).item()))


def sync_time(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


def stats(values):
    x = np.concatenate(values)
    return dict(mean=float(np.mean(x)), p50=float(np.quantile(x,.5)), p90=float(np.quantile(x,.90)),
                p95=float(np.quantile(x,.95)), max=float(np.max(x)))


def summarize(per_operator):
    return {method: {name: stats([row[method][name] for row in per_operator])
                     for name in METRICS if all(name in row[method] for row in per_operator)}
            for method in per_operator[0]}


@torch.no_grad()
def evaluate(batches, model, batch_size, *, solve_iterations=False, comparisons=None, per_operator=None):
    results, timings, qualification = [], [], []
    model.eval()
    for batch in batches:
        if isinstance(batch, NativeSparseBatch):
            if comparisons:
                raise ValueError("Whole-domain comparisons need separately bound sparse models")
            row, runtime = evaluate_sparse(batch, model, batch_size, per_operator, solve_iterations)
            results.append(row)
            timings.append(runtime)
            qualification.append({method: {name: stats([sample]) for name, sample in values.items()}
                                  for method, values in row.items()})
            continue
        all_ids = torch.arange(batch.n, device=batch.device)
        prepared_at = sync_time(batch.device)
        batch.prepared(model)
        context_s = sync_time(batch.device) - prepared_at
        started = sync_time(batch.device)
        candidate = torch.cat([batch.result(model, ids) for ids in all_ids.split(batch_size)])
        raw_s = sync_time(batch.device) - started
        accepted = batch.safeguarded(candidate)
        baselines, baseline_runtime = batch.baseline(timed=solve_iterations)
        row = dict(baselines, learned_raw=batch.metrics(candidate), learned_guarded=batch.metrics(accepted))
        for label, comparison in (comparisons or {}).items():
            comparison.eval()
            value = torch.cat([batch.result(comparison, ids) for ids in all_ids.split(batch_size)])
            row[label] = batch.metrics(value)
        report = dict(carrier=batch.scope["carrier"], scope=batch.scope, graph_sliding_wall_s=raw_s,
                      feature_context_prepare_wall_s=context_s, rhs_count=batch.n, **baseline_runtime)
        if solve_iterations:
            started = sync_time(batch.device)
            cold, cold_it = fixed_pcg(batch.a, batch.rhs, batch.base, batch.invdiag, 512, 1e-10)
            cold_s = sync_time(batch.device) - started
            started = sync_time(batch.device)
            warm, warm_it = fixed_pcg(batch.a, batch.rhs, accepted, batch.invdiag, 512, 1e-10)
            warm_s = sync_time(batch.device) - started
            row.update(pcg_original=batch.metrics(cold), learned_warm_pcg_original=batch.metrics(warm))
            report.update(pcg_wall_s=cold_s, warm_pcg_wall_s=warm_s,
                          learned_and_warm_pcg_wall_s=raw_s+warm_s,
                          total_feature_learned_and_warm_pcg_s=context_s+raw_s+warm_s,
                          pcg_iterations=stats([cold_it.cpu().numpy()]),
                          warm_iterations=stats([warm_it.cpu().numpy()]))
            cold_ok = row["pcg_original"]["residual"] <= 1e-10
            warm_ok = row["learned_warm_pcg_original"]["residual"] <= 1e-10
            report.update(strict_cold=int(cold_ok.sum()), strict_warm=int(warm_ok.sum()),
                          same_qualified_count=int(np.sum(cold_ok & warm_ok)),
                          useful_both_count=int(np.sum(cold_ok & warm_ok &
                                                     (warm_it.cpu().numpy() < cold_it.cpu().numpy()))),
                          structural_response=batch.structure(model))
        results.append(row)
        timings.append(report)
        qualification.append({method: {name: stats([values[name]]) for name in METRICS}
                              for method, values in row.items()})
    return summarize(results), timings, qualification


@torch.no_grad()
def evaluate_full_development(batches, model, batch_size):
    model.eval()
    families = []
    for batch in batches:
        rows = []
        for indices in torch.arange(batch.n).split(batch_size):
            columns = {key: value.detach().cpu().tolist()
                       for key, value in batch.selection_rows(model, indices).items()}
            rows.extend(dict(index=index, **dict(zip(columns, values, strict=True)))
                        for index, *values in zip(indices.tolist(), *columns.values(), strict=True))
        families.append(dict(operator_sha256=batch.scope["operator_sha256"], carrier=batch.scope["carrier"],
                             task_count=batch.n, tasks=rows))
    return summarize_development(families)


def evaluate_sparse(batch, model, batch_size, limit, solve_iterations):
    results = {}
    start = sync_time(batch.device)
    count = batch.n if limit is None else min(limit, batch.n)
    if count < 1:
        raise ValueError("Sparse evaluation requires at least one frozen task")
    timings = dict(preparation_s=0., learned_raw_s=0., energy_safeguard_s=0., pcg4_s=0.,
                   cold_pcg_s=0., learned_pcg_s=0., block_jacobi_cpu_s=0., overlap_ablated_s=0.)
    iteration_counts = {"cold": [], "learned": []}
    for sub in torch.arange(count).split(batch_size):
        at = sync_time(batch.device)
        carrier, prepared, target, rhs, base, residual, physics = batch.prepare(model, sub)
        timings["preparation_s"] += sync_time(batch.device) - at
        at = sync_time(batch.device)
        prediction = base + physics.correction(model(carrier, prepared).double())
        timings["learned_raw_s"] += sync_time(batch.device) - at
        symmetric = lambda value: .5 * (physics.operator(value) + physics.operator.transpose(value))
        at = sync_time(batch.device)
        update = prediction - base
        energy = (physics.operator(update) * update).sum(1)
        work = (residual * update).sum(1)
        positive = (energy > 0.) & (work > 0.)
        alpha = torch.where(positive, work / torch.where(positive, energy, 1.), 0.)
        guarded = base + alpha[:, None] * update
        timings["energy_safeguard_s"] += sync_time(batch.device) - at
        diag = physics.lift_action.transpose(residual) / torch.as_tensor(
            carrier.blocks.diagonal.copy(), device=batch.device)
        jacobi = base + physics.correction(diag)
        at = sync_time(batch.device)
        pcg4, _ = fixed_pcg(symmetric, rhs, base, physics.invdiag, 4)
        timings["pcg4_s"] += sync_time(batch.device) - at
        arms = dict(coarse_protected=base, projected_jacobi=jacobi,
                    pcg4=pcg4, learned_raw=prediction, learned_guarded=guarded)
        if solve_iterations:
            at = sync_time(batch.device)
            cold, cold_count = fixed_pcg(symmetric, rhs, base, physics.invdiag, 512, 1e-10)
            timings["cold_pcg_s"] += sync_time(batch.device) - at
            at = sync_time(batch.device)
            warm, warm_count = fixed_pcg(symmetric, rhs, guarded, physics.invdiag, 512, 1e-10)
            timings["learned_pcg_s"] += sync_time(batch.device) - at
            iteration_counts["cold"].append(cold_count.cpu().numpy())
            iteration_counts["learned"].append(warm_count.cpu().numpy())
            at = sync_time(batch.device)
            local = np.stack([carrier.blocks.local_precondition(row) for row in residual.cpu().numpy()])
            block = base + physics.complement(torch.as_tensor(local, device=batch.device))
            timings["block_jacobi_cpu_s"] += sync_time(batch.device) - at
            at = sync_time(batch.device)
            ablated = base + physics.correction(model(carrier, prepared, ablate_overlap=True).double())
            timings["overlap_ablated_s"] += sync_time(batch.device) - at
            arms.update(reference=target, pcg_original=cold, learned_warm_pcg_original=warm,
                        projected_block_jacobi=block, learned_without_overlap=ablated)
        for label, value in arms.items():
            trial = physics.errors(value, rhs, target)
            if not all(torch.isfinite(error).all() for error in trial.values()):
                raise NonfiniteTraining("Sparse numerical evaluation produced a nonfinite metric")
            metrics = results.setdefault(label, {})
            for key, error in trial.items():
                if batch.scope["metrics_supported"].get(key, True):
                    metrics.setdefault(key, []).append(error.sqrt().cpu().numpy())
    elapsed = sync_time(batch.device) - start
    flattened = {label: {key: np.concatenate(rows) for key, rows in metrics.items()} for label, metrics in results.items()}
    runtime = dict(carrier=batch.scope["carrier"], scope=batch.scope, rhs_count=count,
                   numerical_assessment_s=elapsed, cache_reservations_bytes=batch.cache.reserved_bytes,
                   cache_evictions=batch.cache.evictions)
    if solve_iterations:
        cold_ok = flattened["pcg_original"]["residual"] <= 1e-10
        learned_ok = flattened["learned_warm_pcg_original"]["residual"] <= 1e-10
        both = cold_ok & learned_ok
        runtime.update(timings, cold_original_residual_pass=int(cold_ok.sum()),
            learned_original_residual_pass=int(learned_ok.sum()), both_original_residual_pass=int(both.sum()),
            learned_reduces_iterations=int((both & (np.concatenate(iteration_counts["learned"]) <
                                                   np.concatenate(iteration_counts["cold"]))).sum()),
            iterations={label: stats(values) for label, values in iteration_counts.items()},
            reference_solve_timing_available=False, includes_physical_acceptance=False)
    return flattened, runtime


def _manufactured_family(source, plan):
    fixture = make_elastic_case(source)
    decoder = fixture.binding.decoder
    xyz = fixture.vertices[fixture.free // 3]
    top = np.flatnonzero((fixture.free % 3 == 2) & (xyz[:, 2] >= np.quantile(xyz[:, 2], .80)))
    goals = sparse.csr_matrix((np.ones(len(top)), (np.arange(len(top)), top)), shape=(len(top), len(xyz)))
    frame = fixture.sample(source["samples"][0])[0]
    u, q = np.zeros(len(xyz)), np.zeros(len(xyz))
    u[fixture.raw_owned] = frame.physical.rows["local_U"].source.values
    q[fixture.q_rows] = frame.physical.rows["local_Q"].source.values
    matrix = decoder.matrix.toarray()
    lower = linalg.cholesky((matrix + matrix.T) * 0.5, lower=True, check_finite=False)
    witness = CholeskyBinding(matrix_fingerprint(decoder.matrix), sha256(lower.tobytes()).hexdigest(),
        matrix_fingerprint(decoder.matrix), sha256(repr(source).encode()).hexdigest(), plan["dt_s"], matrix.shape,
        float(np.min(lower.diagonal()**2) / np.max(matrix.diagonal())),
        float(np.linalg.norm(lower @ lower.T - matrix, ord=np.inf) / np.linalg.norm(matrix, ord=np.inf)), 5e-14)

    def sample(index):
        _, rhs, _ = source_sample(fixture, source["samples"][index], index)
        rhs = rhs * AMPLITUDES[index % len(AMPLITUDES)]
        return rhs, linalg.cho_solve((lower, True), rhs, check_finite=False)

    return SimpleNamespace(matrix=decoder.matrix, raw_addresses=fixture.free, coordinate_scale=np.ones(len(xyz)),
        xyz=xyz, U=u, Q=q, dt_s=plan["dt_s"], task_count=len(source["samples"]),
        protected=decoder.protected, goals=goals, sample=sample,
        capability=classify(decoder.matrix, cholesky=witness, dt_s=plan["dt_s"]),
        carrier_id=source["carrier"], manufactured=True, history_mask=fixture.coordinate_rates > 0.,
        sample_class=lambda _: "manufactured")


def _native_families(path, split, *, operator_keys=None):
    if path is None:
        return []
    from native_bank import load_family

    families = load_family(path, split, operator_keys=operator_keys)
    if families is None:
        return []
    return [families] if hasattr(families, "matrix") else list(families)


def evaluate_r2_reference(model_options, model, incumbent_path, batches, batch_size, device):
    """Evaluate the immutable incumbent in an independent model under its own route.

    deepcopy(model) inside the active route copies the patched forward closures,
    which still read the trained model's parameters. A fresh instance of the
    same architecture gets its own production route instead. Global RNG and the
    trained model are left unchanged.
    """
    from scripts.amhf_p12.hp_gradient_route import production_gradient_route

    rng = capture_rng(device)
    try:
        reference = UnifiedPhysicsPSE(**model_options).to(device)
        if reference.signature != model.signature or reference.schema.manifest() != model.schema.manifest():
            raise ValueError("The R2 B08 reference architecture differs from the trained model")
        original = torch.load(incumbent_path, map_location="cpu", weights_only=True)
        if original["signature"] != model.signature or original["schema"] != model.schema.manifest():
            raise ValueError("The R2 evaluation incumbent does not match the model architecture")
        reference.load_state_dict(original["model"], strict=True)
        with production_gradient_route(reference):
            return evaluate_full_development(batches, reference, batch_size)
    finally:
        restore_rng(rng, device)


def plain_metadata(value):
    """Plain JSON copy of service metadata stored in a weights_only checkpoint."""
    return json.loads(json.dumps(value, allow_nan=False))


def terminal_control(dev_metrics, *, r2, full_dev):
    """Epoch-end control summary for the monitor schema actually evaluated.

    The R2 numerical monitor reports guarded usefulness; the full-development
    adjudication reports resolved usefulness. A missing metric raises KeyError.
    """
    if r2:
        return {"frozen_tasks": dev_metrics["task_count"],
                "guarded_useful_count": dev_metrics["guarded_useful_count"],
                "guarded_useful_fraction": dev_metrics["guarded_useful_fraction"]}
    if full_dev:
        return {"frozen_tasks": dev_metrics["task_count"],
                "resolved_useful_count": dev_metrics["resolved_useful_count"]}
    return {"pcg4_weighted_dev": dev_metrics["pcg4"]["weighted_residual"]["p50"]}


def build_groups(plan, model, device, roles, native_sources=(), *, args=None):
    if plan["model"].get("full_domain"):
        if native_sources:
            raise ValueError("Full-domain weights need the P12 whole-domain bank, separate from principal teachers")
        from native_hook import PROTECTED_GOAL_TOLERANCE_M

        # Host worksets are immutable CPU builds; their budget is independent of VRAM.
        cache = ResidentCache(args.cache_bytes, host_budget_bytes=getattr(args, "host_cache_bytes", None))
        groups = {}
        for name in roles:
            development_bank = getattr(args, "hp_development_bank", None)
            if name == "dev" and development_bank is not None:
                exact = _native_families(development_bank, "dev", operator_keys={("B08", 1972350)})
                if len(exact) != 1 or exact[0].task_count != 32:
                    raise ValueError("The fixed HP regression set requires all 32 B08 DEVELOPMENT tasks")
            else:
                exact = _native_families(args.bank, name)
            if name == "train" and any(family.record["family"] in PROTECTED_TRAIN_CARRIERS for family in exact):
                raise ValueError("Protected B08, B20 and B23 native carriers are excluded from training")
            if args.bank and name != "dev" and not exact:
                raise ValueError(f"The full-domain bank declares no {name} family")
            if not exact:
                exact = [_manufactured_family(source, plan) for source in plan["sources"][name]]
            elif name == "train" and getattr(args, "manufactured_train_groups", 0):
                requested = args.manufactured_train_groups
                if requested > len(plan["sources"][name]):
                    raise ValueError("The fixed plan does not contain the requested manufactured groups")
                exact += [_manufactured_family(source, plan) for source in plan["sources"][name][:requested]]
            groups[name] = [
                NativeSparseBatch(family, model, device, plan, cache, partition_size=(
                    min(args.partition_size, max(1, family.matrix.shape[0] // 8))
                    if getattr(family, "manufactured", False) else args.partition_size),
                    goal_floor_m=PROTECTED_GOAL_TOLERANCE_M, **(
                        {"native_curriculum": CURRICULUM}
                        if getattr(args, "selection_policy", None) == FULL_DEV_POLICY else {}),
                    execution_policy=getattr(args, "execution_policy", "reference"))
                for family in exact
            ]
    else:
        if getattr(args, "bank", None):
            raise ValueError("A P12 whole-domain bank requires a v4 plan")
        groups = {name: [PhysicalBatch(source, model, device, plan, train=(name == "train"),
                                       sparse_mode=getattr(args, "sparse", False))
                         for source in [*plan["sources"][name], *(native_sources if name == "train" else ())]]
                  for name in roles}
    prior = set()
    for group in groups.values():
        fingerprints = {batch.scope["operator_sha256"] for batch in group}
        if fingerprints.intersection(prior):
            raise ValueError("Duplicate operators crossed a frozen training split")
        prior.update(fingerprints)
    return groups


def stop_requested():
    stop_file = os.environ.get("P03_STOP_FILE")
    deadline = os.environ.get("P03_JOB_DEADLINE_UNIX_S")
    if stop_file and Path(stop_file).exists():
        return True
    if deadline:
        from time import time
        return time() + 8. >= float(deadline)
    return False


def flat_development_window(history, limit):
    if not limit or len(history) < limit:
        return None
    window = history[-limit:]
    if any(row["epoch"] <= 1 or row["best"] for row in window):
        return None
    scores = [row["selection"]["score"] for row in window]
    relative_spread = (max(scores) - min(scores)) / max(abs(float(np.median(scores))), 1e-12)
    if relative_spread < .002:
        return dict(full_development_checks=limit, relative_spread=relative_spread,
                    first_step=window[0]["step"], last_step=window[-1]["step"])
    return None


def device_check(name):
    device = torch.device(name)
    if device.type == "cuda":
        leased = any(os.environ.get(key) == "ACTIVE" for key in ("P11_CUDA_LEASE", "P12_CUDA_LEASE"))
        if not leased or torch.cuda.get_device_capability(device) != (12, 0):
            raise ValueError("GPU mode requires the host lease on the qualified SM120 board")
        torch.cuda.reset_peak_memory_stats(device)
    return device


def peaks(device):
    return dict(allocated_bytes=torch.cuda.max_memory_allocated(device),
                reserved_bytes=torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else {}


def check_bank(args):
    if args.bank is None:
        if args.bank_sha256 is not None:
            raise ValueError("An input bank digest requires --bank")
        return None
    bank_sha = digest(args.bank)
    if bank_sha != args.bank_sha256:
        raise ValueError("Whole-domain training or evaluation requires the exact separately pinned bank digest")
    return bank_sha


def migrate_selection_metric(checkpoint, requested, checkpoint_sha):
    previous = checkpoint["run_config"]
    prior_contract = {key: value for key, value in requested.items() if key != "selection_metric"}
    if requested.get("selection_metric") != "residual" or previous != prior_contract:
        raise ValueError("Exact restart requires identical optimizer, data and graph configuration")
    report = checkpoint["report"]
    incumbent_step = report.get("selected_optimizer_step")
    incumbent_sha = report.get("selected_checkpoint_sha256")
    from_best = checkpoint["best"]
    if incumbent_sha is None and incumbent_step is None and from_best == float("inf"):
        new_best = float("inf")
    else:
        rows = [row for row in report.get("development_steps", ()) if row["step"] == incumbent_step and row["best"]]
        if not incumbent_sha or len(rows) != 1 or not 0 < incumbent_step <= checkpoint["cursor"]["completed_steps"]:
            raise ValueError("Prior selected development score is not uniquely bound to the saved optimizer step")
        previous_metrics = rows[0]["development"]["learned_raw"]
        new_best = previous_metrics["residual"]["p50"]
        if not np.isfinite(new_best) or previous_metrics["weighted_residual"]["p50"] != from_best:
            raise ValueError("The selected incumbent's original residual or weighted provenance is invalid")
    return new_best, dict(from_metric="learned_raw.weighted_residual.p50", to_metric="learned_raw.residual.p50",
                          checkpoint_sha256=checkpoint_sha, step=checkpoint["cursor"]["completed_steps"],
                          incumbent_step=incumbent_step, incumbent_sha256=incumbent_sha,
                          prior_best=None if not np.isfinite(from_best) else from_best,
                          migrated_best=None if not np.isfinite(new_best) else new_best)


def train(args, plan, model, device):
    started = monotonic()
    out = args.output
    plan_hash = digest(args.plan)
    native_sha = None
    native_sources = ()
    if args.native_bank:
        native_sha = digest(args.native_bank)
        native = json.loads(args.native_bank.read_bytes())
        if (native_sha != args.native_bank_sha256 or native["status"] != "SCOPED_PASS"
                or native["training_only"] is not True or native["no_B23_or_future_physical_or_field_data"] is not True):
            raise ValueError("An exact eligible native-derived training bank is required")
        native_sources = native["sources"]
    bank_sha = check_bank(args)
    full_dev = getattr(args, "selection_policy", None) == FULL_DEV_POLICY
    execution_policy = getattr(args, "execution_policy", "reference")
    optimizer_route = getattr(args, "optimizer_route", None)
    sampler_policy = getattr(args, "sampler_policy", None)
    burst_updates = getattr(args, "burst_updates", 64)
    manufactured = getattr(args, "manufactured_train_groups", 0)
    teacher_admission = getattr(args, "teacher_admission", None)
    teacher_admission_sha = getattr(args, "teacher_admission_sha256", None)
    warmup_steps = getattr(args, "warmup_steps", 0)
    min_lr_ratio = getattr(args, "min_lr_ratio", 0.)
    stale_validation_limit = getattr(args, "stale_validation_limit", 0)
    plateau_schedule = getattr(args, "plateau_schedule", False)
    hp_prepared = getattr(args, "hp_prepared", None)
    hp_prepared_sha = getattr(args, "hp_prepared_sha256", None)
    hp_dev = getattr(args, "hp_development_bank", None)
    hp_dev_sha = getattr(args, "hp_development_bank_sha256", None)
    hp_data_only = getattr(args, "hp_data_only", False)
    hp_config = HPObjectiveConfig() if getattr(args, "hp_objective", False) else None
    r2_path = getattr(args, "r2_contract", None)
    r2_sha = getattr(args, "r2_contract_sha256", None)
    calibration_index = getattr(args, "r2_calibration_groups", None)
    calibration_index_sha = getattr(args, "r2_calibration_groups_sha256", None)
    vjp_route = getattr(args, "r2_vjp_route", None)
    vjp_four_proof = getattr(args, "r2_vjp_four_proof", None)
    vjp_four_proof_sha = getattr(args, "r2_vjp_four_proof_sha256", None)
    monitor_repeat = getattr(args, "r2_monitor_repeat", False)
    runtime_benchmark = getattr(args, "r2_runtime_benchmark", False)
    if (bool(calibration_index) != bool(calibration_index_sha)
            or calibration_index and (not r2_path or not hp_data_only)):
        raise ValueError("R2 gradient calibration requires a pinned group index and data-only execution")
    if ((vjp_route is None) != (vjp_four_proof is None)
            or (vjp_route is None) != (vjp_four_proof_sha is None)
            or vjp_route and (not calibration_index or runtime_benchmark)):
        raise ValueError("Full R2 VJP calibration requires its route, four-group proof and separate calibration mode")
    if monitor_repeat and (not r2_path or not hp_data_only or calibration_index):
        raise ValueError("R2 monitor repetition is a separate data-only check")
    if runtime_benchmark and not calibration_index:
        raise ValueError("R2 runtime benchmarking requires the pinned FIT group index")
    r2 = None
    reuse_actions = getattr(args, "reuse_actions", False)
    unroll_steps = getattr(args, "unroll_steps", 0)
    mechanical_prefetch = getattr(args, "prefetch_policy", None) == "mechanical"
    odd_gated = getattr(model, "odd_gated", False)
    hp = execution_policy.endswith("-hp")
    optimized = execution_policy != "reference"
    if r2_path or r2_sha:
        from scripts.amhf_p12.hp_objective import C1_REVISION
        from scripts.amhf_p12.hp_r2_contract import load_run_contract

        if (not r2_path or not r2_sha or not hp_prepared or not hp_prepared_sha or hp_config is not None
                or plateau_schedule or unroll_steps or warmup_steps or min_lr_ratio or stale_validation_limit
                or args.initial_checkpoint or args.initial_checkpoint_sha256
                or getattr(args, "incumbent_checkpoint", None) or getattr(args, "incumbent_checkpoint_sha256", None)):
            raise ValueError("R2 requires the C1 single-action contract and independent checkpoint roles")
        r2 = load_run_contract(r2_path, r2_sha, data_only=hp_data_only)
        prepared_pin = r2["prepared_training_plan"]
        if Path(prepared_pin["path"]).resolve() != hp_prepared.resolve() or prepared_pin["sha256"] != hp_prepared_sha:
            raise ValueError("R2 prepared TRAIN plan differs from the single-run contract")
        if (args.batch_size, args.accumulation) != (2, 4):
            raise ValueError("R2 requires microbatch two and accumulation four")
        if not hp_data_only and (optimizer_route != "adamw-tuned" or not reuse_actions
                                 or device.type != "cuda" or os.getenv("P12_CUDA_LEASE") != "ACTIVE"
                                 or args.output.resolve() != Path(r2["run_directory"]).resolve()
                                 or args.max_steps != r2["max_optimizer_updates"]):
            raise ValueError("R2 can advance only the one qualified AdamW run under the shared GPU lease")
        hp_config = C1_REVISION
    if plateau_schedule and (not full_dev or execution_policy != "resident-fp32-hp"
                             or optimizer_route not in ("adamw-tuned", "soap-adamw")
                             or stale_validation_limit):
        raise ValueError("The plateau schedule requires an FP32 HP optimizer route and a single stop policy")
    if getattr(args, "bank", None) is not None:
        from scripts.amhf_p12.native_bank import HP_SCHEMA
        if json.loads(args.bank.read_bytes()).get("schema") == HP_SCHEMA and not hp_prepared:
            raise ValueError("An HP v4 TRAIN bank requires its exact prepared plan; legacy sampling is disabled")
    if any((hp_prepared, hp_prepared_sha, hp_dev, hp_dev_sha, hp_data_only, hp_config)):
        if (not hp_prepared or not hp_prepared_sha or not hp_dev or not hp_dev_sha or not bank_sha
                or not full_dev or execution_policy != "resident-fp32-hp" or args.epochs != 1
                or sampler_policy or teacher_admission or manufactured or native_sources):
            raise ValueError("The HP plan requires an exact bank and B08 pin, one fixed TRAIN window, and no legacy sampler")
        if digest(hp_dev) != hp_dev_sha:
            raise ValueError("The exact B08 DEVELOPMENT bank changed")
        if hp_data_only and args.resume:
            raise ValueError("HP data-only validation does not resume a training checkpoint")
        if not hp_data_only and (not (r2 or plateau_schedule) or hp_config is None or not reuse_actions
                                 or not getattr(args, "hp_real_updates_go", False)):
            raise ValueError("HP optimizer updates require the qualified objective, schedule and separate owner GO")
    if optimized and not full_dev:
        raise ValueError("Resident precision policies require the whole-domain native curriculum")
    if (sampler_policy or warmup_steps or optimizer_route or unroll_steps or mechanical_prefetch or odd_gated
            or manufactured or min_lr_ratio or reuse_actions or stale_validation_limit) and not full_dev:
        raise ValueError("HP optimization routes require full-bank selection and an exact incumbent")
    if (unroll_steps or mechanical_prefetch or reuse_actions) and not hp:
        raise ValueError("Mechanical prefetch and residual unroll require an explicit HP policy")
    if bool(teacher_admission) != bool(teacher_admission_sha) or teacher_admission and not sampler_policy:
        raise ValueError("The exact teacher admission requires its SHA and the stratified native sampler")
    if warmup_steps < 0 or warmup_steps and (not args.schedule_steps or warmup_steps >= args.schedule_steps):
        raise ValueError("The fixed scheduler horizon must exceed a nonnegative warmup")
    if not 0. <= min_lr_ratio < 1.:
        raise ValueError("The scheduler floor must be a fraction in [0, 1)")
    if stale_validation_limit != 0 and stale_validation_limit < 2:
        raise ValueError("Stagnation requires repeated full development measurements")
    if execution_policy.startswith("resident-bf16") and (
        device.type != "cuda" or not torch.cuda.is_bf16_supported(including_emulation=False)
    ):
        raise ValueError("BF16 neural execution requires device-native BF16 support")
    initial_sha = digest(args.initial_checkpoint) if args.initial_checkpoint else None
    incumbent_source = getattr(args, "incumbent_checkpoint", None)
    incumbent_pin = getattr(args, "incumbent_checkpoint_sha256", None)
    if hp_prepared and (incumbent_source or incumbent_pin):
        raise ValueError("The exact HP selected checkpoint is also the immutable incumbent")
    distinct_warm = incumbent_pin is not None and incumbent_pin != initial_sha
    if bool(incumbent_source) != bool(incumbent_pin) or incumbent_source and not full_dev:
        raise ValueError("A separate frozen incumbent requires its exact SHA and full development selection")
    if incumbent_source and digest(incumbent_source) != incumbent_pin:
        raise ValueError("The separate frozen incumbent changed")
    if full_dev:
        if not (bank_sha and plan["model"].get("full_domain")):
            raise ValueError("Full development selection requires an exact P12 whole-domain bank")
        if args.eval_per_operator is not None or args.skip_initial_evaluation:
            raise ValueError("Full development selection requires all tasks and the incumbent evaluation")
        if r2 is None and (not args.validate_every or not args.schedule_steps):
            raise ValueError("Full development selection requires periodic validation and a fixed scheduler horizon")
        if args.resume and (args.initial_checkpoint or args.initial_checkpoint_sha256 or incumbent_source):
            raise ValueError("Resume uses the already pinned and evaluated incumbent")
        if r2 is None and not args.resume and (not initial_sha or initial_sha != args.initial_checkpoint_sha256):
            raise ValueError("Pin the exact existing P12 selected checkpoint before any optimizer step")
    if hp_prepared and not args.resume and r2 is None:
        saved = torch.load(args.initial_checkpoint, map_location="cpu", weights_only=True)
        if (not matches_selected_checkpoint(initial_sha) or
                saved["cursor"].get("completed_steps") != CHECKPOINT_STEP or saved["plan_sha256"] != plan_hash
                or saved["signature"] != model.signature or saved["schema"] != model.schema.manifest()):
            raise ValueError("The HP plan requires the immutable v4 incumbent at step 28160 and its original plan")
    if r2 is not None:
        from scripts.amhf_p12.hp_r2_initialization import load_initialization

        init_pin = r2["training_initialization"]
        initial_sha = init_pin["sha256"]
        initialization = load_initialization(init_pin["path"], initial_sha, plan, plan_hash,
                                             model_seed=r2["model_seed"], sampler_seed=r2["sampler_seed"])
        if not args.resume:
            model.load_state_dict(initialization["model"], strict=True)
    if args.resume is None:
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
    elif not out.is_dir():
        raise ValueError("Resume must use the existing checkpoint's run directory")
    build_start = monotonic()
    roles = ("train",) if calibration_index or monitor_repeat else ("train", "dev")
    data = build_groups(plan, model, device, roles, native_sources, args=args)
    group_build_s = monotonic() - build_start
    if full_dev and "dev" in roles and [batch.scope["carrier"] for batch in data["dev"]] != ["B08"]:
        raise ValueError("P12 selection must use the exact B08 development family")
    hp_plan = None
    if hp_prepared:
        producer_sha = (r2["bank_producer_checkpoint_sha256"] if r2 is not None
                        else digest(out / "incumbent.pt") if args.resume else initial_sha)
        hp_plan = load_hp_plan(hp_prepared, hp_prepared_sha, bank_sha256=bank_sha,
                               incumbent_sha256=producer_sha, bank_path=args.bank,
                               batch_size=args.batch_size, accumulation=args.accumulation,
                               resolve_family=lambda group: data["train"][group].family,
                               **({"sampler_seed": r2["sampler_seed"]} if r2 is not None else {}))
    monitor = None
    if r2 is not None:
        from scripts.amhf_p12.hp_r2_monitor import bind_monitor, load_monitor

        monitor_pin = r2["numerical_monitor"]
        document = load_monitor(monitor_pin["path"], monitor_sha256=monitor_pin["sha256"],
                                bank_path=args.bank, bank_sha256=bank_sha)
        monitor = bind_monitor(document, data["train"], hp_plan)
        if not hp_data_only and r2["max_optimizer_updates"] != len(hp_plan.order):
            raise ValueError("The R2 TRAIN plan length must match the single-run optimizer update budget")
    if calibration_index:
        payload = calibration_index.read_bytes()
        if sha256(payload).hexdigest() != calibration_index_sha:
            raise ValueError("R2 calibration group index SHA-256 differs")
        choices = json.loads(payload)
        if (choices["schema"] != "amhf.cold-r2.preflight-group-index/2"
                or choices["source_plan_sha256"] != hp_plan.plan_sha256
                or choices["monitor_sha256"] != r2["numerical_monitor"]["sha256"]
                or choices["weights_or_development_used"] is not False or choices["schedule_changed"] is not False):
            raise ValueError("R2 calibration groups do not match the fixed TRAIN and monitor split")
        plan_bytes = hp_plan.plan_path.read_bytes()
        if sha256(plan_bytes).hexdigest() != hp_plan.plan_sha256:
            raise ValueError("R2 plan changed before binding calibration groups")
        window = json.loads(plan_bytes)["window"]
        group_indices = [row["update_index"] for row in choices["groups"]]
        for row, index in zip(choices["groups"], group_indices, strict=True):
            if type(index) is not int or not 0 <= index < len(window):
                raise ValueError("R2 calibration group index is outside the pinned schedule")
            batch_sizes = [len(batch["indices"]) for batch in window[index]]
            encoded = json.dumps(window[index], sort_keys=True, ensure_ascii=False,
                                 separators=(",", ":"), allow_nan=False) + "\n"
            if (sha256(encoded.encode()).hexdigest() != row["whole_group_sha256"]
                    or batch_sizes != row["microbatch_sizes"] or sum(batch_sizes) != row["presentations"]):
                raise ValueError("R2 calibration group differs from the exact published group")
        if runtime_benchmark:
            from scripts.amhf_p12.hp_r2_runtime_benchmark import run_r2_runtime_benchmark

            def report_runtime_group(row):
                print(json.dumps({key: row[key] for key in ("plan_group_index", "operator_id")}), flush=True)

            proof = run_r2_runtime_benchmark(model, data["train"], hp_plan, monitor,
                initialization_tensor_sha256=initialization["tensor_sha256"], group_indices=group_indices,
                expected_plan_sha256=hp_plan.plan_sha256, group_index_sha256=calibration_index_sha,
                should_stop=stop_requested, on_group=report_runtime_group)
            proof.update(training_initialization_sha256=initial_sha,
                         prepared_training_plan_sha256=hp_plan.prepared_sha256, r2_contract_sha256=r2_sha)
            out.mkdir(parents=True, exist_ok=False)
            put(out / "RUNTIME_BENCHMARK.json", proof)
            return

        if vjp_route:
            from scripts.amhf_p12.hp_r2_full_vjp import run_full_vjp as run_r2_gradient_calibration
            vjp_evidence = dict(four_proof_path=vjp_four_proof, four_proof_sha256=vjp_four_proof_sha)
        else:
            from scripts.amhf_p12.hp_r2_fixed_vjp_loader import run_fixed_vjp as run_r2_gradient_calibration
            vjp_evidence = {}
        from scripts.amhf_p12.optimizer import build_cold_adamw

        optimizer, _ = build_cold_adamw(model, lr=1e-5, fused=False)
        out.mkdir(parents=True, exist_ok=False)

        def report_calibration_group(row):
            print(json.dumps({key: row[key] for key in ("selection_position", "plan_group_index", "route",
                                                        "parameter_closure_relative") if key in row}), flush=True)

        proof = run_r2_gradient_calibration(model, data["train"], hp_plan, monitor, optimizer,
            initialization_tensor_sha256=initialization["tensor_sha256"],
            group_indices=group_indices, expected_plan_sha256=hp_plan.plan_sha256,
            group_index_sha256=calibration_index_sha, term_probe_groups=tuple(range(64)),
            should_stop=stop_requested, on_group=report_calibration_group, **vjp_evidence)
        proof.update(training_initialization_sha256=initial_sha,
                     prepared_training_plan_sha256=hp_plan.prepared_sha256,
                     r2_contract_sha256=r2_sha, device=str(device))
        put(out / "GRADIENT_CALIBRATION.json", proof)
        return
    if monitor_repeat:
        from scripts.amhf_p12.hp_gradient_route import production_gradient_route
        from scripts.amhf_p12.hp_r2_monitor import (
            ANCHOR_TOLERANCE, METRIC_KEYS, evaluate_monitor, monitor_anchor_mismatches, score_monitor,
        )

        runs = []
        # The monitor evaluates the same forward function as calibration and training.
        with production_gradient_route(model) as route:
            action = route["action"]
            monitor_route = route["identity"]
            for _ in range(2):
                if stop_requested():
                    break
                start = monotonic()
                snapshot = evaluate_monitor(monitor, model, batch_size=args.batch_size, energy_trace=True)
                runs.append(dict(snapshot=snapshot, seconds=monotonic() - start))
            cached_plans = action.summary()
        deltas, anchor_mismatches = {}, []
        stable = len(runs) == 2
        if stable:
            left, right = (run["snapshot"] for run in runs)
            anchor_mismatches = monitor_anchor_mismatches(right, left)
            stable = not anchor_mismatches
            if stable:
                score_monitor(right, left)
            pairs = list(zip(left["rows"], right["rows"], strict=True))
            for key in METRIC_KEYS:
                if key == "resolved_gain":
                    deltas[key] = sum(a[key] != b[key] for a, b in pairs)
                    stable &= deltas[key] == 0
                else:
                    deltas[key] = max(abs(a[key] - b[key]) for a, b in pairs)
                    stable &= all(abs(a[key] - b[key]) <= ANCHOR_TOLERANCE * max(abs(a[key]), abs(b[key]))
                                  for a, b in pairs)
        out.mkdir(parents=True, exist_ok=False)
        put(out / "MONITOR_REPEAT.json", dict(status="R2_MONITOR_REPEAT_PASS" if stable else "R2_MONITOR_REPEAT_OPEN",
            optimizer_updates=0, maximum_deltas=deltas, anchor_mismatch_count=len(anchor_mismatches),
            anchor_mismatches=anchor_mismatches, fixed_graph_cache_limit=8,
            fixed_graph_cache_final=cached_plans, runs=runs, initialization_sha256=initial_sha,
            gradient_route=monitor_route,
            prepared_training_plan_sha256=hp_plan.prepared_sha256,
            numerical_monitor_sha256=r2["numerical_monitor"]["sha256"], r2_contract_sha256=r2_sha, device=str(device)))
        return
    if hp_data_only:
        verify_started = monotonic()
        inspected = {}
        for update in hp_plan.order:
            for group, ids in update:
                batch = data["train"][group]
                _, _, baselines = batch.prepare_host(ids, epoch=1)
                measured = inspected.setdefault(group, dict(group=group, stages=0, bytes=0))
                measured["stages"] += len(baselines)
                measured["bytes"] += baselines.nbytes
        out.mkdir(parents=True, exist_ok=False)
        put(out / "TRAINING.json", dict(status="HP_DATA_ONLY_VERIFIED", optimizer_updates=0,
            bank_sha256=bank_sha, development_sha256=hp_dev_sha, prepared_sha256=hp_prepared_sha,
            schedule_sha256=hp_plan.schedule_sha256, inspected=list(inspected.values()), coverage=hp_plan.coverage_at(0),
            verified_updates=len(hp_plan.order), verified_presentations=sum(row["stages"] for row in inspected.values()),
            group_build_s=group_build_s, plan_prepare_s=monotonic() - verify_started,
            **(dict(r2_contract_sha256=r2_sha, training_initialization_sha256=initial_sha,
                    bank_producer_checkpoint_sha256=r2["bank_producer_checkpoint_sha256"],
                    numerical_monitor_sha256=r2["numerical_monitor"]["sha256"])
               if r2 is not None else {})))
        return
    coverage_projection = HPCheckpointCoverage.from_plan(hp_plan, out)
    fused = optimized and device.type == "cuda"
    if r2 is not None:
        from scripts.amhf_p12.optimizer import build_cold_adamw

        if coverage_projection is None:
            raise ValueError("R2 requires an empty pinned coverage seed for its single run")
        optimizer, optimizer_manifest = build_cold_adamw(model, lr=args.learning_rate, fused=fused,
                                                          clip_norm=r2["clip_norm"])
    elif optimizer_route:
        optimizer, optimizer_manifest = build_optimizer(model, optimizer_route, lr=args.learning_rate,
                                                        weight_decay=1e-4, fused=fused)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4,
                                      **({"fused": True} if fused else {}))
        optimizer_manifest = None
    if r2 is not None:
        from scripts.amhf_p12.hp_schedule import CoverageGatedAdaptivePlateau, CoveragePlateauConfig
        from scripts.amhf_p12.optimizer import ADAMW_PROFILES

        schedule_config = CoveragePlateauConfig(peak_lr=args.learning_rate,
                                               evaluation_interval=r2["monitor_every_presentations"])
        scales = tuple(ADAMW_PROFILES[row["role"]][0] for row in optimizer_manifest["groups"])
        scheduler = CoverageGatedAdaptivePlateau(optimizer, schedule_config, group_lr_scales=scales)
    elif plateau_schedule:
        schedule_config = PlateauConfig(warmup_steps, min_lr_ratio or .125)
        scheduler = WarmupPlateau(optimizer, schedule_config)
    elif full_dev:
        def fixed_cosine(step):
            if warmup_steps and step < warmup_steps:
                return (step + 1) / warmup_steps
            fraction = min((step - warmup_steps) / (args.schedule_steps - warmup_steps), 1.)
            return min_lr_ratio + (1. - min_lr_ratio) * .5 * (1. + cos(pi * fraction))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, fixed_cosine)
    else:
        scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.schedule_steps)
                     if args.schedule_steps else torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.))
    run_config = dict(batch_size=args.batch_size, accumulation=args.accumulation, learning_rate=args.learning_rate,
                      device=str(device), sparse=args.sparse, partition_size=args.partition_size,
                      evaluation_cap=args.eval_per_operator, schedule_steps=args.schedule_steps,
                      validate_every=args.validate_every, bank_sha256=bank_sha)
    selection_metric = "residual" if plan["model"].get("full_domain") else "weighted_residual"
    if plan["model"].get("full_domain"):
        run_config["selection_metric"] = selection_metric
        run_config["objective_revision"] = "PHYSICAL_GOAL_RESOLUTION_FP64_GRADIENT_NORM"
    if full_dev:
        selection_metric = FULL_DEV_POLICY
        run_config.update(selection_metric=selection_metric, native_curriculum=CURRICULUM,
                          objective_revision="GUARDED_ORIGINAL_RESIDUAL_WITH_ROBUST_RAW_AUXILIARY",
                          scheduler_revision="fixed_cosine_clamped", sampler_revision="native_load_strata_v1")
        if distinct_warm:
            run_config["initial_selection_revision"] = "qualified_warm_v1"
    if optimized:
        run_config.update(execution_policy=execution_policy, resident_revision="FP64_PHYSICS_V1",
                          batch_ingress="double_buffer_pinned" if device.type == "cuda" else "host",
                          optimizer_revision="fused_adamw" if device.type == "cuda" else "adamw",
                          pareto_policy="typical_stability_mechanics_v1")
    if getattr(args, "native_library", None) is not None:
        run_config["native_library_sha256"] = args.native_library_sha256
    if sampler_policy:
        run_config.update(sampler_revision=sampler_policy, burst_updates=burst_updates)
    if manufactured:
        run_config["manufactured_train_groups"] = manufactured
    if teacher_admission:
        run_config["teacher_admission_sha256"] = teacher_admission_sha
    if warmup_steps:
        run_config.update(warmup_steps=warmup_steps, scheduler_revision="linear_warmup_cosine_fixed")
    if min_lr_ratio:
        run_config.update(min_lr_ratio=min_lr_ratio, scheduler_revision="linear_warmup_cosine_positive_floor")
    if stale_validation_limit:
        run_config["stale_validation_limit"] = stale_validation_limit
    if plateau_schedule:
        run_config.update(scheduler_revision=PLATEAU_REVISION, scheduler=asdict(schedule_config),
                          accumulation_revision="sample_mean_v1")
    if reuse_actions:
        run_config["reuse_actions"] = True
    if optimizer_manifest is not None:
        run_config.update(optimizer_revision=optimizer_route, optimizer=optimizer_manifest)
    if mechanical_prefetch:
        run_config["batch_ingress"] = "bounded_mechanical_prefetch"
    if unroll_steps:
        run_config.update(unroll_steps=unroll_steps,
                          objective_revision="GUARDED_TRUE_RESIDUAL_DETACHED_UNROLL")
    if hp_plan is not None:
        run_config.update(hp_prepared_sha256=hp_plan.prepared_sha256, hp_plan_sha256=hp_plan.plan_sha256,
                          hp_audit_sha256=hp_plan.audit_sha256, hp_schedule_sha256=hp_plan.schedule_sha256,
                          development_bank_sha256=hp_dev_sha, sampler_revision="fixed_hp_plan_v1",
                          reconstruction_revision="R1_CLASSICAL_SINGLE_BLAS_THREAD",
                          objective_revision="HP_FP64_PSEUDO_HUBER_V1",
                          hp_objective=asdict(hp_config) if r2 is None else hp_config)
    if r2 is not None:
        run_config.update(r2_contract_sha256=r2_sha, training_initialization_sha256=initial_sha,
                          model_seed=r2["model_seed"], sampler_seed=r2["sampler_seed"],
                          bank_producer_checkpoint_sha256=r2["bank_producer_checkpoint_sha256"],
                          evaluation_incumbent_sha256=r2["evaluation_incumbent"]["sha256"],
                          numerical_monitor_sha256=r2["numerical_monitor"]["sha256"],
                          evaluation_sparse_action=r2["evaluation_sparse_action"],
                          objective_revision=hp_config, scheduler=asdict(schedule_config),
                          scheduler_revision=scheduler.state_dict()["revision"],
                          accumulation_revision="sample_mean_v1")
    if coverage_projection is not None:
        run_config.update(coverage_projection.configuration())
    result_path = out / "TRAINING.json"
    terminal_stop = out / "R2_TERMINAL_STOP.json"
    if r2 is not None and args.resume and terminal_stop.is_file():
        stopped = json.loads(terminal_stop.read_bytes())
        if stopped.get("r2_contract_sha256") != r2_sha:
            raise ValueError("R2 terminal receipt belongs to a different contract")
        raise ValueError(f"R2 reached its terminal state: {stopped['status']}")
    incumbent_path = out / "incumbent.pt"
    incumbent_receipt = out / "incumbent.json"
    staged_incumbent_receipt = out / ".incumbent_pending.json"
    warm_path = out / "warm_initialization.pt"
    initialization_path = out / "INITIALIZATION.pt"
    warm_receipt = out / "warm_initialization.json"
    staged_warm_receipt = out / ".warm_initialization_pending.json"
    last_path = out / "last.pt"
    selected_path = out / "selected.pt"
    staged_path = out / ".selection_pending.pt"
    best = 1. if full_dev and r2 is None else float("inf")
    completed_epoch = 0
    sizes = [group.n for group in data["train"]]
    native_strata = [] if full_dev else None
    task_classes = eligible_indices = None
    if sampler_policy:
        teacher_groups = (load_teacher_admission(teacher_admission, teacher_admission_sha, bank_sha)
                          if teacher_admission else {})
        admitted_groups = set()
        task_classes, eligible_indices = [], []
        for batch in data["train"]:
            family = batch.family
            typed = bool(getattr(batch, "explicit_stages", ()))
            indices = list(range(family.record["parent_tasks"] if typed else 0, batch.n))
            if teacher_admission and not getattr(family, "manufactured", False):
                key = family.record["family"], family.dt_s, batch.scope["operator_sha256"]
                if not typed or key not in teacher_groups or key in admitted_groups:
                    raise ValueError("Teacher admission does not cover the exact train operator")
                count, allowed = teacher_groups[key]
                if count != family.record["parent_tasks"]:
                    raise ValueError("Teacher admission changed the parent task population")
                admitted_groups.add(key)
                indices = [index for index in indices if family.sample_parent_index(index) in allowed]
            classes = []
            for index in indices:
                if sampler_policy == STAGE_REVISION:
                    stage = family.sample_solver_stage(index) if typed else "raw"
                    parent = family.sample_parent_index(index) if typed else index
                    classes.append((stage, family.sample_class(parent)))
                    continue
                # The exact teacher parent is already represented by its
                # protected-stage companion. Count that companion by load type.
                logical = (family.sample_parent_index(index)
                           if typed and family.sample_solver_stage(index) == "protected" else index)
                classes.append(family.sample_class(logical))
            eligible_indices.append(indices)
            task_classes.append(classes)
        if admitted_groups != set(teacher_groups):
            raise ValueError("Teacher admission contains a foreign operator")
    if full_dev:
        for batch in data["train"]:
            original = getattr(batch.family, "record", {}).get("original_tasks", batch.n)
            predictor = getattr(batch.family, "predictor_u", None)
            n_predictor = 0 if predictor is None else len(predictor)
            native_strata.append((original, n_predictor) if original < batch.n else None)

    def cursor_at(epoch, steps):
        if hp_plan is not None:
            order = hp_plan.order if epoch == 1 else ()
            sampler = dict(revision="fixed_hp_plan_v1", schedule_sha256=hp_plan.schedule_sha256)
        elif task_classes is None:
            order, sampler = epoch_schedule(sizes, plan["seed"], epoch, args.batch_size, args.accumulation,
                                            native_strata=native_strata)
        else:
            order, sampler = stratified_epoch(task_classes, plan["seed"], epoch, args.batch_size,
                                              args.accumulation, burst_updates=burst_updates,
                                              eligible_indices=eligible_indices, revision=sampler_policy)
        return dict(epoch=epoch, next_update=0, completed_steps=steps, loss_sum=0., loss_count=0,
                    sampler_order=order, sampler_state=sampler)

    cursor = cursor_at(1, 0)
    legacy_resume = False
    selection_migration = None
    if args.resume:
        if args.resume.resolve() != last_path.resolve():
            raise ValueError("Continue from last.pt in its existing run directory")
        resume_sha = digest(args.resume) if coverage_projection is not None else None
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        if resume_sha is not None and digest(args.resume) != resume_sha:
            raise ValueError("The exact last.pt changed while opening its coverage boundary")
        if (checkpoint["signature"] != model.signature or checkpoint["schema"] != model.schema.manifest()
                or checkpoint["plan_sha256"] != plan_hash or checkpoint.get("native_bank_sha256") != native_sha):
            raise ValueError("Resume checkpoint changed model configuration or data")
        legacy_resume = "run_config" not in checkpoint
        if legacy_resume and (args.bank or plan["model"].get("full_domain") or args.sparse or args.schedule_steps
                              or args.validate_every):
            raise ValueError("Legacy epoch checkpoints can only continue the original dense training configuration")
        completed_epoch, best = checkpoint["epoch"], checkpoint["best"]
        if full_dev and r2 is None:
            prior_report = checkpoint["report"]
            distinct_warm = (prior_report["incumbent"]["checkpoint_sha256"] !=
                             prior_report["initial_checkpoint_sha256"])
            if distinct_warm:
                run_config["initial_selection_revision"] = "qualified_warm_v1"
        if not legacy_resume and checkpoint["run_config"] != run_config:
            if full_dev:
                raise ValueError("Full development resume must retain the exact plan, bank, policy and scheduler")
            best, selection_migration = migrate_selection_metric(checkpoint, run_config, digest(args.resume))
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if legacy_resume:
            report = json.loads(result_path.read_bytes())
            if not report["epochs"] or report["epochs"][-1]["epoch"] != completed_epoch:
                raise ValueError("Legacy optimizer checkpoint disagrees with the completed epochs in its receipt")
            cursor = cursor_at(completed_epoch + 1, sum(row["optimizer_steps"] for row in report["epochs"]))
            report.update(run_config=run_config, development_steps=[], legacy_rng_restart_qualified=False)
        else:
            scheduler.load_state_dict(checkpoint["scheduler"])
            cursor = checkpoint["cursor"]
            if cursor["epoch"] != completed_epoch + 1:
                raise ValueError("Checkpoint sampler loop and committed epoch disagree")
            expected = cursor_at(cursor["epoch"], cursor["completed_steps"])
            if any(cursor[key] != expected[key] for key in ("sampler_order", "sampler_state")):
                raise ValueError("The checkpoint sampler does not match the operator task population")
            if not 0 <= cursor["next_update"] <= len(cursor["sampler_order"]):
                raise ValueError("Checkpoint optimizer cursor is outside the sampler")
            if (plateau_schedule or r2 is not None) and scheduler.updates != cursor["completed_steps"]:
                raise ValueError("The checkpoint optimizer and schedule updates disagree")
            if hp_plan is not None:
                bound_cursor = hp_plan.restore_cursor(checkpoint.get("hp_plan_cursor"))
                offset = cursor["next_update"] if cursor["epoch"] == 1 else len(hp_plan.order)
                if bound_cursor.next_update != offset or offset != cursor["completed_steps"]:
                    raise ValueError("The optimizer and exact HP committed prefix disagree")
            report = checkpoint["report"]
            if selection_migration is not None:
                report.update(run_config=run_config, selection_migration=selection_migration)
            restore_rng(checkpoint["rng"], device)
        if full_dev:
            frozen = report["incumbent"]
            if not incumbent_path.is_file() or digest(incumbent_path) != frozen["checkpoint_sha256"]:
                raise ValueError("The original immutable incumbent checkpoint is missing or changed")
            if r2 is not None and (not initialization_path.is_file() or digest(initialization_path) != initial_sha
                                   or frozen["checkpoint_sha256"] != r2["evaluation_incumbent"]["sha256"]):
                raise ValueError("R2 resume changed the immutable initialization or evaluation incumbent")
            if distinct_warm and (not warm_path.is_file() or digest(warm_path) != report["initial_checkpoint_sha256"]):
                raise ValueError("The immutable P12 warm initialization checkpoint is missing or changed")
            if r2 is None and cursor["completed_steps"] > 0 and (
                frozen["development"] is None or frozen.get("receipt_sha256") is None
                or report.get("selected_checkpoint_sha256") is None
                or distinct_warm and report.get("warm_development_receipt_sha256") is None
            ):
                raise ValueError("Optimizer resume has no committed full-bank incumbent")
            if r2 is not None and cursor["completed_steps"] > 0 and report.get("initial_monitor") is None:
                raise ValueError("R2 resume has no initial numerical monitor anchor")
        if coverage_projection is not None:
            coverage_projection.recover(last_path, resume_sha, checkpoint)
    else:
        report = dict(status="RUNNING", plan_sha256=plan_hash, requested_epochs=args.epochs,
                      parameters=sum(p.numel() for p in model.parameters()), device=str(device),
                      torch_version=str(torch.__version__), torch_cuda=torch.version.cuda,
                      native_bank_sha256=native_sha, full_domain_bank_sha256=bank_sha, run_config=run_config,
                      initial_checkpoint_sha256=initial_sha, group_build_s=group_build_s,
                      scopes={role: [b.scope for b in items] for role, items in data.items()}, initial=None, epochs=[], development_steps=[])

    durable_step = cursor["completed_steps"]
    committed_progress = None

    def snapshot_progress():
        snapshot = report.copy()
        for key in ("incumbent", "pareto"):
            if key in snapshot:
                snapshot[key] = snapshot[key].copy()
        return snapshot, len(report["epochs"]), len(report["development_steps"])

    def checkpoint_at(path, *, project_coverage=False):
        hp_commit = {}
        if hp_plan is not None:
            hp_commit["hp_plan_cursor"] = hp_plan.cursor(cursor["completed_steps"]).as_dict()
        if project_coverage and coverage_projection is not None:
            hp_commit.update(coverage_projection.checkpoint_fields(cursor["completed_steps"]))
        write_checkpoint(path, dict(schema=model.schema.manifest(), signature=model.signature, model=model.state_dict(),
            optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), epoch=completed_epoch, best=best,
            plan_sha256=plan_hash, native_bank_sha256=native_sha, run_config=run_config, cursor=cursor,
            rng=capture_rng(device), report=report, **hp_commit))
        return hp_commit

    def publish_initial_boundary():
        parent = out.parent
        parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=f".{out.name}-initial-", dir=parent.resolve()) as directory:
            staging = Path(directory)
            if r2 is not None:
                for pin, name in ((r2["training_initialization"], initialization_path.name),
                                  (r2["evaluation_incumbent"], incumbent_path.name)):
                    destination = staging / name
                    copyfile(pin["path"], destination)
                    with destination.open("rb+") as stream:
                        os.fsync(stream.fileno())
                    if digest(destination) != pin["sha256"]:
                        raise ValueError("R2 checkpoint changed during exact role registration")
                random.setstate(initialization["rng_python"])
                np.random.set_state(initialization["rng_numpy"])
                torch.set_rng_state(initialization["rng_torch_cpu"])
                torch.cuda.manual_seed(r2["model_seed"])
                report["incumbent"] = dict(checkpoint=incumbent_path.name,
                    checkpoint_sha256=r2["evaluation_incumbent"]["sha256"],
                    source_optimizer_step=CHECKPOINT_STEP, development=None)
                report["training_initialization"] = dict(checkpoint=initialization_path.name,
                    checkpoint_sha256=initial_sha, source_optimizer_step=0,
                    tensor_sha256=initialization["tensor_sha256"])
            elif args.initial_checkpoint:
                source = args.initial_checkpoint
                if full_dev:
                    copied = staging / incumbent_path.name
                    frozen_sha = incumbent_pin or initial_sha
                    copyfile(incumbent_source or source, copied)
                    with copied.open("rb+") as stream:
                        os.fsync(stream.fileno())
                    if digest(copied) != frozen_sha:
                        raise ValueError("The frozen incumbent changed during registration")
                    if frozen_sha == initial_sha:
                        source = copied
                    else:
                        source = staging / warm_path.name
                        copyfile(args.initial_checkpoint, source)
                        with source.open("rb+") as stream:
                            os.fsync(stream.fileno())
                pinned = torch.load(source, map_location="cpu", weights_only=True)
                if full_dev and digest(source) != initial_sha:
                    raise ValueError("The warm initialization changed during registration")
                if distinct_warm and (pinned["signature"] != model.signature or
                                      pinned["schema"] != model.schema.manifest()):
                    raise ValueError("A separate qualified warm checkpoint must use the exact model architecture")
                if pinned["signature"] == model.signature and pinned["schema"] == model.schema.manifest():
                    model.load_state_dict(pinned["model"])
                elif odd_gated:
                    reference_options = {key: value for key, value in plan["model"].items() if key != "odd_gated"}
                    reference_model = UnifiedPhysicsPSE(**reference_options)
                    if pinned["signature"] != reference_model.signature or pinned["schema"] != model.schema.manifest():
                        raise ValueError("Warm migration requires the exact v4 physical incumbent")
                    reference_model.load_state_dict(pinned["model"])
                    approved = ("fields.", "network.", "kernels.", "coarse_residual.", "edge_port.")
                    transferable = {key: value for key, value in pinned["model"].items() if key.startswith(approved)}
                    missing, unexpected = model.load_state_dict(transferable, strict=False)
                    if unexpected or not transferable:
                        raise ValueError("Unexpected warm architecture parameter mapping")
                    report["architecture_migration"] = dict(
                        kind="warm_initialization", from_signature=reference_model.signature,
                        installed=sorted(transferable), initialized=sorted(missing))
                else:
                    raise ValueError("Starting weights differ from the requested physical structure")
                if full_dev:
                    original = (pinned if frozen_sha == initial_sha else
                                torch.load(copied, map_location="cpu", weights_only=True))
                    if distinct_warm and (original["signature"] != model.signature or
                                          original["schema"] != model.schema.manifest()):
                        raise ValueError("A separate frozen incumbent must use the exact model architecture")
                    report["warm_initialization"] = dict(checkpoint_sha256=initial_sha,
                                                         source_optimizer_step=pinned["cursor"]["completed_steps"])
                    report["incumbent"] = dict(checkpoint=incumbent_path.name, checkpoint_sha256=frozen_sha,
                                               source_optimizer_step=original["cursor"]["completed_steps"],
                                               development=None, score=1.)
            checkpoint_at(staging / last_path.name)
            put(staging / result_path.name, report)
            if out.exists() or out.is_symlink():
                raise FileExistsError(out)
            staging.rename(out)

    def finish_selection():
        expected = report.get("selected_checkpoint_sha256")
        if expected is None or (selected_path.exists() and digest(selected_path) == expected):
            return
        if not staged_path.exists() or digest(staged_path) != expected:
            raise ValueError("The selected checkpoint for this committed optimizer boundary is missing or changed")
        staged_path.replace(selected_path)

    def finish_development_receipt(receipt, staged, expected, label):
        if expected is None:
            return
        if receipt.exists():
            if digest(receipt) != expected:
                raise ValueError(f"The immutable {label} development receipt changed")
        elif staged.exists() and digest(staged) == expected:
            staged.replace(receipt)
        else:
            raise ValueError(f"The immutable {label} development receipt is missing")

    def finish_initial_receipts():
        finish_development_receipt(incumbent_receipt, staged_incumbent_receipt,
                                   report.get("incumbent", {}).get("receipt_sha256"), "incumbent")
        finish_development_receipt(warm_receipt, staged_warm_receipt,
                                   report.get("warm_development_receipt_sha256"), "warm initialization")

    def finish_frontier():
        for key, entry in report.get("pareto", {}).items():
            path = out / f"best_{key}.pt"
            staging = out / f".best_{key}_pending.pt"
            if path.exists() and digest(path) == entry["sha256"]:
                continue
            if not staging.exists() or digest(staging) != entry["sha256"]:
                raise ValueError(f"Missing selected {key} checkpoint in the committed optimizer boundary")
            staging.replace(path)

    def save_boundary():
        nonlocal durable_step, committed_progress
        progress = snapshot_progress()
        hp_commit = checkpoint_at(last_path, project_coverage=True)
        durable_step = cursor["completed_steps"]
        committed_progress = progress
        if coverage_projection is not None:
            coverage_projection.recover(last_path, digest(last_path), hp_commit)
        finish_initial_receipts()
        finish_selection()
        finish_frontier()

    def finish(status, *, committed_only=False, **notes):
        terminal = report
        if committed_only:
            # Candidate metadata may have advanced while staging failed before last.pt.
            snapshot, epochs, evaluations = committed_progress
            terminal = dict(snapshot, epochs=snapshot["epochs"][:epochs],
                            development_steps=snapshot["development_steps"][:evaluations])
        terminal.update(status=status, requested_epochs=args.epochs, elapsed_s=monotonic()-started,
                        attempted_cursor=dict(epoch=cursor["epoch"], next_update=cursor["next_update"]),
                        durable_optimizer_steps=durable_step, last_checkpoint_sha256=digest(last_path),
                        gpu_peak=peaks(device), **notes)
        if r2 is not None and status in {"TRAINED", "STOP_NONFINITE", "STOP_PRECISION", "STOP_DEVELOPMENT"}:
            put(terminal_stop, dict(r2_contract_sha256=r2_sha, status=status,
                                    last_checkpoint_sha256=terminal["last_checkpoint_sha256"],
                                    optimizer_updates=durable_step))
        put(result_path, terminal)

    def validate_candidate(*, terminal=False):
        nonlocal best
        details = {}
        if r2 is not None:
            from scripts.amhf_p12.hp_fixed_graph_action import fixed_graph_evaluation
            from scripts.amhf_p12.hp_r2_monitor import evaluate_monitor, score_monitor
            from scripts.amhf_p12.hp_schedule import CommittedCoverage

            offset = cursor["completed_steps"]
            if durable_step != offset:
                save_boundary()
            coverage = hp_plan.coverage_at(offset)
            operators = len({group for update in hp_plan.order[:offset] for group, _ in update})
            observed = CommittedCoverage(offset, coverage["presentations"], coverage["unique_parents"], operators)
            with fixed_graph_evaluation():
                dev_metrics = evaluate_monitor(monitor, model, batch_size=args.batch_size)
            decision = score_monitor(dev_metrics, report["initial_monitor"],
                                     best_score=best if np.isfinite(best) else None)
            quality = decision["score"]
            is_terminal = terminal and observed.presentations // scheduler.config.evaluation_interval <= scheduler.last_cadence_index
            update = scheduler.observe(quality, coverage=observed, admissible=decision.get("admissible", True),
                                       is_terminal=is_terminal)
            improved = update["run_best_updated"]
            details.update(selection=decision, scheduler_event=update,
                           committed_presentations=coverage["presentations"],
                           monitor="r2-train-disjoint-numerical-monitor")
        elif full_dev:
            dev_metrics = evaluate_full_development(data["dev"], model, args.batch_size)
            decision = adjudicate(dev_metrics, report["incumbent"]["development"], best)
            quality, improved = decision["score"], decision["improved"]
            details["selection"] = decision
            if plateau_schedule:
                scheduler.observe(improved=improved, vetoed=bool(decision["vetoes"]))
                details["scheduler"] = scheduler.state_dict()
        else:
            dev_metrics, _, _ = evaluate(data["dev"], model, args.batch_size, per_operator=args.eval_per_operator)
            quality = dev_metrics["learned_raw"][selection_metric]["p50"]
            improved = quality < best
        if improved:
            best = quality
        report["development_steps"].append(dict(step=cursor["completed_steps"], epoch=cursor["epoch"],
                                                 development=dev_metrics, best=improved, **details))
        return dev_metrics, quality, improved

    def stage_frontier(metrics):
        if not optimized or r2 is not None:
            return
        frontier = report.setdefault("pareto", {})
        incumbent_dev = report["incumbent"]["development"]
        baselines = frontier_scores(incumbent_dev, incumbent_dev)
        for key, score in frontier_scores(metrics, incumbent_dev).items():
            if score >= frontier.get(key, {}).get("score", baselines[key]) - 1e-12:
                continue
            staging = out / f".best_{key}_pending.pt"
            checkpoint_at(staging)
            frontier[key] = dict(score=score, step=cursor["completed_steps"], sha256=digest(staging))

    def stage_selection():
        checkpoint_at(staged_path)
        report["selected_checkpoint_sha256"] = digest(staged_path)
        report["selected_optimizer_step"] = cursor["completed_steps"]

    def r2_reference_development():
        return evaluate_r2_reference(plan["model"], model, incumbent_path, data["dev"], args.batch_size, device)

    def r2_b08_control():
        from scripts.amhf_p12.hp_fixed_graph_action import fixed_graph_evaluation

        frozen = report["incumbent"]
        if frozen["development"] is None:
            frozen["development"] = r2_reference_development()
        with fixed_graph_evaluation():
            metrics = evaluate_full_development(data["dev"], model, args.batch_size)
        study = adjudicate(metrics, frozen["development"], float("inf"))
        report["b08_controls"] = [*report.get("b08_controls", []),
                                  dict(optimizer_updates=cursor["completed_steps"],
                                       development=metrics, provisional_comparison=study)]

    if args.resume is None:
        publish_initial_boundary()
    else:
        if legacy_resume:
            save_boundary()
        else:
            finish_initial_receipts()
            finish_selection()
            finish_frontier()
            report.update(status="RUNNING", requested_epochs=args.epochs)
            if selection_migration is not None:
                save_boundary()
        put(result_path, report)
    if committed_progress is None:
        committed_progress = snapshot_progress()
    pool = (ThreadPoolExecutor(max_workers=1, thread_name_prefix="amhf-native-stage")
            if optimized and not mechanical_prefetch else None)
    pipeline = None
    if mechanical_prefetch:
        from scripts.amhf_p12.sparse_train import NativeBatchPipeline
        pipeline = NativeBatchPipeline(device)
    pending = None
    gradient_route = ExitStack()
    try:
        if r2 is not None:
            # Monitor, development and training all use exactly the route that the
            # four-group proof and 64-group calibration qualified.
            from scripts.amhf_p12.hp_gradient_route import production_gradient_route

            route = gradient_route.enter_context(production_gradient_route(model))
            # Checkpoint metadata must be plain JSON: the identity carries
            # torch.__version__ (TorchVersion), which weights_only=True rejects.
            report["gradient_route"] = plain_metadata(route["identity"])
        if report["initial"] is None and not args.skip_initial_evaluation and not stop_requested():
            initial_dev_started = monotonic()
            if r2 is not None:
                from scripts.amhf_p12.hp_r2_monitor import evaluate_monitor

                report["initial_monitor"] = evaluate_monitor(monitor, model, batch_size=args.batch_size)
                report["initial"] = report["initial_monitor"]
            elif full_dev:
                if "architecture_migration" in report:
                    original = torch.load(incumbent_path, map_location="cpu", weights_only=True)
                    reference_options = {key: value for key, value in plan["model"].items() if key != "odd_gated"}
                    old_model = UnifiedPhysicsPSE(**reference_options).to(device)
                    if original["signature"] != old_model.signature or original["schema"] != old_model.schema.manifest():
                        raise ValueError("Frozen incumbent architecture is incompatible with the physical plan")
                    old_model.load_state_dict(original["model"])
                    reference_batches = build_groups({**plan, "model": reference_options}, old_model, device,
                                                     ("dev",), native_sources, args=args)
                    incumbent_dev = evaluate_full_development(reference_batches["dev"], old_model, args.batch_size)
                    del old_model, reference_batches
                elif distinct_warm:
                    original = torch.load(incumbent_path, map_location="cpu", weights_only=True)
                    old_model = deepcopy(model)
                    old_model.load_state_dict(original["model"])
                    incumbent_dev = evaluate_full_development(data["dev"], old_model, args.batch_size)
                    del old_model
                else:
                    incumbent_dev = evaluate_full_development(data["dev"], model, args.batch_size)
                report["initial"] = (evaluate_full_development(data["dev"], model, args.batch_size)
                                     if distinct_warm else incumbent_dev)
                if distinct_warm:
                    decision = adjudicate(report["initial"], incumbent_dev, 1.)
                    if not decision["improved"]:
                        raise ValueError("Warm weights do not improve the immutable full-bank incumbent")
                    report["warm_development_selection"] = decision
                    best = decision["score"]
                report["incumbent"]["development"] = incumbent_dev
                put(staged_incumbent_receipt, dict(status="FROZEN_P12_INCUMBENT", policy=FULL_DEV_POLICY,
                    bank_sha256=bank_sha, plan_sha256=plan_hash,
                    **({"development_bank_sha256": hp_dev_sha} if hp_plan is not None else {}),
                    **report["incumbent"]))
                report["incumbent"]["receipt_sha256"] = digest(staged_incumbent_receipt)
                if distinct_warm:
                    warm = torch.load(warm_path, map_location="cpu", weights_only=True)
                    put(staged_warm_receipt, dict(status="QUALIFIED_P12_WARM_START", policy=FULL_DEV_POLICY,
                        bank_sha256=bank_sha, plan_sha256=plan_hash,
                        incumbent_checkpoint_sha256=report["incumbent"]["checkpoint_sha256"],
                        incumbent_receipt_sha256=report["incumbent"]["receipt_sha256"],
                        **report["warm_initialization"], development=report["initial"], selection=decision))
                    report["warm_development_receipt_sha256"] = digest(staged_warm_receipt)
                    write_checkpoint(staged_path, dict(
                        schema=warm["schema"], signature=warm["signature"], model=warm["model"], best=best,
                        epoch=0, cursor={"completed_steps": 0}, plan_sha256=plan_hash, run_config=run_config,
                        report={key: report[key] for key in ("incumbent", "initial", "warm_initialization",
                                "warm_development_receipt_sha256", "warm_development_selection")} |
                                {"selection_origin": "qualified_warm_initialization"}))
                    report.update(selected_checkpoint_sha256=digest(staged_path), selected_optimizer_step=0)
                elif "architecture_migration" in report:
                    write_checkpoint(staged_path, dict(
                        schema=original["schema"], signature=original["signature"], model=original["model"],
                        epoch=0, cursor={"completed_steps": 0}, plan_sha256=plan_hash, run_config=run_config,
                        report={"incumbent": report["incumbent"], "selection_origin": "immutable_v4_incumbent"}))
                    report.update(selected_checkpoint_sha256=digest(staged_path), selected_optimizer_step=0)
                else:
                    stage_selection()
            else:
                report["initial"], _, _ = evaluate(data["dev"], model, args.batch_size,
                                                    per_operator=args.eval_per_operator)
            report["initial_dev_s"] = monotonic() - initial_dev_started
            save_boundary()
            if full_dev:
                put(result_path, report)
        if (plateau_schedule or r2 is not None) and scheduler.stop_reason is not None:
            finish("STOP_DEVELOPMENT", scheduler=scheduler.state_dict())
            return
        stagnation = flat_development_window(report["development_steps"], stale_validation_limit)
        if stagnation is not None:
            finish("STOP_STAGNATION", stagnation=stagnation)
            return
        while completed_epoch < args.epochs:
            model.train()
            order = cursor["sampler_order"]
            while cursor["next_update"] < len(order):
                status = ("PARTIAL_TIMEBOX" if stop_requested() else "PARTIAL_STEP_LIMIT"
                          if args.max_steps is not None and cursor["completed_steps"] >= args.max_steps else None)
                if status:
                    save_boundary()
                    finish(status)
                    return
                update = order[cursor["next_update"]]
                weighted_accumulation = plateau_schedule or r2 is not None
                loss_weights = [len(ids) for _, ids in update] if weighted_accumulation else [1] * len(update)
                update_weight = sum(loss_weights)
                update_start = monotonic()
                phase_s = dict(prepare=0., forward_objective=0., backward=0., optimizer=0.,
                               development=0., checkpoint=0.)
                active_cache = getattr(data["train"][update[0][0]], "cache", None)
                evictions_before = getattr(active_cache, "evictions", 0)
                host_evictions_before = getattr(active_cache, "host_evictions", 0)
                losses = []
                task_kinds = []
                actual_microbatches = []
                optimizer.zero_grad(set_to_none=True)
                for micro, (group, ids) in enumerate(update):
                    phase_start = monotonic()
                    if stop_requested():
                        optimizer.zero_grad(set_to_none=True)
                        save_boundary()
                        finish("PARTIAL_TIMEBOX")
                        return
                    sample_ids = torch.as_tensor(ids, device="cpu" if optimized else device)
                    staged = None
                    if pool is not None or pipeline is not None:
                        batch = data["train"][group]
                        current = pending
                        if pipeline is not None and current is None:
                            current = pipeline.submit(batch, ids, epoch=cursor["epoch"])
                        if micro + 1 < len(update):
                            next_group, next_ids = update[micro + 1]
                        elif cursor["next_update"] + 1 < len(order):
                            next_group, next_ids = order[cursor["next_update"] + 1][0]
                        else:
                            next_group, next_ids = None, None
                        if next_group is None:
                            pending = None
                        elif pipeline is not None:
                            pending = pipeline.submit(data["train"][next_group], next_ids, epoch=cursor["epoch"])
                        else:
                            pending = pool.submit(data["train"][next_group].host_rows, next_ids)
                        if pipeline is None and current is not None:
                            staged = current.result()
                    if full_dev:
                        batch = data["train"][group]
                        family = batch.family
                        for index in ids:
                            item = dict(family=batch.scope["carrier"], dt_s=batch.scope.get("dt_s"), index=index,
                                        kind=family.sample_class(index))
                            if getattr(batch, "explicit_stages", ()):
                                parent = family.sample_parent_index(index)
                                item.update(parent=parent, parent_kind=family.sample_class(parent),
                                            solver_stage=family.sample_solver_stage(index))
                            task_kinds.append(item)
                    with ExitStack() as batch_resources:
                        batch_options = {"epoch": cursor["epoch"]} if full_dev else {}
                        if unroll_steps:
                            batch_options["unroll_steps"] = unroll_steps
                        if reuse_actions:
                            batch_options["reuse_actions"] = True
                        if hp_config is not None:
                            batch_options["hp_config"] = hp_config
                        if pipeline is not None:
                            batch_options["device_rows"] = batch_resources.enter_context(pipeline.consume(current))
                        elif optimized:
                            batch_options["host_rows"] = staged
                        phase_s["prepare"] += monotonic() - phase_start
                        phase_start = monotonic()
                        with torch.profiler.record_function("AMHF.prepare_forward_objective"):
                            loss = data["train"][group].loss(model, sample_ids, **batch_options)
                        phase_s["forward_objective"] += monotonic() - phase_start
                        phase_start = monotonic()
                        with torch.profiler.record_function("AMHF.backward"):
                            weighted_loss = loss * (loss_weights[micro] / update_weight) if weighted_accumulation else loss / len(update)
                            weighted_loss.backward()
                        phase_s["backward"] += monotonic() - phase_start
                    losses.append(loss.detach())
                    if coverage_projection is not None:
                        actual_microbatches.append(coverage_projection.observe_microbatch(
                            cursor["next_update"], micro, group, sample_ids.tolist(), data["train"][group].family))
                losses = torch.stack(losses).tolist()
                if not all(np.isfinite(losses)):
                    raise NonfiniteTraining("Physical loss became nonfinite")
                phase_start = monotonic()
                if plan["model"].get("full_domain"):
                    gradient_norm = clip_fp64_gradients(model,
                        max_norm=optimizer_manifest["clip_norm"] if optimizer_manifest else 1.)
                else:
                    gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.).item()
                    if not np.isfinite(gradient_norm):
                        raise NonfiniteTraining("Physical gradient norm became nonfinite")
                if coverage_projection is not None and stop_requested():
                    optimizer.zero_grad(set_to_none=True)
                    save_boundary()
                    finish("PARTIAL_TIMEBOX")
                    return
                with torch.profiler.record_function("AMHF.optimizer_step"):
                    optimizer.step()
                if r2 is not None and not bool(torch.stack([
                        torch.isfinite(parameter).all() for parameter in model.parameters()]).all()):
                    raise NonfiniteTraining("R2 parameters became nonfinite before checkpoint commit")
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                phase_s["optimizer"] = monotonic() - phase_start
                cursor["next_update"] += 1
                cursor["completed_steps"] += 1
                if coverage_projection is not None:
                    coverage_projection.completed(cursor["completed_steps"], actual_microbatches)
                update_loss = sum(value * count for value, count in zip(losses, loss_weights, strict=True))
                cursor["loss_sum"] += update_loss
                cursor["loss_count"] += update_weight
                validated = (args.validate_every is not None and cursor["completed_steps"] % args.validate_every == 0
                             and cursor["next_update"] < len(order)
                             and (plateau_schedule or not stop_requested()))
                if r2 is not None:
                    before = hp_plan.cursor(cursor["completed_steps"] - 1).presentations
                    after = hp_plan.cursor(cursor["completed_steps"]).presentations
                    interval = r2["monitor_every_presentations"]
                    b08_interval = r2["b08_every_presentations"]
                    validated = before // interval < after // interval and cursor["next_update"] < len(order)
                    if before // b08_interval < after // b08_interval and not stop_requested():
                        save_boundary()
                        r2_b08_control()
                        model.train()
                selected = False
                if validated:
                    phase_start = monotonic()
                    dev_metrics, _, selected = validate_candidate()
                    phase_s["development"] = monotonic() - phase_start
                    if selected:
                        stage_selection()
                    stage_frontier(dev_metrics)
                    model.train()
                if selected or (full_dev and validated) or cursor["completed_steps"] % args.checkpoint_every == 0:
                    phase_start = monotonic()
                    save_boundary()
                    phase_s["checkpoint"] = monotonic() - phase_start
                if full_dev and validated:
                    put(result_path, report)
                print(json.dumps({"epoch": cursor["epoch"], "step": cursor["completed_steps"],
                                  "loss": update_loss / update_weight, "unclipped_gradient_l2": gradient_norm,
                                  "learning_rate": scheduler.get_last_lr()[0],
                                  **({"prefetch": {"transfer_bytes": pipeline.transferred_bytes,
                                                    "device_slot_reuses": pipeline.reused_device_slots}}
                                     if pipeline is not None else {}),
                                  **({"tasks": task_kinds, "seconds": monotonic()-update_start,
                                      "host_phase_seconds": phase_s, "reuse_actions": reuse_actions,
                                      "resident_evictions": getattr(active_cache, "evictions", 0) - evictions_before,
                                      "host_evictions": getattr(active_cache, "host_evictions", 0) - host_evictions_before}
                                     if full_dev else {})}),
                      flush=True)
                if validated and (plateau_schedule or r2 is not None) and scheduler.stop_reason is not None:
                    finish("STOP_DEVELOPMENT", scheduler=scheduler.state_dict())
                    return
                if validated:
                    stagnation = flat_development_window(report["development_steps"], stale_validation_limit)
                    if stagnation is not None:
                        finish("STOP_STAGNATION", stagnation=stagnation)
                        return
            if stop_requested():
                save_boundary()
                finish("PARTIAL_TIMEBOX")
                return
            dev_metrics, quality, improved = validate_candidate(terminal=r2 is not None)
            stage_frontier(dev_metrics)
            completed_epoch = cursor["epoch"]
            report["epochs"].append(dict(epoch=completed_epoch, optimizer_steps=cursor["next_update"],
                mean_loss=cursor["loss_sum"]/cursor["loss_count"], development=dev_metrics, best=improved,
                elapsed_s=monotonic()-started, gpu_peak=peaks(device)))
            cursor = cursor_at(completed_epoch + 1, cursor["completed_steps"])
            if improved:
                stage_selection()
            save_boundary()
            control = terminal_control(dev_metrics, r2=r2 is not None, full_dev=full_dev)
            if full_dev:
                put(result_path, report)
            print(json.dumps({"epoch": completed_epoch, "selection_metric": selection_metric,
                              "raw_dev_selection_score": quality, "improved": improved, **control}), flush=True)
            if (plateau_schedule or r2 is not None) and scheduler.stop_reason is not None:
                finish("STOP_DEVELOPMENT", scheduler=scheduler.state_dict())
                return
            stagnation = flat_development_window(report["development_steps"], stale_validation_limit)
            if stagnation is not None:
                finish("STOP_STAGNATION", stagnation=stagnation)
                return
        finish("TRAINED")
    except (NonfiniteTraining, FloatingPointError) as error:
        finish("STOP_NONFINITE", committed_only=True, failure=str(error))
    except ResidentPrecisionError as error:
        finish("STOP_PRECISION", committed_only=True, failure=str(error))
    except (torch.OutOfMemoryError, MemoryError) as error:
        finish("STOP_RESOURCE", committed_only=True, failure=str(error))
    finally:
        gradient_route.close()
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
        if pipeline is not None:
            pipeline.close()


def assess(args, plan, model, device):
    started = monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    train_report = json.loads(args.training_receipt.read_bytes())
    if checkpoint.get("report", {}).get("selection_origin") == "immutable_v4_incumbent" and model.odd_gated:
        from scripts.amhf_p12.native_readiness import verify_incumbent_wrapper

        verify_incumbent_wrapper(args.checkpoint, checkpoint, args.bank_sha256)
        plan = {**plan, "model": {key: value for key, value in plan["model"].items() if key != "odd_gated"}}
        model = UnifiedPhysicsPSE(**plan["model"]).to(device)
    if (checkpoint["signature"] != model.signature or checkpoint["schema"] != model.schema.manifest() or
            checkpoint["plan_sha256"] != digest(args.plan) or
            digest(args.checkpoint) != train_report.get("selected_checkpoint_sha256")):
        raise ValueError("Independent numerical evaluation requires the frozen selected candidate")
    model.load_state_dict(checkpoint["model"])
    bank_sha = check_bank(args)
    if (checkpoint.get("run_config", {}).get("bank_sha256") != bank_sha or
            train_report.get("full_domain_bank_sha256") != bank_sha):
        raise ValueError("Independent evaluation changed the frozen full-domain bank")
    batches = build_groups(plan, model, device, ("independent",), args=args)["independent"]
    known = {row["operator_sha256"] for group in train_report["scopes"].values() for row in group}
    if known.intersection(batch.scope["operator_sha256"] for batch in batches):
        raise ValueError("An independent operator occurs in training or development")
    comparisons = {}
    comparison_hashes = {}
    for label, path in (("P08_frozen_checkpoint_raw", args.legacy),
                        ("P10_V2_matched_training_raw", args.compare_v2),
                        ("P11_V3_manufactured_checkpoint_raw", args.compare_v3)):
        if path is None:
            continue
        old = torch.load(path, map_location=device, weights_only=True)
        signature = old["signature"]
        architecture = signature["architecture"]
        legacy = UnifiedPhysicsPSE(width=signature["width"], levels=signature["levels"],
            processor_size=signature["processor_size"], residual_scaled=architecture.endswith("_v2"),
            residual_conditioned=architecture.endswith("_v3")).to(device)
        if legacy.signature != signature or legacy.schema.manifest() != old["schema"]:
            raise ValueError("Frozen comparison checkpoint must be compatible")
        legacy.load_state_dict(old["model"])
        comparisons[label], comparison_hashes[label] = legacy, digest(path)
    results, runtime, by_operator = evaluate(batches, model, args.batch_size, solve_iterations=True,
                                            comparisons=comparisons, per_operator=args.eval_per_operator)
    print(json.dumps({arm: row["residual"]["p50"] for arm, row in results.items()}), flush=True)
    put(args.output / "INDEPENDENT.json", dict(status="INDEPENDENT_NUMERICAL_ASSESSMENT", plan_sha256=digest(args.plan),
        checkpoint_sha256=digest(args.checkpoint), scope=plan["scope"], model=model.signature,
        checkpoint_epoch=checkpoint["epoch"], checkpoint_optimizer_step=checkpoint.get("cursor", {}).get("completed_steps"),
        full_domain_bank_sha256=train_report.get("full_domain_bank_sha256"), independent_solver_admission=False, comparison_checkpoints=comparison_hashes,
        metrics=results, timings=runtime, by_operator=by_operator, elapsed_s=monotonic()-started,
        gpu_peak=peaks(device)))


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    register_args = commands.add_parser("register")
    register_args.add_argument("plan", type=Path)
    register_args.add_argument("--scale", choices=("smoke", "development", "full"), default="full")
    register_args.add_argument("--independent-round", type=int, choices=(0, 1, 2), default=0)
    register_args.add_argument("--architecture", choices=("v2", "v3", "v4", "v5"), default="v3")
    for action in ("train", "assess"):
        command = commands.add_parser(action)
        command.add_argument("plan", type=Path)
        command.add_argument("output", type=Path)
        command.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
        command.add_argument("--batch-size", type=int, default=8)
        command.add_argument("--sparse", action="store_true", help="Sparse objective on the legacy small carrier")
        command.add_argument("--bank", type=Path, help="P12 operator bank; selected split only")
        command.add_argument("--bank-sha256")
        command.add_argument("--cache-bytes", type=int, default=3221225472)
        command.add_argument("--host-cache-bytes", type=int)
        command.add_argument("--partition-size", type=int, default=48)
        command.add_argument("--eval-per-operator", type=int)
    commands.choices["train"].add_argument("--epochs", type=int, default=20)
    commands.choices["train"].add_argument("--learning-rate", type=float, default=7.5e-4)
    commands.choices["train"].add_argument("--accumulation", type=int, default=2)
    commands.choices["train"].add_argument("--resume", type=Path)
    commands.choices["train"].add_argument("--initial-checkpoint", type=Path)
    commands.choices["train"].add_argument("--initial-checkpoint-sha256")
    commands.choices["train"].add_argument("--incumbent-checkpoint", type=Path)
    commands.choices["train"].add_argument("--incumbent-checkpoint-sha256")
    commands.choices["train"].add_argument("--selection-policy", choices=(FULL_DEV_POLICY,))
    commands.choices["train"].add_argument("--execution-policy", choices=EXECUTION_POLICIES, default="reference",
                                           help="Keep physical actions in FP64 with selectable neural arithmetic")
    commands.choices["train"].add_argument("--native-library", type=Path)
    commands.choices["train"].add_argument("--native-library-sha256")
    commands.choices["train"].add_argument("--native-bank", type=Path)
    commands.choices["train"].add_argument("--native-bank-sha256")
    commands.choices["train"].add_argument("--max-steps", type=int)
    commands.choices["train"].add_argument("--checkpoint-every", type=int, default=1)
    commands.choices["train"].add_argument("--schedule-steps", type=int, help="Fixed cosine schedule horizon")
    commands.choices["train"].add_argument("--hp-prepared", type=Path)
    commands.choices["train"].add_argument("--hp-prepared-sha256")
    commands.choices["train"].add_argument("--hp-development-bank", type=Path)
    commands.choices["train"].add_argument("--hp-development-bank-sha256")
    commands.choices["train"].add_argument("--hp-data-only", action="store_true")
    commands.choices["train"].add_argument("--hp-objective", action="store_true")
    commands.choices["train"].add_argument("--hp-real-updates-go", action="store_true",
        help="Separate owner GO for actual parameter updates after HP integration qualification")
    commands.choices["train"].add_argument("--r2-contract", type=Path)
    commands.choices["train"].add_argument("--r2-contract-sha256")
    commands.choices["train"].add_argument("--r2-calibration-groups", type=Path)
    commands.choices["train"].add_argument("--r2-calibration-groups-sha256")
    commands.choices["train"].add_argument("--r2-vjp-route", choices=("linear-layernorm-fp64full",))
    commands.choices["train"].add_argument("--r2-vjp-four-proof", type=Path)
    commands.choices["train"].add_argument("--r2-vjp-four-proof-sha256")
    commands.choices["train"].add_argument("--r2-monitor-repeat", action="store_true")
    commands.choices["train"].add_argument("--r2-runtime-benchmark", action="store_true")
    commands.choices["train"].add_argument("--plateau-schedule", action="store_true",
        help="Use the single HP warmup/plateau schedule and development stop rules")
    commands.choices["train"].add_argument("--warmup-steps", type=int, default=0)
    commands.choices["train"].add_argument("--min-lr-ratio", type=float, default=0.)
    commands.choices["train"].add_argument("--optimizer-route",
        choices=("adamw-reference", "adamw-tuned", "muon-adamw", "soap-adamw"))
    commands.choices["train"].add_argument("--sampler-policy", choices=(STRATIFIED_POLICY, STAGE_REVISION))
    commands.choices["train"].add_argument("--burst-updates", type=int, default=64)
    commands.choices["train"].add_argument("--manufactured-train-groups", type=int, choices=range(5), default=0)
    commands.choices["train"].add_argument("--teacher-admission", type=Path)
    commands.choices["train"].add_argument("--teacher-admission-sha256")
    commands.choices["train"].add_argument("--prefetch-policy", choices=("mechanical",))
    commands.choices["train"].add_argument("--unroll-steps", type=int, default=0, choices=(0, 1, 2))
    commands.choices["train"].add_argument("--reuse-actions", action=argparse.BooleanOptionalAction, default=False)
    commands.choices["train"].add_argument("--skip-initial-evaluation", action="store_true")
    commands.choices["train"].add_argument("--validate-every", type=int, help="Freeze dev candidates every N steps")
    commands.choices["train"].add_argument("--stale-validation-limit", type=int, default=0,
        help="Stop after this many complete, flat B08 checks without improvement after the first epoch")
    commands.choices["assess"].add_argument("--checkpoint", type=Path, required=True)
    commands.choices["assess"].add_argument("--training-receipt", type=Path, required=True)
    commands.choices["assess"].add_argument("--legacy", type=Path)
    commands.choices["assess"].add_argument("--compare-v2", type=Path)
    commands.choices["assess"].add_argument("--compare-v3", type=Path)
    args = parser.parse_args()
    if args.action == "register":
        if args.plan.exists():
            raise FileExistsError(args.plan)
        put(args.plan, register(args.scale, independent_round=args.independent_round, architecture=args.architecture))
        return
    if args.action == "train" and args.hp_prepared and not args.hp_data_only and args.r2_contract is None:
        parser.error("The active DATA-R1 training launch requires the R2 from-scratch single-run contract")
    plan = json.loads(args.plan.read_bytes())
    if plan != json.loads(json.dumps(register(plan["scale"], independent_round=plan.get("independent_round",0),
                                              architecture=plan.get("architecture","v3")))):
        raise ValueError("P11 manufactured split and loss are frozen")
    torch.set_num_threads(1 if _HP_CLI else 2)
    for setting in ("batch_size", "partition_size", "cache_bytes", "host_cache_bytes", "eval_per_operator", "epochs", "accumulation",
                    "checkpoint_every", "schedule_steps", "max_steps", "validate_every"):
        number = getattr(args, setting, None)
        if number is not None and number <= 0:
            parser.error(f"{setting.replace('_', '-')} must be positive")
    random.seed(plan["seed"])
    np.random.seed(plan["seed"])
    torch.manual_seed(plan["seed"])
    device = device_check(args.device)
    if getattr(args, "native_library", None) is not None or getattr(args, "native_library_sha256", None):
        if args.execution_policy == "reference":
            parser.error("The fused library requires a resident execution policy")
        load_training_library(args.native_library, args.native_library_sha256, device)
    model = UnifiedPhysicsPSE(**plan["model"]).to(device)
    if args.action == "train":
        train(args, plan, model, device)
    else:
        assess(args, plan, model, device)


if __name__ == "__main__":
    cli()
