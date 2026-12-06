"""Paired CPU development pilot with manufactured original-operator teachers."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime
from hashlib import file_digest
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np
from scipy import linalg
import torch

# The established fixture assembles the original constrained tetrahedral operator.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "amhf_p08"))
from pse_elastic_fixture import make_elastic_case

from vkm_world.representations.world0.global_mechanics import GlobalAction
from vkm_world.representations.world0.solver_capability import classify
from vkm_world.representations.world0.structured_pse import ResidentPSECarrier, UnifiedPhysicsPSE


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def save(path, values):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def registration():
    arms = {"train": ("laminated", "skew", "staggered", "slope"),
            "dev": ("twist", "pinched"), "independent_reserved": ("arch", "offset")}
    shapes = [(2, 2, 2), (3, 2, 2), (3, 3, 2), (3, 3, 3)]
    contrasts = [1., 20., 1e3, 1e5]
    split = {}
    for role_index, (role, families) in enumerate(arms.items()):
        group = []
        number = 8 if role == "train" else 4
        for family_index, family in enumerate(families):
            for i in range(number):
                seed = 261206_000 + 100_000 * role_index + 10_000 * family_index + i * 100
                group.append(dict(carrier=f"p10:{role}:{family}:{i}", family=family,
                                  shape=shapes[i % len(shapes)], contrast=contrasts[(i + family_index) % len(contrasts)],
                                  seed=seed, samples=list(range(seed + 1, seed + 65))))
        split[role] = group
    return dict(status="PREREGISTERED", scope="MANUFACTURED_TETRA_ELASTIC_MAXWELL_CPU_DEVELOPMENT",
                initial_seed=20261206, batch=16, epochs=4, max_seconds=720, learning_rate=0.001,
                amplitudes=[1e-12, 1e-9, 1e-6, 1e-3, 1., 1e2, 1e4, 1e6],
                sources=split, starts="Identical random weights, no loading or training on observed/native states.",
                legacy="P08 full working/original residual/energy/goal loss with its 1e-18 squared floors.",
                scaled="0.45 original relative squared equilibrium + 0.45 original diagonally whitened relative "
                       "squared equilibrium + 0.10 relative energy + 0.05 goal squared divided by reference RMS "
                       "displacement squared. Original FP64 oracle. No floor for nonzero manufactured RHS.",
                baselines=["exact four low modes then protected bypass", "same base plus projected Jacobi",
                           "same base with four iterations of diagonally preconditioned CG", "ready exact Cholesky"],
                dev_gate={"max_p50_residual_ratio_vs_projected_jacobi": 0.85,
                          "max_p50_energy_ratio_vs_projected_jacobi": 1.0,
                          "max_p95_goal_ratio_vs_projected_jacobi": 1.05,
                          "max_protected_relative_defect": 1e-10},
                decision="Positive development result is only eligibility for independent experiments. "
                         "For a fail, NO_GROWTH; keep old qualified direct solve and do not read reserved families.")


def active_grant(root):
    path = root / "OWNER_GRANT.json"
    grant = json.loads(path.read_bytes())
    binding = json.loads((root / "RUN_BINDING.json").read_bytes())
    if (grant["status"] != "EFFECTIVE" or grant["campaign"] != "AMHF_P10"
            or grant["grant_id"] != binding["grant_id"] or digest(path) != binding["grant_sha256"]):
        raise ValueError("An effective P10 grant pinned by the run binding is required")
    stop = datetime.fromisoformat(grant["heavy_stop_no_later_than"])
    if datetime.now(stop.tzinfo) >= stop:
        raise ValueError("P10 grant has insufficient time for heavy computation")
    return binding["grant_sha256"], stop


class PhysicalBatch:
    def __init__(self, source, plan, models):
        fixture = make_elastic_case(source)
        decoder = fixture.binding.decoder
        self.matrix_sha256 = decoder.operator_sha256
        matrix = decoder.matrix.toarray()
        spectrum, modes = linalg.eigh(matrix, check_finite=False)
        capability = classify(decoder.matrix)
        if capability.system_class != "SPD" or spectrum[0] <= 0. or spectrum[-1] / spectrum[0] >= 1e12:
            raise ValueError("Manufactured source failed the original SPD capability")
        global_action = GlobalAction(decoder.matrix, capability, modes[:, :4])
        frames, rhs, target = zip(*(fixture.sample(seed) for seed in source["samples"]), strict=True)
        scale = np.resize(plan["amplitudes"], len(rhs))
        rhs = np.stack(rhs) * scale[:, None]
        target = np.stack(target) * scale[:, None]
        if np.any(np.linalg.norm(target @ matrix.T - rhs, axis=1) > 5e-14 * np.linalg.norm(rhs, axis=1)):
            raise ValueError("Teacher failed the exact manufactured load identity")
        seed = [global_action(r, operator_sha256=self.matrix_sha256) for r in rhs]
        base, remaining = map(np.stack, zip(*(fixture.mechanics.complement_rhs(r, g)
                                             for r, g in zip(rhs, seed, strict=True)), strict=True))
        lift, protected = decoder.lift.toarray(), decoder.protected.toarray()
        energy_projection = lift - protected @ linalg.cho_solve(
            (decoder.lower, True), protected.T @ matrix @ lift, check_finite=False
        )
        self.carriers = tuple(ResidentPSECarrier(model.schema, fixture.binding, fixture.mechanics,
                                                device="cpu", capability=capability) for model in models)
        scaled_frames = tuple(replace(frame, schema_sha256=models[1].schema.digest) for frame in frames)
        self.prepared = tuple(c.pack(f, remaining) for c, f in zip(self.carriers, (frames, scaled_frames), strict=True))
        projected_jacobi = base + (remaining @ lift / fixture.mechanics.diagonal) @ energy_projection.T
        diagonal = matrix.diagonal()
        iterative = base.copy()
        search = (rhs - iterative @ matrix) / diagonal
        inner = np.sum((rhs - iterative @ matrix) * search, axis=1)
        for _ in range(4):
            updated = iterative + (inner / np.sum(search * (search @ matrix), axis=1))[:, None] * search
            defect = rhs - updated @ matrix
            preconditioned = defect / diagonal
            next_inner = np.sum(defect * preconditioned, axis=1)
            search = preconditioned + (next_inner / inner)[:, None] * search
            iterative, inner = updated, next_inner
        direct = linalg.cho_solve((linalg.cholesky(matrix, lower=True), True), rhs.T).T
        self.n = len(target)
        tensor = lambda value: torch.as_tensor(value, dtype=torch.float64)
        self.a, self.base, self.rhs, self.target, self.protected = map(tensor, (matrix, base, rhs, target, protected))
        self.vp = tensor(energy_projection)
        self.inv_root = tensor(1. / np.sqrt(diagonal))
        self.goals = [0, (len(matrix) - 1) // 2, len(matrix) - 1]
        self.baselines = dict(protected=self.metrics(self.base), projected_jacobi=self.metrics(tensor(projected_jacobi)),
                              pcg4=self.metrics(tensor(iterative)), ready_direct=self.metrics(tensor(direct)))
        self.apparent_floors = dict(original=int((self.rhs.square().sum(1) < 1e-18).sum()),
                                    weighted=int(((self.rhs * self.inv_root).square().sum(1) < 1e-18).sum()),
                                    energy=int(((self.target @ self.a * self.target).sum(1) < 1e-18).sum()))
        self.scope = dict(carrier=source["carrier"], operator_sha256=self.matrix_sha256,
                          n=self.n, dofs=len(matrix), tets=len(fixture.tetra),
                          mechanical_rank_min=int(fixture.binding.decoder.layout.d_i.min()),
                          mechanical_rank_max=int(fixture.binding.decoder.layout.d_i.max()),
                          condition=float(spectrum[-1] / spectrum[0]), p08_floor_counts=self.apparent_floors)

    def metrics(self, value):
        defect = value @ self.a - self.rhs
        error = value - self.target
        return dict(residual=(defect.norm(dim=1) / self.rhs.norm(dim=1)).detach().numpy(),
                    energy=((error @ self.a * error).sum(dim=1).clamp_min(0.)
                            / (self.target @ self.a * self.target).sum(dim=1)).sqrt().detach().numpy(),
                    goals=(error[:, self.goals].square().mean(dim=1) / self.target.square().mean(dim=1))
                    .sqrt().detach().numpy(),
                    protected=((defect @ self.protected).norm(dim=1)
                               / (self.rhs.norm(dim=1) * self.protected.norm())).detach().numpy())

    def value(self, model, arm, ids):
        coeff = model(self.carriers[arm], self.prepared[arm].select(ids)).double()
        return self.base[ids] + coeff @ self.vp.T

    def loss(self, model, arm, ids):
        value = self.value(model, arm, ids)
        rhs, teacher = self.rhs[ids], self.target[ids]
        defect, error = value @ self.a - rhs, value - teacher
        floor = 1e-18 if arm == 0 else torch.finfo(torch.float64).tiny
        original = defect.square().sum(dim=1) / rhs.square().sum(dim=1).clamp_min(floor)
        weighted = ((defect * self.inv_root).square().sum(dim=1)
                    / (rhs * self.inv_root).square().sum(dim=1).clamp_min(floor))
        energy = ((error @ self.a * error).sum(dim=1).clamp_min(0.)
                  / (teacher @ self.a * teacher).sum(dim=1).clamp_min(floor))
        goal_scale = 0.01**2 if arm == 0 else teacher.square().mean(dim=1).clamp_min(floor)
        goals = error[:, self.goals].square().mean(dim=1) / goal_scale
        return (0.45 * weighted + 0.45 * original + 0.10 * energy + 0.05 * goals).mean()


def summarize(rows):
    return {key: dict(zip(("p50", "p95", "max"), map(float, np.quantile(
        np.concatenate([r[key] for r in rows]), (0.5, 0.95, 1.))), strict=True)) for key in rows[0]}


def evaluate(batches, models):
    with torch.no_grad():
        return {key: summarize([batch.metrics(batch.value(model.eval(), arm, torch.arange(batch.n)))
                                for batch in batches])
                for arm, (key, model) in enumerate(zip(("p08_fixed", "p10_scaled"), models, strict=True))}


def decision(metrics, baselines, gate):
    p10 = metrics["p10_scaled"]
    jacobi = baselines["projected_jacobi"]
    return (p10["residual"]["p50"] <= gate["max_p50_residual_ratio_vs_projected_jacobi"] * jacobi["residual"]["p50"]
            and p10["energy"]["p50"] <= gate["max_p50_energy_ratio_vs_projected_jacobi"] * jacobi["energy"]["p50"]
            and p10["goals"]["p95"] <= gate["max_p95_goal_ratio_vs_projected_jacobi"] * jacobi["goals"]["p95"]
            and p10["protected"]["max"] <= gate["max_protected_relative_defect"])


def clip_gradient(model):
    with torch.no_grad():
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        norm = torch.stack([g.double().square().sum() for g in gradients]).sum().sqrt()
        if not torch.isfinite(norm):
            raise ValueError("Nonfinite development gradient")
        for gradient in gradients:
            gradient.mul_((1. / norm.clamp_min(1.)).to(dtype=gradient.dtype))


def pilot(path, owner_sha, cutoff):
    plan = json.loads(path.read_bytes())
    if plan != json.loads(json.dumps(registration())):
        raise ValueError("Development split or acceptance gates differ from frozen implementation")
    report_path = path.with_name("L1_RESULT.json")
    if report_path.exists():
        raise FileExistsError("Use an isolated run directory for a fresh pilot")
    start = monotonic()
    deadline = min(start + plan["max_seconds"], start + (cutoff - datetime.now(cutoff.tzinfo)).total_seconds())
    torch.manual_seed(plan["initial_seed"])
    models = [UnifiedPhysicsPSE(residual_scaled=scaling) for scaling in (False, True)]
    models[1].load_state_dict(models[0].state_dict())
    streams = {}
    for role in ("train", "dev"):
        streams[role] = [PhysicalBatch(source, plan, models) for source in plan["sources"][role]]
    ordered = [batch.matrix_sha256 for batches in streams.values() for batch in batches]
    if len(set(ordered)) != len(ordered):
        raise ValueError("Train and development original operators overlap")
    dev = streams["dev"]
    baselines = {key: summarize([batch.baselines[key] for batch in dev]) for key in dev[0].baselines}
    report = dict(status="RUNNING", owner_grant_sha256=owner_sha, plan_sha256=digest(path),
                  sources={role: [b.scope for b in batches] for role, batches in streams.items()},
                  baselines=baselines, initial=evaluate(dev, models), epochs=[], independent_access="NOT_RUN",
                  torch_version=torch.__version__, gpu="NOT_RUN")
    save(report_path, report)
    optimizers = [torch.optim.AdamW(model.parameters(), lr=plan["learning_rate"]) for model in models]
    generator = np.random.default_rng(plan["initial_seed"])
    stop = False
    for epoch in range(plan["epochs"]):
        losses = [[], []]
        for index in generator.permutation(len(streams["train"])):
            batch = streams["train"][index]
            for subset in np.array_split(generator.permutation(batch.n), batch.n // plan["batch"]):
                if monotonic() >= deadline:
                    stop = True
                    break
                ids = torch.as_tensor(subset)
                for arm, (model, optimizer) in enumerate(zip(models, optimizers, strict=True)):
                    optimizer.zero_grad(set_to_none=True)
                    loss = batch.loss(model.train(), arm, ids)
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite development training objective")
                    loss.backward()
                    clip_gradient(model)
                    optimizer.step()
                    losses[arm].append(loss.item())
            if stop:
                break
        metrics = evaluate(dev, models)
        passed = decision(metrics, baselines, plan["dev_gate"])
        report["epochs"].append(dict(number=epoch + 1, complete=not stop, optimizer_steps_per_arm=len(losses[0]),
                                     mean_objective=[float(np.mean(x)) if x else None for x in losses],
                                     development=metrics, pilot_gate=passed, wall_seconds=monotonic() - start))
        report.update(status="DEVELOPMENT_GATE_PASS" if passed else ("BUDGET_STOP" if stop else "NO_GROWTH"))
        save(report_path, report)
        print(json.dumps({"epoch": epoch + 1, "status": report["status"],
                          "p10_p50_residual": metrics["p10_scaled"]["residual"]["p50"]}), flush=True)
        if passed or stop:
            if passed:
                checkpoint = path.with_name("PSE_L1_SELECTED.pt")
                pending = checkpoint.with_suffix(".tmp")
                torch.save(dict(schema=models[1].schema.manifest(), signature=models[1].signature,
                                model=models[1].state_dict(), optimizer=optimizers[1].state_dict(),
                                torch_rng=torch.get_rng_state(), plan_sha256=report["plan_sha256"],
                                grant_sha256=owner_sha), pending)
                pending.replace(checkpoint)
                report["selected_checkpoint_sha256"] = digest(checkpoint)
                save(report_path, report)
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        if args.plan.exists():
            raise FileExistsError("Frozen experiment registration already exists")
        args.plan.parent.mkdir(parents=True, exist_ok=True)
        save(args.plan, registration())
        print(digest(args.plan))
        return
    owner_sha, cutoff = active_grant(args.run_root)
    torch.set_num_threads(2)
    pilot(args.plan, owner_sha, cutoff)


if __name__ == "__main__":
    main()
