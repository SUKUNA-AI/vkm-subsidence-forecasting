"""Bounded CPU comparison on the existing manufactured P12 mechanical pipeline."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from scripts.amhf_p11.train_residual_pse import build_groups, register
from scripts.amhf_p12.optimizer import OPTIMIZER_ROUTES, build_optimizer
from scripts.amhf_p12.selection import POLICY, describe
from scripts.amhf_p12.sparse_train import _mode_scales, clip_fp64_gradients
from vkm_world.representations.world0.structured_pse import UnifiedPhysicsPSE


@torch.no_grad()
def assess(batches, model):
    model.eval()
    results = []
    for batch in batches:
        arms = batch.selection_rows(model, torch.arange(batch.n))
        results.append(dict(carrier=batch.scope["carrier"], operator=batch.scope["operator_sha256"], tasks=batch.n,
                            raw_residual=describe(arms["raw_residual"].numpy()),
                            guarded_residual=describe(arms["guarded_residual"].numpy()),
                            guarded_energy=describe(arms["guarded_energy"].numpy()),
                            guarded_surface=describe(arms["guarded_surface"].numpy()),
                            gain=describe((arms["base_residual"] - arms["guarded_residual"]).numpy()),
                            useful=int(arms["resolved_gain"].sum())))
    return results


def gradient_alignment(batch, model):
    """One fixed diagnostic backward per component, outside the timed updates."""
    indices = torch.arange(min(batch.n, 4))
    carrier, packed, target, _, anchor, remainder, physics = batch.prepare(model, indices, epoch=1)
    fine, coarse = (physics.correction(mode.double())
                    for mode in model(carrier, packed, separate_overlap=True))
    scales = _mode_scales(physics, remainder, fine, coarse)
    correction_target = target - anchor
    raw = physics.errors(fine + coarse, remainder, correction_target, training=True)
    guarded = physics.errors(fine * scales[:, 0, None] + coarse * scales[:, 1, None],
                             remainder, correction_target, training=True)
    objectives = {"raw_residual": raw["residual"].log1p().mean(), "guarded_residual": guarded["residual"].mean(),
                  **{name: guarded[name].mean() for name in ("weighted_residual", "energy", "motion", "surface")}}
    parameters = tuple(model.parameters())
    vectors = {}
    for label, objective in objectives.items():
        derivatives = torch.autograd.grad(objective, parameters, retain_graph=True, allow_unused=True)
        vectors[label] = torch.cat([(torch.zeros_like(p) if g is None else g).flatten().double()
                                    for p, g in zip(parameters, derivatives, strict=True)])
    norms = {label: float(vector.norm()) for label, vector in vectors.items()}
    return dict(carrier=batch.scope["carrier"], indices=indices.tolist(),
                active_guarded_modes=int((scales != 0.).any(dim=1).sum()),
                norms=norms, cosine={left: {right: float(u @ v) / (norms[left] * norms[right])
                                           if norms[left] and norms[right] else None for right, v in vectors.items()}
                                   for left, u in vectors.items()},
                port_loss="NOT_RUN_NO_QUALIFIED_INTERFACE_MAP")


def train(model, data, route, schedule, args):
    optimizer, config = build_optimizer(model, route)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=len(schedule) * 2)
    all_parameters = dict(model.named_parameters())
    group_parameters = [(group, [all_parameters[name] for name in group["parameters"]]) for group in config["groups"]]
    objective, norms = [], []
    group_norms = [[] for _ in config["groups"]]
    update_ratios = []
    samples_seen = 0
    model.train()
    start = perf_counter()
    for step, (family, sample_ids) in enumerate(schedule):
        if perf_counter() - start >= args.arm_seconds:
            break
        optimizer.zero_grad(set_to_none=True)
        loss = data["train"][family].loss(model, torch.tensor(sample_ids), epoch=1)
        if not torch.isfinite(loss):
            raise ArithmeticError(f"{route} produced a nonfinite mechanical loss")
        loss.backward()
        for destination, (_, members) in zip(group_norms, group_parameters, strict=True):
            destination.append(sum(float(p.grad.double().square().sum()) for p in members if p.grad is not None)**.5)
        norms.append(clip_fp64_gradients(model, max_norm=config["clip_norm"]))
        capture = step == 0 or step + 1 == len(schedule)
        before = [p.detach().double().clone() for p in all_parameters.values()] if capture else None
        optimizer.step()
        scheduler.step()
        samples_seen += len(sample_ids)
        objective.append(loss.detach().item())
        if capture:
            movement = sum(float((p.detach() - b).square().sum())
                           for p, b in zip(all_parameters.values(), before, strict=True))
            original = sum(float(b.square().sum()) for b in before)
            update_ratios.append(dict(step=step + 1, norm_ratio=(movement / original)**.5))
    elapsed = perf_counter() - start
    if not objective:
        raise ValueError(f"{route} did not reach an optimizer update within its CPU timebox")
    return dict(configuration=config, optimizer_updates=len(objective), samples=samples_seen, elapsed_s=elapsed,
                seconds_per_update=elapsed / len(objective), clipped_count=sum(x > config["clip_norm"] for x in norms),
                loss=describe(objective), raw_gradient_l2=describe(norms), raw_gradient_l2_variance=float(np.var(norms)),
                group_gradient_l2=[dict(role=group["role"], backend=group["backend"], norms=describe(values))
                                   for (group, _), values in zip(group_parameters, group_norms, strict=True)],
                update_to_weight_ratios=update_ratios, development=assess(data["dev"], model))


def run(args):
    if not 1 <= args.steps <= 256 or not 1 <= args.arm_seconds <= 240 or not 1 <= args.batch_size <= 8:
        raise ValueError("Keep the manufactured comparison short, matched and bounded")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    plan = register("smoke", architecture="v4")
    binding = SimpleNamespace(cache_bytes=512 * 1024**2, bank=None, partition_size=48,
                              selection_policy=POLICY, execution_policy="reference")
    cpu = torch.device("cpu")
    initial = UnifiedPhysicsPSE(**plan["model"])
    weights = deepcopy(initial.state_dict())
    data = build_groups(plan, initial, cpu, ("train", "dev"), args=binding)
    starting = assess(data["dev"], initial)
    initial.train()
    alignment = [gradient_alignment(batch, initial) for batch in data["train"]]
    rng = np.random.default_rng(args.seed)
    schedule = [(i % len(data["train"]), rng.integers(data["train"][i % len(data["train"])].n,
                                                     size=args.batch_size).tolist()) for i in range(args.steps)]
    comparisons = {}
    for route in OPTIMIZER_ROUTES:
        torch.manual_seed(args.seed)
        model = UnifiedPhysicsPSE(**plan["model"])
        model.load_state_dict(weights)
        comparisons[route] = train(model, data, route, schedule, args)
    evidence = dict(status="MANUFACTURED_CPU_CONTROL", scope=plan["scope"], device="cpu",
                    seed=args.seed, batch_size=args.batch_size, requested_updates=args.steps,
                    arm_wall_limit_s=args.arm_seconds, optimizer_timing="CPU optimizer-loop wall including gradient diagnostics",
                    schedule=schedule, model=initial.signature, initial_development=starting, alignment=alignment,
                    training_operators=[batch.scope for batch in data["train"]],
                    development_operators=[batch.scope for batch in data["dev"]], comparisons=comparisons,
                    fused_and_cuda="NOT_RUN", optimizer_selection="NOT_ADMITTED_MANUFACTURED_SCOPE")
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(evidence, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({arm: dict(steps=row["optimizer_updates"], elapsed_s=row["elapsed_s"],
                                raw_p95=[case["raw_residual"]["p95"] for case in row["development"]],
                                guarded_energy=[case["guarded_energy"]["mean"] for case in row["development"]])
                      for arm, row in comparisons.items()}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--arm-seconds", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=71843)
    run(parser.parse_args())
