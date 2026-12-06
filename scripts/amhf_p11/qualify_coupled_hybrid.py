"""Exercise a frozen PSE with real state evolution on held-out numerical 3D carriers."""

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import factorized
import torch

from train_residual_pse import digest, register
from pse_elastic_fixture import make_elastic_case
from run_hybrid_b23 import EquilibratedPcg
from vkm_world.representations.world0 import maxwell_coefficients as maxwell
from vkm_world.representations.world0.event_state_io import array_digest, signature
from vkm_world.representations.world0.forecast_learning import PseBinding, PhysicalPseAction
from vkm_world.representations.world0.forecast_runtime import (
    ForecastIdentity, ForecastMode, ForecastRuntime, run_forecast,
)
from vkm_world.representations.world0.global_mechanics import GlobalAction
from vkm_world.representations.world0.physical_forecast_operator import (
    PhysicalForecastOperator, PhysicalPhase, TimedOperator,
)
from vkm_world.representations.world0.pse_block import PackedBlockMechanics
from vkm_world.representations.world0.pse_decoder import PhysicalDecoder
from vkm_world.representations.world0.pse_schema import load_schema_checkpoint
from vkm_world.representations.world0.solver_capability import classify, matrix_fingerprint
from vkm_world.representations.world0.structured_pse import (
    PhysicalGraphBinding, ResidentPSECarrier, UnifiedPhysicsPSE,
)


_ACCEPTED_LEARNED = ("RAW_ACCEPTED", "SCALED_COMPLEMENT", "WARM_ITERATIVE")


def run_case(output, source, model, pairs):
    eager = perf_counter()
    fixture = make_elastic_case(source)
    original = fixture.binding.decoder
    stiffness = sparse.csr_matrix(original.matrix)
    dt = 1_972_350
    rate = float(np.median(fixture.rates[fixture.rates > 0.]))
    groups = (maxwell.MaxwellGroup(rate, (.18 * stiffness).tocsr()),)
    elasticity_id = matrix_fingerprint(stiffness)
    recipe = signature({"carrier": source["carrier"], "K": elasticity_id, "S_over_K": .18, "rate": rate})
    n = stiffness.shape[0]
    points = fixture.vertices[fixture.free // 3]
    coordinates = fixture.free % 3
    forcing_modes = np.column_stack((
        1e-4 * np.sin(.79 * points[:, 0] + .23 * coordinates),
        1e-4 * np.cos(.38 * points[:, 1] + .81 * coordinates),
    ))
    force_basis = stiffness @ forcing_modes
    goals = np.flatnonzero((coordinates == 2) & (points[:, 2] >= np.quantile(points[:, 2], .8)))
    size = len(goals)
    surface = sparse.csr_matrix((np.ones(size), (np.arange(size), goals)), shape=(size, n))
    work = []
    factors = {}

    def frame(context):
        return replace(fixture.frame(context, context.parent_fields["PreviousIncrement"]),
                       schema_sha256=model.schema.digest)

    for step in (dt, dt // 2):
        ratio = maxwell.ratios(groups, step)
        matrix = maxwell.tangent(stiffness, groups, ratio).tocsr()
        matrix_id = matrix_fingerprint(matrix)
        capability = classify(matrix)
        if capability.system_class != "SPD":
            raise ValueError(f"{source['carrier']}: no resolved SPD on the manufactured support")
        _, low = linalg.eigh(matrix.toarray(), subset_by_index=[0, 3])
        global_action = GlobalAction(matrix, capability, low)
        decoder = PhysicalDecoder(matrix, matrix_id, original.layout, original.lift, original.protected)
        blocks = PackedBlockMechanics(decoder)
        binding = PhysicalGraphBinding(fixture.binding.graph, decoder, fixture.binding.ports,
                                       effort_scale=np.sqrt(blocks.diagonal),
                                       coefficient_scale=fixture.binding.coefficient_scale)
        carrier = ResidentPSECarrier(model.schema, binding, blocks, device="cpu", capability=capability)
        direct = factorized(matrix.tocsc())
        corrector = EquilibratedPcg(matrix, capability, 512)
        action = PhysicalPseAction(
            PseBinding(model, carrier, matrix_id, frame, global_action),
            goal_rows=surface, baseline=direct, iterate=corrector, exact=direct,
            guard_options={"relative_tolerance": 1e-10, "energy_relative_tolerance": 1e-6,
                           "goal_absolute_tolerance": 1e-8},
            compare_corrector=True)
        factors[step] = TimedOperator(step, matrix_id, (ratio, matrix, direct, action))

    def substep(context, prepared, mode):
        ratio, matrix, direct, action = prepared.factors
        prior = context.parent_fields
        old_u, old_q = prior["U"], prior["Q"]
        end = context.end_s / dt
        load = force_basis @ np.array([np.sin(.23 * end), .4 * np.sin(.69 * end)])
        rhs = load + maxwell.memory_load(groups, old_q[None, :], ratio) - matrix @ old_u
        stage = "AUTHORITATIVE_DIRECT"
        learned = False
        started = perf_counter()
        if mode == ForecastMode.HYBRID:
            proposal_start = len(action.witnesses)
            try:
                du = action(rhs, context)
            except ValueError:
                du = direct(rhs)
                stage = "FULL_EXACT_FALLBACK"
            else:
                selected = action.witnesses[-1]["selected"]["route"]
                stage = selected
                learned = selected in _ACCEPTED_LEARNED and action.witnesses[-1]["learned_linear"]
            if len(action.witnesses) > proposal_start:
                work.append(action.witnesses[-1])
        else:
            du = direct(rhs)
        elapsed = perf_counter() - started
        u = old_u + du
        q = maxwell.update(old_q[None, :], u, ratio)[0]
        stored, dissipation, excess = maxwell.work_terms(
            stiffness, groups, ratio, old_u, u, old_q[None, :], q[None, :])
        equilibrium = float(np.linalg.norm(stiffness @ u - groups[0].stiffness @ q - load) /
                            max(1., np.linalg.norm(load)))
        energy = abs(float(load @ (u - old_u)) - stored - dissipation - excess)
        guard = dict(equilibrium=equilibrium, energy_J=energy, dissipation_J=dissipation, solve_s=elapsed)
        return PhysicalPhase({**prior, "U": u, "Q": q, "PreviousIncrement": du},
                             guard, guard, stage, learned)

    def admit(rows, goals_error, total):
        checks = dict(equilibrium=bool(max(row["equilibrium"] for row in rows) <= 1e-10),
                      energy=bool(max(row["energy_J"] for row in rows) <= 1e-8),
                      dissipation=bool(min(row["dissipation_J"] for row in rows) >= 0.),
                      individual_goals=bool(np.max(goals_error) <= 1e-6),
                      cumulative_time=bool(total["time"] <= 1e-5))
        return ("PASS" if all(checks.values()) else "HOLD"), {
            "rule": "Manufactured fixed-support conservation", "checks": checks,
            "goal_errors_m": goals_error.tolist(), "cumulative_time_error_m": total["time"], "phase_rows": rows,
        }

    outputs = {}
    candidates = {}
    source_id = signature(source)
    output.mkdir()
    setup_s = perf_counter() - eager
    for mode in (ForecastMode.REFERENCE, ForecastMode.HYBRID):
        name = f"numerical:{source['carrier']}:{mode}"
        identity = ForecastIdentity(name, "MANUFACTURED", elasticity_id, recipe, signature({"events": []}))
        runtime = ForecastRuntime(output / str(mode), trajectory_id=name)
        runtime.root.mkdir()
        zeros = np.zeros(n)
        runtime.initialize({"U": zeros, "Q": zeros, "D": np.ones(n), "PreviousIncrement": zeros},
                           identity=identity, clock_s=0, event_cursor=0, source_sha256=source_id,
                           budget={"time": 0.})
        operator = PhysicalForecastOperator(
            identity=identity, event_cursor=0, cohorts=(), factors=factors.__getitem__, substep=substep,
            goals=lambda full, fine: np.abs([
                np.mean((full["U"] - fine["U"])[goals]),
                np.mean(full["U"] - fine["U"])]), adjudicate=admit)
        stamp = perf_counter()
        result = run_forecast(runtime, operator, target_s=pairs*dt, step_s=dt, mode=mode,
                              next_event=lambda _: None)
        cold = runtime.current()
        if cold.admission["fields"] != result.frontier.admission["fields"]:
            raise ValueError("Invalid integrated manufactured restart")
        candidates[str(mode)] = cold.fields
        outputs[str(mode)] = dict(
            reached_s=cold.clock_s, pairs=len(result.accepted_steps), stop=result.stop_reason,
            learned_pairs=sum(step.actual_route in _ACCEPTED_LEARNED for step in result.accepted_steps),
            routes=Counter(step.actual_route for step in result.accepted_steps), elapsed_s=perf_counter()-stamp,
            Q_sha256=array_digest(cold.fields["Q"]), attempts=result.attempts)
    displacement_error = float(np.max(np.abs(candidates["REFERENCE"]["U"] - candidates["HYBRID"]["U"])))
    memory_error = float(np.max(np.abs(candidates["REFERENCE"]["Q"] - candidates["HYBRID"]["Q"])))
    (output / "LINEAR_WITNESSES.json").write_text(json.dumps(work, indent=2, allow_nan=False) + "\n",
                                                  encoding="utf-8")
    return dict(carrier=source["carrier"], preserved_fields=4, dofs=n, setup_s=setup_s,
                displacement_difference_m=displacement_error, memory_difference_m=memory_error, outputs=outputs)


def main(args):
    if digest(args.checkpoint) != args.sha256:
        raise ValueError("Changed frozen experiment weights")
    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    config = checkpoint["signature"]
    model = UnifiedPhysicsPSE(residual_conditioned=True, width=config["width"], levels=config["levels"],
                              processor_size=config["processor_size"]).eval()
    load_schema_checkpoint(model, checkpoint)
    if int(checkpoint["epoch"]) <= 0:
        raise ValueError("Use trained weights")
    # A distinct reserved numerical round; choose the first three of each topology family before execution.
    cases = register("full", independent_round=2)["sources"]["independent"]
    chosen = cases[:3] + cases[6:9]
    if args.carrier:
        chosen = [source for source in chosen if source["carrier"] == args.carrier]
        if not chosen:
            raise ValueError("Select one of the six predeclared independent carriers")
    args.output.mkdir(parents=True)
    summary = [run_case(args.output / source["carrier"].replace(":", "_"), source, model, args.pairs)
               for source in chosen]
    result = dict(scope="MANUFACTURED_COUPLED_MAXWELL_3D_FORECAST", cases=summary,
                  requested_pairs_each=args.pairs, checkpoint_sha256=args.sha256, clock_step_s=1_972_350)
    (args.output / "RESULT.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({row["carrier"]: row["outputs"]["HYBRID"]["routes"] for row in summary}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--pairs", type=int, choices=range(1, 9), default=8)
    cli.add_argument("--carrier")
    cli.add_argument("--output", type=Path, required=True)
    main(cli.parse_args())
