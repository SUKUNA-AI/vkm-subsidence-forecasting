"""Verify independent parameterized Maxwell trajectories through the shared physical runtime."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import factorized

from vkm_world.representations.world0 import maxwell_coefficients as maxwell
from vkm_world.representations.world0.event_state_io import array_digest, signature
from vkm_world.representations.world0.forecast_runtime import (
    ForecastIdentity, ForecastMode, ForecastRuntime, run_forecast,
)
from vkm_world.representations.world0.physical_forecast_operator import (
    PhysicalForecastOperator, PhysicalPhase, TimedOperator,
)
from vkm_world.representations.world0.solver_capability import matrix_fingerprint


def verify_scenario(output, *, rate, drive, step, size):
    """Solve the same heterogeneous fixed-support equations on an own prehistory."""
    address = np.arange(size)
    centers = (address + .5) / size
    coupling = sparse.diags((-np.ones(size-1), np.r_[1., np.full(size-2, 2.), 1.],
                             -np.ones(size-1)), (-1, 0, 1), format="csr")
    instantaneous = coupling + sparse.diags(2. + .8 * (centers > .51), format="csr")
    relaxation = sparse.diags(.4 + .25 * (centers > .51), format="csr")
    groups = (maxwell.MaxwellGroup(rate, relaxation),)
    settings = dict(size=size, rate_s=rate, prospective_drive=drive,
                    elastic=matrix_fingerprint(instantaneous), maxwell=matrix_fingerprint(relaxation))
    recipe = signature(settings)

    def load(clock):
        prehistory = 1e-3 * (1. + min(clock, 64) / 64) * (1. + np.cos(3.2 * centers))
        future = drive * max(clock - 64, 0) / 128 * 1e-3 * np.sin(np.pi * centers) ** 2
        return prehistory + future

    def prepare(duration):
        ratio = maxwell.ratios(groups, duration)
        matrix = maxwell.tangent(instantaneous, groups, ratio).tocsc()
        return TimedOperator(duration, matrix_fingerprint(matrix), (ratio, factorized(matrix)))

    factors = {dt: prepare(dt) for dt in {8, step, step // 2}}

    def advance(fields, end, prepared):
        ratio, solve = prepared.factors
        external = load(end)
        u = solve(external + maxwell.memory_load(groups, fields["Q"][None, :], ratio))
        q = maxwell.update(fields["Q"][None, :], u, ratio)[0]
        stored, lost, endpoint = maxwell.work_terms(
            instantaneous, groups, ratio, fields["U"], u, fields["Q"][None, :], q[None, :])
        rhs = instantaneous @ u - relaxation @ q
        residual = float(np.linalg.norm(rhs - external) / np.linalg.norm(external))
        work = float(external @ (u - fields["U"]))
        defect = abs(stored + lost + endpoint - work) / max(abs(work), 1e-20)
        return {**fields, "U": u, "Q": q}, dict(residual=residual, work_relative=defect,
                                              dissipation=lost, work=work)

    def substep(context, prepared, mode):
        if mode is not ForecastMode.REFERENCE:
            raise ValueError("This parameter verification uses the original direct operator")
        endpoint, ledger = advance(context.parent_fields, context.end_s, prepared)
        return PhysicalPhase(endpoint, ledger, ledger)

    def adjudicate(rows, error, budget):
        valid = all(row["residual"] <= 1e-10 and row["work_relative"] <= 1e-9 and
                    row["dissipation"] >= 0. for row in rows)
        valid &= bool(np.max(error) <= 1e-5 and budget["time"] <= 1e-4)
        return ("PASS" if valid else "HOLD"), {"fixed_support_model": True, "phase_rows": rows}

    initial = {"U": factorized(instantaneous.tocsc())(load(0)), "Q": np.zeros(size), "D": np.ones(size)}
    for clock in range(8, 65, 8):
        initial, ledger = advance(initial, clock, factors[8])
        if ledger["work_relative"] > 1e-9 or ledger["residual"] > 1e-10:
            raise ValueError("Scenario prehistory did not qualify")
    start_memory = array_digest(initial["Q"])
    identity = ForecastIdentity(
        "P11-MAXWELL-" + output.name, "manufactured-heterogeneous-fixed-support",
        settings["elastic"], recipe, signature({"events": []}))
    output.mkdir()
    runtime = ForecastRuntime(output / "state", trajectory_id=identity.trajectory_id)
    runtime.root.mkdir()
    runtime.initialize(initial, identity=identity, clock_s=64, event_cursor=0, source_sha256=recipe,
                       budget={"time": 0.})
    goal = np.vstack((np.full(size, 1./size), np.where(centers < .5, 1./size, -1./size)))
    operator = PhysicalForecastOperator(
        identity=identity, event_cursor=0, cohorts=(), factors=factors.__getitem__, substep=substep,
        goals=lambda full, fine: np.abs(goal @ (full["U"] - fine["U"])), adjudicate=adjudicate)
    result = run_forecast(runtime, operator, target_s=192, step_s=step, mode=ForecastMode.REFERENCE,
                          next_event=lambda _: None)
    if result.stop_reason:
        raise ValueError(result.stop_reason)
    cold = ForecastRuntime(runtime.root, trajectory_id=identity.trajectory_id).current()
    if cold.admission["fields"] != result.frontier.admission["fields"]:
        raise ValueError("Cannot cold-reopen the parameterized scenario")
    return {"scenario": output.name,**settings, "accepted_intervals": len(result.accepted_steps),
            "step_s": step, "frontier_clock_s": cold.clock_s, "prehistory_Q_sha256": start_memory,
            "end_Q_sha256": array_digest(cold.fields["Q"]), "target_values_m": (goal @ cold.fields["U"]).tolist(),
            "cumulative_embedded_time_error_m": cold.budget["time"], "manifest_sha256": cold.manifest_sha256}


def main(output):
    output.mkdir()
    scenarios = [verify_scenario(output / name, rate=rate, drive=drive, step=step, size=4096)
                 for name, rate, drive, step in (("slow_8", 1./160., .1, 8),
                                                ("slow_4", 1./160., .1, 4),
                                                ("fast_4", 1./56., .1, 4),
                                                ("fast_shifted_force_4", 1./56., -.15, 4))]
    result = {"scope": "MANUFACTURED_NUMERICAL_SCENARIOS_NOT_SKRU1",
              "rate_variants_regenerate_prehistory": True, "cases": scenarios}
    out = output / "SCENARIO_VERIFICATION.json"
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    main(cli.parse_args().output)
