"""Register the exact A2 signed support route for the P05 native dispatcher."""
import hashlib
from pathlib import Path
from statistics import median

import numpy as np

from native_dispatch import Cost, Route, TrialSolution, put_receipt
from signed_native import build_signed_provider
from vkm_world.representations.world0.solver_capability import Capability


KEY = "B22_SIGNED_B20_PREDECESSOR_WITH_RECONSTRUCTED_NATIVE_COMPLIANCE"


def bind_native_routes(*, adopted, bound, matrix_sha256, binding, factor_profile, config, output):
    signed_ref = adopted.pin(config["signed_qualification"]["path"], config["signed_qualification"]["sha256"])
    readback = adopted.read(signed_ref)
    baseline = adopted.read(factor_profile)
    source = adopted.pin(Path(build_signed_provider.__code__.co_filename), config["signed_provider_sha256"])
    adopted.require(
        readback["status"] == "SCOPED_PASS" and readback["survived_original_full_physical_guards"]
        and len(readback["physical_cases"]) >= 4
        and baseline["status"] == "SCOPED_PASS" and baseline["case"] == "B23"
        and config["profile"] in {"cost", "cold_matched"},
        "Complete native signed-cut route needs unchanged physical qualification",
    )
    choices, capability, direct_costs, experiment, overrides = {}, {}, {}, {}, {}
    observations = dict(signed_qualification=signed_ref, signed_provider=source,
                        factor_profile=factor_profile, setup=dict(), mode=config["profile"])

    for dt, digest in matrix_sha256.items():
        key = str(dt)
        control = baseline["profile"][key]
        report = readback["operator_profiles"][key]
        proof = report["changed_spd_proof"]
        rank = report["rank_ladder"][-1]
        normal_controls = report["independent_controls"]
        if (control["matrix_digest"] != digest or rank < 1
                or not all(item["passed"] for item in normal_controls)
                or control["factor_capability"] != "SPD_ADOPTED_CHOLESKY_WITH_EXACT_MATCH"
                or proof["positive_cholesky_pivot_min"] <= 0):
            raise ValueError("Exact signed operator and original factor class differ from qualified evidence")
        capability[dt] = Capability(digest, "SPD", "PCG", "A2 reference factor-bound original B23 SPD", None)
        direct_times = baseline["batch"][key][0]["scalar"]
        route_times = [item["seconds"] for item in readback["rank_traces"][key] if item["status"] == "PASS"]
        if not direct_times or len(route_times) < 4:
            raise ValueError("Matched measured route costs are missing")
        direct_p95 = float(np.quantile(direct_times, 0.95))
        route_p95 = float(np.quantile(route_times, 0.95))
        remaining_rhs = 2 if dt == min(matrix_sha256) else 1
        direct_costs[dt] = Cost(control["authoritative_cold_reopen_seconds"], direct_p95,
                                max(0.0, direct_p95 - median(direct_times)), remaining_rhs,
                                dt in bound.factors, True)
        measured_setup = report["old_cold_reopen_seconds"] + report["setup_seconds"]
        cost = Cost(measured_setup, route_p95, max(0.0, route_p95 - median(route_times)),
                    remaining_rhs, False, True)
        evidence = output / f"QUALIFICATION_{dt}.json"
        put_receipt(evidence, dict(
            status="SCOPED_PASS", scope="NATIVE_NUMERICAL_DISPATCH_ADMISSION",
            matrix_sha256=digest, dt_s=dt, kind="DETERMINISTIC", original_operator_guard=True,
            prior_four_interval_case=signed_ref, exact_native_factor_profile=factor_profile,
            independent_controls=len(normal_controls), signed_port_rank=rank,
        ))
        evidence_sha = hashlib.sha256(evidence.read_bytes()).hexdigest()
        staged = {}
        def prepare(dt=dt, key=key, cache=staged):
            if dt not in cache:
                original_before = set(bound.factors)
                result, evidence = build_signed_provider(
                    bound, Path(config["history"]), signed_ref, factor_profile, dt,
                )
                if set(bound.factors) != original_before:
                    raise ValueError("Signed route unexpectedly populated the authoritative factor cache")
                observations["setup"][key] = evidence
                cache[dt] = result
            return cache[dt]

        def solve(rhs, prepare=prepare):
            factor = prepare()
            return TrialSolution(factor["solve"](rhs), "DETERMINISTIC", 1)

        choices[dt] = [Route(KEY, "DETERMINISTIC", digest, dt, frozenset({"SPD"}),
                             evidence, evidence_sha, cost, solve)]
        overrides[dt, KEY] = prepare
        if config["profile"] == "cold_matched":
            experiment[dt] = KEY
    return choices, capability, direct_costs, experiment, overrides, observations
