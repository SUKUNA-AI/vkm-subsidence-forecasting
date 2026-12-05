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
        and config["profile"] in {"cost", "cold_matched", "fresh_factor"},
        "Complete native signed-cut route needs unchanged physical qualification",
    )
    choices, capability, direct_costs, experiment, overrides = {}, {}, {}, {}, {}
    observations = dict(signed_qualification=signed_ref, signed_provider=source,
                        factor_profile=factor_profile, setup=dict(), mode=config["profile"])

    fresh_cost = {}
    if config["profile"] == "fresh_factor":
        if bound.factors:
            raise ValueError("Measured fresh-target profile requires an initially empty target-factor process cache")
        observations["exact_target_files_preserved"] = True
        observations["fresh_target_policy_scope"] = (
            "Simulated target factor unavailability; build costs measured independently on exact "
            "operator, compliant with detached original fallback"
        )
        observations["full_native_factor_rebuild_receipts"] = []
        for source_ref in config["fresh_target_build_receipts"]:
            reference = adopted.pin(source_ref["path"], source_ref["sha256"])
            artifact = adopted.read(reference)
            if (artifact["status"] != "SCOPED_PASS" or artifact["case"] != factor_profile
                    or artifact["actual_operator"] != "B23" or artifact["measured_first_factorization"] is not True):
                raise ValueError("Fresh-target cost is not measured on the exact qualified factor profile")
            observations["full_native_factor_rebuild_receipts"].append(reference)
            for key, row in artifact["rows"].items():
                if key in fresh_cost or row["status"] != "SCOPED_PASS":
                    raise ValueError("Distinct successful fresh setup receipts required")
                fresh_cost[key] = row
        if set(fresh_cost) != {str(dt) for dt in matrix_sha256}:
            raise ValueError("Measure complete factor setup for both exact full and half durations")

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
        direct_setup_s = control["authoritative_cold_reopen_seconds"]
        if fresh_cost:
            row = fresh_cost[key]
            if row["matrix_digest"] != digest or row["original_fp64_relative_residual"] > 1e-10:
                raise ValueError("Fresh native build does not bind exact independently qualified operator")
            direct_setup_s = row["cold_target_build_plus_copy_s"]
        direct_costs[dt] = Cost(direct_setup_s, direct_p95,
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
