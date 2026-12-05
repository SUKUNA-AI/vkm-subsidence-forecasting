"""Bind a frozen coarse CUDA solver to a matched actual B23 state transition."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse
import torch

from vkm_world.representations.world0.batched_native_pcg import (
    csr_matmul, csr_to_device, equilibrate, solve, verify_original,
)
from learned_coarse import additive_inverse, checked_gram
from native_binding import matrix_digest
from native_dispatch import Cost, Route, TrialSolution, put_receipt
from vkm_world.representations.world0.solver_capability import Capability


KEY = "PHYSICSNEMO_FIXED_COARSE_PCG"


@dataclass(frozen=True)
class NativePcgProfile:
    action_layout: str
    coarse_layout: str
    source: dict


def bind_pcg_profile(adopted, reference, digest, dt):
    """Bind the scalar layout choice to the exact qualified P06 CUDA regime."""
    pin = adopted.pin(reference["path"], reference["sha256"])
    receipt = adopted.read(pin)
    if (receipt.get("status") != "SCOPED_PASS"
            or receipt.get("scope") != "P06_GUARDED_NATIVE_PCG_PROFILE"
            or receipt.get("matrix_digest") != digest or receipt.get("dt_s") != dt
            or receipt.get("rhs_width") != 1 or receipt.get("original_operator_guard") is not True
            or receipt.get("action_layout") not in {"row", "column", "matvec_columns"}
            or receipt.get("coarse_layout") not in {"row", "column"}):
        raise ValueError("P06 PCG profile does not bind this exact scalar native solve")
    runtime = receipt["runtime"]
    if (runtime["torch"] != str(torch.__version__) or runtime["cuda"] != torch.version.cuda
            or not torch.cuda.is_available()
            or runtime["device"] != torch.cuda.get_device_name()
            or tuple(runtime["capability"]) != torch.cuda.get_device_capability()):
        raise ValueError("P06 PCG profile was measured in a different CUDA runtime")
    return NativePcgProfile(receipt["action_layout"], receipt["coarse_layout"], pin)


def make_native_trial(adopted, bound, dt, digest, basis, protected_goals, iteration_limit, attempts, *,
                      pcg_profile=None):
    """Reuse the fixed coarse branch and original FP64 acceptance on one exact operand."""
    staged = {}

    def prepare(dt=dt, digest=digest, pins=basis, cache=staged):
        if cache:
            return cache
        factor = bound.factor(dt)
        original = factor["A"]
        if matrix_digest(original) != digest:
            raise ValueError("Current physical factor does not use this frozen numerical operator")
        working, scale, _ = equilibrate(original)
        if (working != working.T).nnz:
            raise ValueError("Fixed PCG requires the qualified symmetric FP64 working matrix")
        resident = csr_to_device(working)
        prepared = {}
        for category, pin in pins.items():
            reference = adopted.pin(pin["path"], pin["sha256"])
            z = sparse.load_npz(reference["path"]).tocsr()
            decomposition = checked_gram(working, z)
            layout = pcg_profile.coarse_layout if pcg_profile is not None else None
            prepared[category] = additive_inverse(working, z, decomposition, device=resident.device,
                                                  cached_inverse_layout=layout)
        cache.update(original=original, authority=factor["solve"], resident=resident, scale=scale,
                     preconditioners=prepared)
        return cache

    def trial(rhs, prepare=prepare):
        setup_start = perf_counter()
        factor = prepare()
        setup_s = perf_counter() - setup_start
        scaled = torch.as_tensor((rhs / factor["scale"])[:, None], dtype=torch.float64, device="cuda")
        preconditioners = factor["preconditioners"]
        learned = preconditioners["LEARNED"]
        classical = preconditioners["CLASSICAL"]

        # Measure the actual first fixed-inverse action relative to the equal-rank baseline.
        readback_started = perf_counter()
        matched = classical(scaled)
        effect = torch.linalg.vector_norm(learned(scaled) - matched) / torch.linalg.vector_norm(matched).clamp_min(
            torch.finfo(torch.float64).tiny)
        effect = float(effect)
        if not np.isfinite(effect):
            raise ValueError("Nonfinite initial learned action relative to matched classical basis")
        mechanism_check_s = perf_counter() - readback_started
        actual_started = perf_counter()
        weights = torch.as_tensor(factor["scale"][:, None], dtype=torch.float64, device="cuda")
        layout = pcg_profile.action_layout if pcg_profile is not None else "row"
        candidate = solve(lambda block: csr_matmul(factor["resident"], block, layout=layout), learned, scaled,
                          max_iterations=iteration_limit, residual_weights=weights,
                          resident_optimized=pcg_profile is not None)
        value = candidate.solution.cpu().numpy()[:, 0] / factor["scale"]
        solve_s = perf_counter() - actual_started

        reference_started = perf_counter()
        authoritative = factor["authority"](rhs.copy())
        gate = verify_original(factor["original"], rhs[:, None], value[:, None],
                               authoritative[:, None], protected_goals)
        auxiliary_s = perf_counter() - reference_started
        attempts.append(dict(
            setup_s=setup_s, iterative_s=solve_s, independent_reference_validation_s=auxiliary_s,
            learned_mechanism_readback_s=mechanism_check_s, initial_preconditioner_relative_delta=effect,
            iterations=candidate.iterations, termination=candidate.reason,
            pcg_profile=None if pcg_profile is None else pcg_profile.source, **gate))
        fallback = None if gate["accepted"][0] else "ORIGINAL_OPERATOR_RESIDUAL_ENERGY_OR_GOAL_GATE"
        if candidate.reason[0] != "target":
            fallback = f"PCG_{candidate.reason[0]}"
        return TrialSolution(value, "LEARNED_COARSE", candidate.iterations[0], fallback, effect)

    return trial


def bind_native_routes(*, adopted, bound, matrix_sha256, binding, factor_profile, config, output):
    summary_ref = adopted.pin(config["numeric_admission"]["path"], config["numeric_admission"]["sha256"])
    summary = adopted.read(summary_ref)
    expected_model = adopted.pin(summary["frozen_model"]["path"], summary["frozen_model"]["sha256"])
    goals_ref = adopted.pin(config["pl12_goals"]["path"], config["pl12_goals"]["sha256"])
    protected_goals = sparse.load_npz(goals_ref["path"]).tocsr()
    native_goals = sparse.csr_matrix(bound.model["goals"].T)
    if (protected_goals.shape != (33, native_goals.shape[1])
            or (protected_goals[:2] != native_goals).nnz):
        raise ValueError("Frozen G57 goals must retain the exact two native objectives plus 31 PL-12 rows")
    adopted.require(summary["scope"] == "P05_G57_ORIGINAL_GUARDS_NATIVE_NUMERICAL_ADMISSION"
                    and summary["status"] == "SCOPED_PASS" and summary["field_values_used"] is False
                    and config["policy"] in {"cost", "bounded_matched"},
                    "G58 requires frozen independent numerical scope and unchanged gates")
    iteration_limit = int(config["max_iterations"])
    if not 1 <= iteration_limit <= 8096:
        raise ValueError("G58 iteration cap outside the pre-qualified numerical profile")

    routes, capabilities, direct_costs, experiment = {}, {}, {}, {}
    observations = dict(numeric_admission=summary_ref, frozen_model=expected_model, goals=goals_ref,
                        policy=config["policy"], attempts={}, missing_dt=[], pcg_profiles={})
    for dt, digest in matrix_sha256.items():
        key = str(dt)
        operator = summary["operators"].get(key)
        if (operator is None or operator["matrix_digest"] != digest
                or operator["learned_accepted_columns"] < 1
                or operator["goal_reference"] != goals_ref
                or operator["goal_gate_applicable"] is not True
                or operator["original_A_used_in_acceptance"] is not True
                or operator["native_spd_original_factor_verified"] is not True):
            observations["missing_dt"].append(dt)
            continue
        scope_ref = adopted.pin(operator["scope_receipt"]["path"], operator["scope_receipt"]["sha256"])
        basis_ref = adopted.pin(operator["basis_receipt"]["path"], operator["basis_receipt"]["sha256"])
        receipt = adopted.read(basis_ref)
        adopted.require(receipt["status"] == "SCOPED_PASS" and receipt["input_rhs_used"] is False
                        and receipt["matrix"]["matrix_digest"] == digest
                        and receipt["model"]["sha256"] == expected_model["sha256"],
                        "Frozen basis is not independently bound to this exact G58 linear system")
        basis = {}
        for category in ("LEARNED", "CLASSICAL"):
            proposal, = [item for item in receipt["proposals"] if item["kind"] == category]
            basis[category] = proposal["basis"]
        duration_rhs = 2 if dt == min(matrix_sha256) else 1
        candidate_cost = Cost(operator["learned_setup_s"], operator["learned_solve_p95_s"],
                              operator["learned_timing_uncertainty_s"], duration_rhs, False, True)
        direct_costs[dt] = Cost(operator["direct_setup_s"], operator["direct_solve_p95_s"],
                                operator["direct_timing_uncertainty_s"], duration_rhs, dt in bound.factors, True)
        capabilities[dt] = Capability(digest, "SPD", "PCG", "G57 exact original factor witness", None)
        observations["attempts"][key] = []
        reference = config.get("pcg_profiles", {}).get(key)
        profile = bind_pcg_profile(adopted, reference, digest, dt) if reference is not None else None
        if profile is not None:
            observations["pcg_profiles"][key] = profile.source
        trial = make_native_trial(
            adopted, bound, dt, digest, basis, protected_goals, iteration_limit, observations["attempts"][key],
            pcg_profile=profile,
        )

        qual_path = output / f"QUALIFICATION_G58_{dt}.json"
        put_receipt(qual_path, dict(
            status="SCOPED_PASS", scope="NATIVE_NUMERICAL_DISPATCH_ADMISSION",
            matrix_sha256=digest, dt_s=dt, kind="LEARNED_COARSE", original_operator_guard=True,
            model_sha256=expected_model["sha256"], numerical_reference=scope_ref, basis_receipt=basis_ref,
        ))
        qual_sha = hashlib.sha256(qual_path.read_bytes()).hexdigest()
        routes[dt] = [Route(KEY, "LEARNED_COARSE", digest, dt, frozenset({"SPD"}),
                            qual_path, qual_sha, candidate_cost, trial)]
        if config["policy"] == "bounded_matched":
            experiment[dt] = KEY
    return routes, capabilities, direct_costs, experiment, {}, observations
