"""Run one detached, exact B23 interval through the adaptive native hook."""

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

_p04 = Path(__file__).resolve().parents[1] / "amhf_p04"
if _p04.is_dir():
    sys.path.insert(0, str(_p04))

from native_binding import DT_S, bind_origin, matrix_digest, parser
from native_dispatch import DIRECT, advance_dispatched, put_receipt
from native_hook import PROTECTED_GOAL_TOLERANCE_M, compare_states


def plugin(path, expected):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError("Solver provider source changed before execution")
    name = f"native_dispatch_provider_{digest[:12]}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError("Solver provider must be a local Python file")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.bind_native_routes


def run(args, candidate_factory=None):
    started = time.monotonic()
    adopted, bound, fields, origin_ref, _, origin = bind_origin(args)
    evidence_ref = adopted.pin(args.binding, args.binding_sha256)
    evidence = adopted.read(evidence_ref)
    adopted.require(evidence["origin"] == origin_ref and evidence["dt_s"] == DT_S,
                    "Exact native origin and operator bindings diverged")
    begin = origin["clock_s"]
    duration = args.duration or DT_S
    end = begin + duration
    original_tally = dict(bound.tally)
    profile_ref = None
    if duration == DT_S:
        original_digests = {
            duration: evidence["outputs"]["A_NATIVE_CSR"]["matrix_digest"],
            duration // 2: evidence["outputs"]["A_HALF_NATIVE_CSR"]["matrix_digest"],
        }
    else:
        adopted.require(duration == bound.engine.DT and args.factor_profile is not None,
                        "Non-default durations require the exact measured B23 factor profile")
        profile_ref = adopted.pin(args.factor_profile, args.factor_profile_sha256)
        report = adopted.read(profile_ref)
        adopted.require(report["status"] == "SCOPED_PASS" and report["case"] == "B23",
                        "Factor profile does not bind qualified B23 operators")
        original_digests = {dt: report["profile"][str(dt)]["matrix_digest"]
                            for dt in (duration, duration // 2)}
    config_ref = adopted.pin(args.config, args.config_sha256) if args.config else None
    config = adopted.read(config_ref) if config_ref else {}
    if args.warm:
        for dt, digest in original_digests.items():
            adopted.require(matrix_digest(bound.factor(dt)["A"]) == digest,
                            "Warm-up factor differs from exact reference")
    cache_at_selection = sorted(bound.factors)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    metadata = dict(
        task=args.task,
        scope="DETACHED_NATIVE_B23_FIXED_SUPPORT_PAIRED_INTERVAL",
        origin=origin_ref, operator_authority=evidence_ref,
        start_s=begin, stop_s=end, factor_profile=profile_ref, max_wall_s=args.max_wall_s,
        provider_config=config_ref, original_factor_cache_at_selection_s=cache_at_selection,
        implementation=adopted.pin(Path(__file__)), calendar_write=False,
        observation_values_loaded=False, post_origin_native_checkpoint_loaded=False,
    )
    put_receipt(args.output / "PROGRAM.json", metadata)

    try:
        routes, capabilities, direct_costs, experiment, override_factors, provider_readback = {}, {}, {}, {}, {}, {}
        comparison_times = {}
        comparison = []
        accept = None
        if candidate_factory is not None:
            provider_begin = time.monotonic()
            routes, capabilities, direct_costs, experiment, override_factors, provider_readback = candidate_factory(
                adopted=adopted, bound=bound, matrix_sha256=original_digests,
                binding=evidence, factor_profile=profile_ref, config=config, output=args.output,
            )
            comparison_times["provider_prepare_s"] = time.monotonic() - provider_begin

            def accept(candidate, step):
                baseline_start = time.monotonic()
                reference = copy.copy(bound)
                reference.tally = dict(original_tally)
                reference.factors = dict(bound.factors)
                reference.factor_refs = dict(bound.factor_refs)
                for dt, digest in original_digests.items():
                    adopted.require(matrix_digest(reference.factor(dt)["A"]) == digest,
                                    "Authoritative comparison factor differs from its pinned source")
                base, _, _ = advance_dispatched(
                    adopted, reference, fields, begin, end, args.output / "comparison",
                    routes_by_dt={}, capabilities={}, direct_costs={},
                )
                comparison_times["separate_authoritative_state_comparison_s"] = time.monotonic() - baseline_start
                error = compare_states(bound.model, base, candidate)
                comparison.append(error)
                return (step["status"] == "PASS"
                        and max(error["protected_goals_abs_m"]) <= PROTECTED_GOAL_TOLERANCE_M)

        solve_begin = time.monotonic()
        result, step, provenance = advance_dispatched(
            adopted, bound, fields, begin, end, args.output / "candidate",
            routes_by_dt=routes, capabilities=capabilities, direct_costs=direct_costs,
            accept=accept, experiment_by_dt=experiment, pinned_matrix_sha256=original_digests,
            factor_overrides=override_factors,
        )
        solve_s = time.monotonic() - solve_begin - comparison_times.get("separate_authoritative_state_comparison_s", 0.0)
        for dt, factor in bound.factors.items():
            adopted.require(matrix_digest(factor["A"]) == original_digests[dt],
                            "Opened authoritative factor differs from its pinned source")
        engine = bound.engine
        if comparison and provenance["physical_route"] != "FALLBACK_AFTER_PHYSICAL_REJECTION":
            bound.tally["solver_and_memory"] += max(comparison[-1]["protected_goals_abs_m"])
            engine.validate_budget(engine.budget_record(bound.tally))
        saved = engine.detached(
            args.output, "P05_DISPATCH_NATIVE.npz", result, end,
            "P05 detached paired native step from exact origin", adopted.pin(args.output / "PROGRAM.json"),
        )
        engine.compare(engine.birth.b14.reopened(saved), result)
        learned_used = provenance["learned_contribution_committed"]
        actual_deterministic = any(
            row["selected_substep_for_commit"] and row["applied"] != DIRECT and not row["committed_learned"]
            for row in provenance["linear_calls"]
        )
        learned_target = args.task == "G58"
        status = "SCOPED_PASS" if not learned_target or learned_used else "HOLD"
        receipt = dict(
            **metadata, status=status, accepted_stage="DETACHED_INTERVAL", state=saved, cold_restart=True,
            prior_state_unchanged=provenance["prior_fields_unchanged"],
            original_native_guards=step["status"], accuracy_budget=engine.budget_record(bound.tally),
            dispatch=adopted.pin(args.output / "candidate" / "SOLVER_DISPATCH.json"),
            provider=provider_readback, separately_timed_comparison=comparison_times,
            original_factor_cache_after_accepted_policy_s=sorted(bound.factors),
            native_factor_bindings=bound.factor_refs,
            state_comparisons=comparison, candidate_path_s=solve_s, elapsed_s=time.monotonic() - started,
            learned_contribution_committed=learned_used,
            deterministic_contribution_committed=actual_deterministic,
            all_state_variables=len(result), no_strict_line_or_calendar_commit=True,
        )
    except (ArithmeticError, AssertionError, OSError, RuntimeError, TypeError, ValueError) as error:
        receipt = dict(**metadata, status="HOLD", error=f"{type(error).__name__}: {error}",
                       elapsed_s=time.monotonic() - started, learned_contribution_committed=False)
        put_receipt(args.output / "NATIVE_DISPATCH_RECEIPT.json", receipt)
        raise
    put_receipt(args.output / "NATIVE_DISPATCH_RECEIPT.json", receipt)
    return receipt


def main():
    parse = parser(__doc__)
    parse.add_argument("--binding", type=Path, required=True)
    parse.add_argument("--binding-sha256", required=True)
    parse.add_argument("--provider", type=Path)
    parse.add_argument("--provider-sha256")
    parse.add_argument("--config", type=Path)
    parse.add_argument("--config-sha256")
    parse.add_argument("--factor-profile", type=Path)
    parse.add_argument("--factor-profile-sha256")
    parse.add_argument("--duration", type=int)
    parse.add_argument("--task", choices=("E15", "G58"), default="E15")
    parse.add_argument("--warm", action="store_true")
    args = parse.parse_args()
    for input_path, digest in ((args.provider, args.provider_sha256), (args.config, args.config_sha256),
                               (args.factor_profile, args.factor_profile_sha256)):
        if bool(input_path) != bool(digest):
            parse.error("Bind each optional input to its exact SHA-256")
    receipt = run(args, plugin(args.provider, args.provider_sha256) if args.provider else None)
    print(json.dumps({key: receipt[key] for key in
                      ("task", "status", "cold_restart", "learned_contribution_committed",
                       "deterministic_contribution_committed", "elapsed_s")}), flush=True)


if __name__ == "__main__":
    main()
