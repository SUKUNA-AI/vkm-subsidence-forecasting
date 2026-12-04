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
    target = begin + duration * args.steps
    adopted.require(args.steps >= 1 and target < bound.window.finish_s,
                    "Requested rollout crosses the next causal calendar event")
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
        start_s=begin, target_s=target, steps_requested=args.steps,
        factor_profile=profile_ref, max_wall_s=args.max_wall_s,
        provider_config=config_ref, original_factor_cache_at_selection_s=cache_at_selection,
        implementation=adopted.pin(Path(__file__)), calendar_write=False,
        observation_values_loaded=False, post_origin_native_checkpoint_loaded=False,
    )
    put_receipt(args.output / "PROGRAM.json", metadata)

    records = []
    learned_used = False
    actual_deterministic = False
    try:
        routes, capabilities, direct_costs, experiment, override_factors, provider_readback = {}, {}, {}, {}, {}, {}
        reference_fields = {key: value.copy() for key, value in fields.items()}
        reference_tally = dict(bound.tally)
        comparison_times = {}
        compared = []
        candidate_path_s = 0.0
        engine = bound.engine
        accepted_end = begin
        comparator = None
        if candidate_factory is not None:
            provider_begin = time.monotonic()
            routes, capabilities, direct_costs, experiment, override_factors, provider_readback = candidate_factory(
                adopted=adopted, bound=bound, matrix_sha256=original_digests,
                binding=evidence, factor_profile=profile_ref, config=config, output=args.output,
            )
            comparison_times["provider_prepare_s"] = time.monotonic() - provider_begin
            if args.task == "G58":
                from scipy import sparse
                from run_scoped_r0 import audit_step

                goal_ref = adopted.pin(config["pl12_goals"]["path"], config["pl12_goals"]["sha256"])
                profile = sparse.load_npz(goal_ref["path"]).tocsr()[2:]
                comparator = lambda old, new, old_step, new_step: audit_step(
                    bound.model, profile, old, new, old_step, new_step,
                )

        for index in range(args.steps):
            ordinal = index + 1
            step_root = args.output if args.steps == 1 else args.output / f"step_{ordinal:02d}"
            step_root.mkdir(exist_ok=True)
            end = begin + duration
            separate_reference_s = 0.0
            initial_digest = engine.fields_sha(fields)

            def accept(candidate, step):
                nonlocal reference_fields, reference_tally, separate_reference_s
                baseline_start = time.monotonic()
                reference = copy.copy(bound)
                reference.tally = dict(reference_tally)
                reference.factors = dict(bound.factors)
                reference.factor_refs = dict(bound.factor_refs)
                for dt, digest in original_digests.items():
                    adopted.require(matrix_digest(reference.factor(dt)["A"]) == digest,
                                    "Authoritative comparison factor differs from its pinned source")
                base, base_step, _ = advance_dispatched(
                    adopted, reference, reference_fields, begin, end, step_root / "comparison",
                    routes_by_dt={}, capabilities={}, direct_costs={},
                )
                reference_fields, reference_tally = base, reference.tally
                if comparator is None:
                    error = compare_states(bound.model, base, candidate)
                    admitted = (step["status"] == "PASS"
                                and max(error["protected_goals_abs_m"]) <= PROTECTED_GOAL_TOLERANCE_M)
                else:
                    admitted, error = comparator(base, candidate, base_step, step)
                compared.append(error)
                separate_reference_s += time.monotonic() - baseline_start
                return admitted

            solve_begin = time.monotonic()
            result, step, provenance = advance_dispatched(
                adopted, bound, fields, begin, end, step_root / "candidate",
                routes_by_dt=routes, capabilities=capabilities, direct_costs=direct_costs,
                accept=accept if candidate_factory is not None else None,
                experiment_by_dt=experiment, pinned_matrix_sha256=original_digests,
                factor_overrides=override_factors,
            )
            path_s = time.monotonic() - solve_begin - separate_reference_s
            candidate_path_s += path_s
            comparison_times[f"authoritative_state_comparison_{ordinal:02d}_s"] = separate_reference_s
            for dt, factor in bound.factors.items():
                adopted.require(matrix_digest(factor["A"]) == original_digests[dt],
                                "Opened authoritative factor differs from its pinned source")
            if compared and provenance["physical_route"] != "FALLBACK_AFTER_PHYSICAL_REJECTION":
                bound.tally["solver_and_memory"] += max(compared[-1]["protected_goals_abs_m"])
                engine.validate_budget(engine.budget_record(bound.tally))
            checkpoint = engine.detached(
                step_root, "P05_DISPATCH_NATIVE.npz", result, end,
                "P05 detached paired native step from exact starting state",
                adopted.pin(args.output / "PROGRAM.json"),
            )
            engine.compare(engine.birth.b14.reopened(checkpoint), result)
            chosen = provenance["learned_contribution_committed"]
            used_ports = any(
                row["selected_substep_for_commit"] and row["applied"] != DIRECT and not row["committed_learned"]
                for row in provenance["linear_calls"]
            )
            learned_used = learned_used or chosen
            actual_deterministic = actual_deterministic or used_ports
            evidence = dict(ordinal=ordinal, start_s=begin, end_s=end, prior_state_sha256=initial_digest,
                            state=checkpoint, cold_restart=True, all_state_variables=len(result),
                            original_native_guards=step["status"], accuracy_budget=engine.budget_record(bound.tally),
                            dispatch=adopted.pin(step_root / "candidate" / "SOLVER_DISPATCH.json"),
                            learned_contribution_committed=chosen, deterministic_contribution_committed=used_ports,
                            candidate_path_s=path_s, exact_factor_cache=sorted(bound.factors))
            records.append(evidence)
            put_receipt(step_root / "INTERVAL_RECEIPT.json", evidence)
            accepted_end = end
            fields = result
            begin = end
            if args.task == "G58" and not chosen:
                break

        qualified = (
            len(records) == args.steps
            and (args.task != "G58" or all(item["learned_contribution_committed"] for item in records))
        )
        receipt = dict(
            **metadata, status="SCOPED_PASS" if qualified else "HOLD",
            accepted_stage="DETACHED_INTERVAL", state=records[-1]["state"], cold_restart=True,
            accepted_clock_s=accepted_end, original_native_guards=records[-1]["original_native_guards"],
            accuracy_budget=engine.budget_record(bound.tally), completed_steps=records,
            provider=provider_readback, separately_timed_comparison=comparison_times,
            original_factor_cache_after_accepted_policy_s=sorted(bound.factors),
            native_factor_bindings=bound.factor_refs, state_comparisons=compared,
            candidate_path_s=candidate_path_s, elapsed_s=time.monotonic() - started,
            learned_contribution_committed=learned_used,
            deterministic_contribution_committed=actual_deterministic,
            all_state_variables=len(fields), no_strict_line_or_calendar_commit=True,
        )

    except (ArithmeticError, AssertionError, OSError, RuntimeError, TypeError, ValueError) as error:
        receipt = dict(**metadata, status="HOLD", error=f"{type(error).__name__}: {error}",
                       elapsed_s=time.monotonic() - started, completed_steps=records,
                       learned_contribution_committed=learned_used,
                       deterministic_contribution_committed=actual_deterministic)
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
    parse.add_argument("--steps", type=int, choices=range(1, 9), default=1)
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
