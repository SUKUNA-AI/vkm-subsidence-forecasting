"""Run one conditional B24 learned pair on an independently produced own PRE."""

import argparse
import copy
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
from scipy import sparse
import torch

_p04 = Path(__file__).resolve().parents[1] / "amhf_p04"
if _p04.is_dir():
    sys.path.insert(0, str(_p04))

from vkm_world.representations.world0.batched_native_pcg import equilibrate
from learned_coarse import manufactured_slow_modes
from learned_dispatch_provider import KEY, make_native_trial
from native_binding import matrix_digest
from native_dispatch import Cost, Route, advance_dispatched, put_receipt
from run_scoped_r0 import audit_step
from train_fixed_coarse import checked, model_for, ref
from verify_frozen_b24_transport import cast_scope, document, infer
from vkm_world.representations.world0.solver_capability import Capability


def run(args):
    from reopen_own_b24 import reopen_own_b24

    started = time.monotonic()
    torch.set_num_threads(4)
    transfer_ref = dict(path=str(args.transport.resolve()), sha256=args.transport_sha256)
    transfer = document(transfer_ref)
    if (transfer["status"] != "SCOPED_PASS"
            or transfer["scope"] != "B24_FROZEN_BASIS_ON_EXACT_L2_ALGEBRAIC_CARRIER_ONLY"
            or transfer["basis_trained_on_target"] or transfer["archive_native_state_opened"]):
        raise ValueError("A state-free qualified frozen B24 basis is required")
    program = document(transfer["inputs"])
    model_recipe = document(program["training_recipe"])
    pre_geom = document(program["b23_bank"])
    front = document(program["front_receipt"])
    p23, trace, expected_scale, tail = cast_scope(pre_geom, program["l2_layout"], front)
    goal_pin = dict(path=str(args.goal.resolve()), sha256=args.goal_sha256)
    goal23 = sparse.load_npz(checked(goal_pin)).tocsr()
    adopted, bound, fields, own = reopen_own_b24(
        args.history, args.p03_code,
        dict(path=str(args.g60.resolve()), sha256=args.g60_sha256),
        dict(path=str(args.bridge.resolve()), sha256=args.bridge_sha256), args.max_wall_s,
    )
    p24 = sparse.block_diag((p23, sparse.eye(tail, format="csr")), format="csr")
    if (bound.model["P"] != p24).nnz or not np.array_equal(bound.model["D"], expected_scale):
        raise ValueError("Own B24 causal PRE differs from the frozen material/port transfer scope")
    initial_field_digest = bound.engine.fields_sha(fields)
    goals = sparse.hstack((goal23, sparse.csr_matrix((31, tail))), format="csr")
    protected = sparse.vstack((sparse.csr_matrix(bound.model["goals"].T), goals), format="csr")

    model_ref = program["frozen_model"]
    checkpoint = torch.load(checked(model_ref), map_location="cpu", weights_only=True)
    if checkpoint["recipe_sha256"] != program["training_recipe"]["sha256"]:
        raise ValueError("Frozen weights no longer bind the original pre-origin training")
    model = model_for(model_recipe, "cpu")
    model.load_state_dict(checkpoint["state"])
    model.eval()
    args.output.mkdir(parents=True, exist_ok=False)
    basis_folder = args.output / "basis"
    basis_folder.mkdir()
    program_path = args.output / "PROGRAM.json"
    put_receipt(program_path, dict(
        task="G59", scope="OWN_B24_SINGLE_PAIRED_CONDITIONAL_HINDSIGHT_LEARNED_TEST",
        implementation=ref(Path(__file__)), model=model_ref, frozen_B24_transport=transfer_ref,
        old_goal_trace=goal_pin, own_causal_input=own, calendar_write=False, knowledge_scope="known B24 topology only",
        actual_observations_opened=False, training_performed=False, independent_manufactured_seed_base=590900,
    ))

    attempts, candidates, capabilities, direct, experiment, digests = {}, {}, {}, {}, {}, {}
    try:
        # Distinguish machine probing from a state-generating learned candidate.
        for representation in transfer["results"]:
            dt = representation["dt_s"]
            key = str(dt)
            bound.remaining()
            matrix = bound.factor(dt)["A"]
            digest = matrix_digest(matrix)
            if digest != representation["matrix_digest"]:
                raise ValueError("Own B24 native factor differs from its frozen conditional transport recipe")
            working, scale, _ = equilibrate(matrix)
            result = infer(model, working, trace, 1.0 / scale, model_recipe["target_block_rows"],
                           basis_output=basis_folder, label=f"B24_{dt}")
            pins = {category: item["basis"] for category, item in result["results"].items()}
            attempts[key] = dict(fixed_bases=result, numerical_control=[], actual_calls=[])
            sample = manufactured_slow_modes(working, 1, 590900 + dt, family="coupled_bands")[:, 0] / scale
            objective = float(np.max(np.abs(protected @ sample)))
            if not np.isfinite(objective) or objective <= 0:
                raise ValueError("Independent conditional numerical check lacks a defined goal amplitude")
            unobserved_rhs = matrix @ (sample * 1e-4 / objective)
            probe = make_native_trial(adopted, bound, dt, digest, pins, protected, 8096,
                                      attempts[key]["numerical_control"])
            tested = probe(unobserved_rhs)
            if (tested.fallback_reason or tested.learned_effect <= 128 * np.finfo(np.float64).eps):
                raise ValueError(f"B24 {dt} conditional independent numerical test rejected: {tested.fallback_reason}")

            eligibility = args.output / f"QUALIFICATION_{dt}.json"
            put_receipt(eligibility, dict(
                status="SCOPED_PASS", scope="NATIVE_NUMERICAL_DISPATCH_ADMISSION",
                matrix_sha256=digest, model_sha256=model_ref["sha256"], kind="LEARNED_COARSE", dt_s=dt,
                original_operator_guard=True, known_geometry_only=True, witnessed_control=attempts[key]["numerical_control"],
            ))
            trial = make_native_trial(adopted, bound, dt, digest, pins, protected, 8096, attempts[key]["actual_calls"])
            comparison_experimental = Cost(0.0, 0.0, 0.0, 1, True, False)
            candidates[dt] = [Route(KEY, "LEARNED_COARSE", digest, dt, frozenset({"SPD"}), eligibility,
                                    hashlib.sha256(eligibility.read_bytes()).hexdigest(),
                                    comparison_experimental, trial)]
            capabilities[dt] = Capability(digest, "SPD", "PCG", "A2 exact B24 L2 original Cholesky witness", None)
            digests[dt] = digest
            direct[dt] = comparison_experimental
            experiment[dt] = KEY

        measured_compare_s = 0.0
        comparisons = []
        begin, end = own["clock_from_s"], own["clock_to_s"]

        def compare(value, step):
            nonlocal measured_compare_s
            check_start = time.monotonic()
            reference = copy.copy(bound)
            reference.tally = dict(bound.tally)
            original, reference_step, _ = advance_dispatched(
                adopted, reference, fields, begin, end, args.output / "comparison",
                routes_by_dt={}, capabilities={}, direct_costs={},
            )
            passed, numerical = audit_step(bound.model, goals, original, value, reference_step, step)
            comparisons.append(numerical)
            measured_compare_s += time.monotonic() - check_start
            return passed

        actual_start = time.monotonic()
        result, record, solver = advance_dispatched(
            adopted, bound, fields, begin, end, args.output / "candidate",
            routes_by_dt=candidates, capabilities=capabilities, direct_costs=direct,
            experiment_by_dt=experiment, pinned_matrix_sha256=digests, accept=compare,
        )
        actual_s = time.monotonic() - actual_start - measured_compare_s
        used_halves = sum(call["committed_learned"] for call in solver["linear_calls"])
        physical = used_halves == 2 and record["status"] == "PASS"
        budget = bound.engine.budget_record(bound.tally)
        if physical:
            bound.tally["solver_and_memory"] += max(comparisons[-1]["protected_goals_abs_m"])
            budget = bound.engine.budget_record(bound.tally)
            bound.engine.validate_budget(budget)
        state = bound.engine.detached(args.output, "B24_PAIRED_CONDITIONAL_NATIVE.npz", result, end,
                                     "P05 single B24 conditional learned comparison", adopted.pin(program_path))
        bound.engine.compare(bound.engine.birth.b14.reopened(state), result)
        if (bound.engine.fields_sha(fields) != initial_field_digest
                or adopted.pin(bound.store / "checkpoint.json") != own["calendar_pin_before"]):
            raise ValueError("Conditional learned test changed accepted causal source or calendar")
        output = dict(status="SCOPED_PASS" if physical else "HOLD", task="G59",
                      scope="B24_CLOSED_ONE_CONDITIONAL_LEARNED_NATIVE_PAIR", state=state,
                      prior_state_unchanged=True, original_guard=record["status"], accuracy_budget=budget,
                      cold_restart=True, all_state_variables=len(result), learned_committed_halves=used_halves,
                      candidate_path_s=actual_s, separate_state_comparison_s=measured_compare_s,
                      dispatcher=adopted.pin(args.output / "candidate" / "SOLVER_DISPATCH.json"),
                      native_comparisons=comparisons, attempts=attempts, stopped_at=end,
                      program=adopted.pin(program_path), actual_field_accuracy_claim=False,
                      promoted_to_mixed_forecast=False, calendar_write=False,
                      elapsed_s=time.monotonic() - started)
    except (ArithmeticError, AssertionError, OSError, RuntimeError, TypeError, ValueError) as err:
        output = dict(task="G59", status="HOLD", scope="OWN_B24_FIRST_CONDITIONAL_PAIR",
                      blocker=f"{type(err).__name__}: {err}", program=adopted.pin(program_path),
                      attempts=attempts, learned_committed_halves=0, calendar_write=False,
                      elapsed_s=time.monotonic() - started)
    put_receipt(args.output / "G59_NATIVE_CONDITIONAL_PAIR.json", output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("transport", "goal", "g60", "bridge"):
        parser.add_argument("--" + name, type=Path, required=True)
        parser.add_argument("--" + name + "-sha256", required=True)
    for name in ("history", "p03-code", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--max-wall-s", type=float, default=360.0)
    args = parser.parse_args()
    result = run(args)
    print(result["status"], args.output / "G59_NATIVE_CONDITIONAL_PAIR.json", flush=True)
