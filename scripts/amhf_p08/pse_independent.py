"""Frozen P08 proposal, safeguarded complement, and original mechanical comparisons."""

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg, factorized
import torch

from pse_batch_train import operator_fixture, put, read, sha, synchronized, validate_split
from vkm_world.representations.world0.correction_contract import assess_correction, guarded_correction
from vkm_world.representations.world0.p03_neural import SparseOperatorGraph
from vkm_world.representations.world0.pse_schema import load_schema_checkpoint
from vkm_world.representations.world0.structured_pse import ResidentPSECarrier, UnifiedPhysicsPSE


ORIGINAL_GATES = dict(relative_tolerance=1e-10, protected_tolerance=2e-12,
                      goal_absolute_tolerance=1e-8, energy_relative_tolerance=1e-7)


def compiled_graph_forward(model, resident, frames, r_c, batch_size, device):
    begin = perf_counter()
    packed = resident.pack(frames, r_c)
    synchronized(device)
    staged = perf_counter() - begin
    prepared = tuple(packed.select(ids) for ids in torch.arange(len(frames), device=device).split(batch_size))
    times = []
    with torch.inference_mode():
        for repeat in range(4):
            synchronized(device)
            started = perf_counter()
            proposed = torch.cat([model(resident, group) for group in prepared], dim=0)
            synchronized(device)
            if repeat:
                times.append(perf_counter() - started)
        started = perf_counter()
        cpu = proposed.cpu().double().numpy()
        readback = perf_counter() - started
    return cpu, dict(staging_s=staged, batch_forward_s=times, readback_s=readback,
                     measured_cases=len(frames), batch_size=batch_size)


def evaluate_group(source, model, args, train_ids):
    start = perf_counter()
    fixture, _, global_action, spectrum = operator_fixture(source)
    decoder = fixture.binding.decoder
    a = decoder.matrix
    scope = decoder.operator_sha256
    if scope in train_ids:
        raise ValueError("Exact independent operator appeared in fitting or selection")
    cases = tuple(fixture.sample(seed) for seed in source["samples"])
    frames, rhs, target = tuple(case[0] for case in cases), np.stack([case[1] for case in cases]), np.stack(
        [case[2] for case in cases],
    )
    fixture_s = perf_counter() - start
    seed_start = perf_counter()
    global_seed = np.stack([global_action(r, operator_sha256=scope) for r in rhs])
    exact_seed_s = perf_counter() - seed_start
    n = len(decoder.matrix.indptr) - 1
    goals = sparse.eye(n, format="csr")[[0, n // 2, n - 1]]
    diag = sparse.diags(1. / a.diagonal(), format="csr")
    start = perf_counter()
    authority = factorized(a.tocsc())
    direct_setup_s = perf_counter() - start
    start = perf_counter()
    old_graph = SparseOperatorGraph(a, np.zeros((n, 3))).tensors("cpu", torch.float64)
    resident = ResidentPSECarrier(model.schema, fixture.binding, fixture.mechanics, device=args.device)
    auxiliary_setup_s = perf_counter() - start
    start = perf_counter()
    global_old = old_graph.global_action(torch.tensor(rhs.T, dtype=torch.float64), sweeps=3).numpy().T
    old_seed_s = perf_counter() - start
    paths = dict(pse_local=np.zeros_like(global_seed), pse_old3=global_old, pse_exact_global=global_seed)
    model_arms = {}
    latency = {}
    for arm, seed in paths.items():
        start = perf_counter()
        rp = np.stack([fixture.mechanics.complement_rhs(r, s)[1] for r, s in zip(rhs, seed, strict=True)])
        seed_s = perf_counter() - start
        coeff, times = compiled_graph_forward(model, resident, frames, rp, 16, args.device)
        latency[arm] = dict(seed_and_complement_s=seed_s, **times)
        model_arms[arm] = coeff
    gates = dict(goal_rows=goals, protected_basis=decoder.protected, **ORIGINAL_GATES)
    history = []
    witness = {"rhs": rhs, "teacher": target, "global_seed": global_seed}
    for arm in (*paths, "global_only", "cold_jacobi"):
        for stage in ("raw", "safeguarded", "iterative", "exact_residual", "fallback", "selected"):
            witness[f"{arm}_{stage}"] = np.full(rhs.shape, np.nan, dtype=np.float64)
    for i, (r, ref, whole) in enumerate(zip(rhs, target, global_seed, strict=True)):
        direct_start = perf_counter()
        answer = authority(r)
        direct_s = perf_counter() - direct_start
        truth = assess_correction(a, r, answer, reference=ref, **gates)
        if not truth.passed:
            raise RuntimeError(f"Independent manufactured oracle failed original gate: {truth.reason}")
        witness.setdefault("exact_oracle", np.empty_like(rhs))[i] = answer
        arms = {"same_ready_direct": dict(route="AUTHORITATIVE_DIRECT", seconds=direct_s, assessment=asdict(truth),
                                          numeric_calls=1, qualification_only=False)}

        def guarded(name, base, complement):
            iterations = []

            def solve(b, x0):
                iterations.clear()
                value, code = cg(a, b, x0=x0, M=diag, rtol=2e-11, maxiter=20 * n, callback=iterations.append)
                if code < 0:
                    raise ValueError(f"Original Jacobi-CG failed: {code}")
                return value

            trial = guarded_correction(a, r, base, complement, exact_solve=authority, iterative_solve=solve,
                                       reference=answer, **gates)
            details = {}
            for stage in ("raw", "safeguarded", "iterative", "exact_residual", "fallback", "selected"):
                attempt = getattr(trial, stage)
                if attempt is not None:
                    details[stage] = dict(route=attempt.route, seconds=attempt.seconds, error=attempt.error,
                                          assessment=asdict(attempt.assessment) if attempt.assessment is not None else None)
                    if attempt.direction is not None:
                        witness[f"{name}_{stage}"][i] = attempt.direction
            if trial.selected is None:
                raise RuntimeError("Both original authority and candidate failed a manufactured mechanical gate")
            return dict(route=trial.selected.route, iterations=len(iterations), alpha=trial.alpha,
                        selected_assessment=asdict(trial.selected.assessment), actual_route_seconds=trial.seconds,
                        original_numerical_calls=int(trial.iterative is not None) + int(trial.exact_residual is not None)
                        + int(trial.fallback is not None), attempts=details)

        arms["cold_jacobi"] = guarded("cold_jacobi", np.zeros(n), None)
        # A fixed deterministic warm branch starts from its protected seed; it
        # has no learned term and receives the same original independent gates.
        global_start = perf_counter()
        base, _ = fixture.mechanics.complement_rhs(r, whole)
        count = []
        v, info = cg(a, r, x0=base, M=diag, rtol=2e-11, maxiter=20 * n, callback=count.append)
        outcome = assess_correction(a, r, v, reference=answer, **gates)
        deterministic_route = "DETERMINISTIC_WARM_ITERATIVE"
        if info != 0 or not outcome.passed:
            v = authority(r)
            outcome = assess_correction(a, r, v, reference=answer, **gates)
            deterministic_route = "FULL_EXACT_FALLBACK"
        if not outcome.passed:
            raise RuntimeError("Original deterministic and direct checks failed")
        witness["global_only_selected"][i] = v
        arms["global_only"] = dict(route=deterministic_route,
                                   iterations=len(count), selected_assessment=asdict(outcome),
                                   actual_route_seconds=perf_counter() - global_start)
        for arm, seeds in paths.items():
            begin = perf_counter()
            correction = decoder.components(r, model_arms[arm][i], global_seed=seeds[i])
            assembly = perf_counter() - begin
            arms[arm] = guarded(arm, correction.global_seed + correction.protected_bypass, correction.learned_complement)
            arms[arm]["assembly_s"] = assembly
        history.append(dict(seed=source["samples"][i], eligible=True, arms=arms,
                            independent_oracle_seconds=direct_s))
    output = args.out / f"WITNESS_{source['seed']}.npz"
    np.savez_compressed(output, **witness)
    return dict(operator=scope, family=source["family"], carrier=source["carrier"], original_dofs=n,
                condition=float(spectrum[-1] / spectrum[0]), fixture_generation_s=fixture_s,
                direct_factor_setup_s=direct_setup_s, model_and_old_graph_setup_s=auxiliary_setup_s,
                old_seed_s=old_seed_s, exact_seed_s=exact_seed_s, device_calls=latency, samples=history, raw_shard=output.name,
                raw_shard_sha256=sha(output))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze", required=True, type=Path)
    p.add_argument("--freeze-sha", required=True)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--train-plan", required=True, type=Path)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--independent", required=True, type=Path)
    p.add_argument("--independent-sha", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), required=True)
    args = p.parse_args()
    frozen = read(args.freeze, args.freeze_sha)
    if frozen["status"] != "SCOPED_PASS" or sha(args.checkpoint) != frozen["selected_weight_sha256"]:
        raise ValueError("Independent evaluation may only read immutable selected weights")
    plan = read(args.train_plan, frozen["plan_sha256"])
    data = read(args.data, frozen["data_sha256"])
    independence = read(args.independent, args.independent_sha)
    fit = validate_split(plan)
    independent = validate_split(independence, evaluation=True)
    if any(left & right for left, right in zip(fit, independent, strict=True)):
        raise ValueError("Independent evaluation overlaps optimizer or selection groups")
    operator_ids = {row["operator_sha256"] for group in data["split"].values() for row in group}
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model = UnifiedPhysicsPSE().to(args.device).eval()
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if saved["epoch"] != frozen["selected_epoch"] or saved["plan_sha256"] != frozen["plan_sha256"]:
        raise ValueError("Independent evaluation found mismatched checkpoint lineage")
    load_schema_checkpoint(model, saved)
    args.out.mkdir(parents=True, exist_ok=False)
    result = dict(status="RUNNING", frozen_sha=args.freeze_sha, checkpoint_sha=sha(args.checkpoint),
                  independent_sha=args.independent_sha, actual_model_device=args.device, original_corrector_device="cpu",
                  original_gates=ORIGINAL_GATES,
                  graph_setup_separately=True, native_or_field_data_opened=False, truth_generated_after_freeze=True,
                  unqualified_comparators={"P07": "Different field ABI and old 1D manufactured family",
                                           "G56": "No independently qualified fixed-basis binding for new 3D carriers"},
                  operators=[])
    for source in independence["sources"]["independent"]:
        measured = evaluate_group(source, model, args, operator_ids)
        result["operators"].append(measured)
        operator_ids.add(measured["operator"])
        put(args.out / "C06_INDEPENDENT.json", result)
    all_rows = [entry for row in result["operators"] for entry in row["samples"]]
    result["routes"] = {key: Counter(row["arms"][key]["route"] for row in all_rows)
                        for key in all_rows[0]["arms"]}
    result["count"] = len(all_rows)
    result["status"] = "SCOPED_PASS"
    put(args.out / "C06_INDEPENDENT.json", result)


if __name__ == "__main__":
    main()
