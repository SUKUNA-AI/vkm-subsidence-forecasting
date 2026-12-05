"""Evaluate frozen PSE weights against separate manufactured original operators."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from scipy.sparse.linalg import factorized
import torch

from pse_manufactured import case_state
from pse_training_pilot import case_resources, pin, put, read, verify_split
from vkm_world.representations.world0.p03_neural import SparseOperatorGraph, solve_corrected
from vkm_world.representations.world0.structured_pse import PhysicsStructuredEncoder


def evaluation_rows(frozen, independent):
    plan = read(frozen["plan"])
    verify_split(plan)
    rows = independent["rows"]
    expected = independent["count"]
    if independent["scope"] != "PREREGISTERED_NO_TEACHER_OPENED" or expected != sum(
        len(row["case_seeds"]) for row in rows
    ):
        raise ValueError("Invalid independent evaluation registration")
    train_and_dev = [row for group in plan["splits"].values() for row in group]
    families = {row["family"] for row in train_and_dev}
    carriers = {row["carrier"] for row in train_and_dev}
    seeds = {seed for row in train_and_dev for seed in [row["operator_seed"], *row["case_seeds"]]}
    for row in rows:
        if (row["family"] in families or row["carrier"] in carriers
                or not row["carrier"].startswith("manufactured:evaluate:")):
            raise ValueError("Independent evaluation source overlaps model selection")
        registered = [row["operator_seed"], *row["case_seeds"]]
        if set(registered) & seeds or len(set(registered)) != len(registered):
            raise ValueError("Independent evaluation seeds overlap")
        seeds.update(registered)
        carriers.add(row["carrier"])
    return rows


def measure(source, frozen, model):
    setup_begin = perf_counter()
    bound, specs, features, global_action, _ = case_resources(source, "cpu")
    decoder = bound.decoder
    a = decoder.matrix
    if model is None:
        model = PhysicsStructuredEncoder(specs, edge_kind_names=("shared_physical_port",), width=16,
                                         coarse_levels=2, processor_size=1)
        state = torch.load(frozen["weights"]["path"], map_location="cpu", weights_only=True)
        if state["epoch"] != frozen["selected_epoch"] or state["plan"] != frozen["plan"]:
            raise ValueError("Selected weights do not match the frozen evaluation lineage")
        model.load_state_dict(state["model"], strict=True)
        model.eval()
    n = a.shape[0]
    original = SparseOperatorGraph(a, np.zeros((n, 3)))
    original_view = original.tensors("cpu", torch.float64)
    setup_s = perf_counter() - setup_begin
    direct_begin = perf_counter()
    direct = factorized(a.tocsc())
    direct_setup_s = perf_counter() - direct_begin
    cases = []
    for seed in source["case_seeds"]:
        frame_begin = perf_counter()
        frame, residual, teacher = case_state(bound, features, seed)
        feature_s = perf_counter() - frame_begin
        r_norm = np.linalg.norm(residual)
        if r_norm <= 1e-12:
            raise ValueError("An independent nonzero test residual is required")

        def defects(value):
            return dict(relative=float(np.linalg.norm(residual - a @ value) / r_norm),
                        goals_abs_m=np.abs(value[[0, n - 1]] - teacher[[0, n - 1]]).tolist())

        baseline_begin = perf_counter()
        baseline = direct(residual)
        authority = dict(seconds=perf_counter() - baseline_begin, **defects(baseline))
        if authority["relative"] > 1e-10 or max(authority["goals_abs_m"]) > 1e-8:
            raise RuntimeError("Independent manufactured teacher and exact original solve differ")
        cold = solve_corrected(original, residual)
        arms = dict(direct_reuse=authority, classic_iterative=dict(seconds=cold.elapsed_s,
                    iterations=cold.iterations, **defects(cold.value)))
        @torch.no_grad()
        def old_three_sweeps():
            old_seed = original_view.global_action(torch.tensor(residual[:, None], dtype=torch.float64), sweeps=3)
            global_seed = old_seed[:, 0].numpy()
            local = model(bound, frame, residual, global_seed=global_seed).numpy()
            return decoder.components(residual, local, global_seed=global_seed)

        variants = (
            ("global_only", lambda: decoder.components(residual, np.zeros(decoder.lift.shape[1]),
             global_seed=global_action(residual, operator_sha256=decoder.operator_sha256))),
            ("frozen_local", lambda: model.propose(bound, frame, residual, operator_sha256=decoder.operator_sha256)),
            ("frozen_with_three_sweeps_original", old_three_sweeps),
            ("frozen_global", lambda: model.propose(bound, frame, residual, operator_sha256=decoder.operator_sha256,
             global_action=global_action)),
        )
        for key, propose in variants:
            raw_start = perf_counter()
            raw = propose()
            raw_s = perf_counter() - raw_start
            measured = solve_corrected(original, residual, propose=lambda _: raw.value)
            corrected = None
            fallback_s = 0.
            if not measured.fallback:
                candidate = defects(measured.value)
                if candidate["relative"] <= 1e-10 and max(candidate["goals_abs_m"]) <= 1e-8:
                    corrected = candidate
            if corrected is None:
                start = perf_counter()
                final = defects(direct(residual))
                fallback_s = perf_counter() - start
                route = "EXACT_FALLBACK"
            else:
                final = corrected
                route = "CORRECTED_NO_FALLBACK"
            arms[key] = dict(route=route, raw=defects(raw.value), corrected=corrected, final=final,
                             protected_work_defect=raw.protected_defect, alpha=measured.warm_start.scale,
                             iterations=measured.iterations, raw_s=raw_s, fixed_cg_and_guards_s=measured.elapsed_s,
                             extra_exact_fallback_s=fallback_s, reused_s=feature_s + raw_s + measured.elapsed_s + fallback_s)
        cases.append(dict(seed=seed, feature_s=feature_s, arms=arms))
    routes = {key: Counter(row["arms"][key]["route"] for row in cases)
              for key in ("global_only", "frozen_local", "frozen_with_three_sweeps_original", "frozen_global")}
    return model, dict(operator_sha256=decoder.operator_sha256, source=source["carrier"], family=source["family"],
                       cases=cases, setup_s=setup_s, direct_factor_setup_s=direct_setup_s, routes=routes)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze", required=True, type=Path)
    p.add_argument("--freeze-sha", required=True)
    p.add_argument("--registration", required=True, type=Path)
    p.add_argument("--registration-sha", required=True)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    freeze_ref = dict(path=str(args.freeze), sha256=args.freeze_sha)
    frozen = read(freeze_ref)
    if (frozen["status"] != "SCOPED_PASS" or not frozen["selected_epoch"] or frozen["numerical_evaluation_opened"]
            or pin(frozen["weights"]["path"]) != frozen["weights"]):
        raise ValueError("Independent cases remain closed until admissible selected weights are frozen")
    registration_ref = dict(path=str(args.registration), sha256=args.registration_sha)
    rows = evaluation_rows(frozen, read(registration_ref))
    args.out.mkdir(parents=True, exist_ok=False)
    model = None
    evidence = dict(status="RUNNING", freeze=freeze_ref, registration=registration_ref, scope="MANUFACTURED_ONLY",
                    training=False, native_learned_admission=False, cases=[])
    for row in rows:
        model, results = measure(row, frozen, model)
        evidence["cases"].append(results)
        put(args.out / "D06_EVALUATION.json", evidence)
    flat = [row["arms"] for source in evidence["cases"] for row in source["cases"]]
    compare = {}
    for arm in ("global_only", "frozen_local", "frozen_with_three_sweeps_original", "frozen_global"):
        candidate = [row[arm] for row in flat]
        compare[arm] = dict(
            routes=Counter(row["route"] for row in candidate),
            raw_median_relative=median(row["raw"]["relative"] for row in candidate),
            final_max_relative=max(row["final"]["relative"] for row in candidate),
            goal_max_abs_m=max(max(row["final"]["goals_abs_m"]) for row in candidate),
            median_reused_s=median(row["reused_s"] for row in candidate),
            median_iterations=median(row["iterations"] for row in candidate),
            strict_iteration_wins=sum(row[arm]["iterations"] < row["classic_iterative"]["iterations"] for row in flat),
            strict_time_wins=sum(row[arm]["reused_s"] < row["classic_iterative"]["seconds"] for row in flat),
        )
    evidence["summary"] = dict(cases=len(flat), numerical_operators=len(rows), arms=compare,
                               classic_median_s=median(row["classic_iterative"]["seconds"] for row in flat),
                               exact_reuse_median_s=median(row["direct_reuse"]["seconds"] for row in flat))
    evidence["status"] = "SCOPED_PASS"
    put(args.out / "D06_EVALUATION.json", evidence)


if __name__ == "__main__":
    main()
