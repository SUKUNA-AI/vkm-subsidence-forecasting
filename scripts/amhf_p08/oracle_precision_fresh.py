"""Construct an independent changed-operator bank and evaluate precision effects."""

import argparse
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import reverse_cuthill_mckee

from scripts.amhf_p04.native_binding import matrix_digest
from scripts.amhf_p08.global_recycle import factor_at
from scripts.amhf_p08.oracle_precision import (
    ORIGINAL_GATES, WideResidual, add_split, checked, metrics, pinned, read, stable_norm, write,
)


def independent_displacements(a, goals, factor, width, seed):
    """New signed vectors of three kinds, settled before measuring either precision route."""
    rng = np.random.default_rng(seed)
    n = a.shape[0]
    diagonal = a.diagonal()
    w = 1. / np.sqrt(diagonal)
    smooth = w[:, None] * rng.normal(size=(n, width))
    localized = np.zeros_like(smooth)
    order = reverse_cuthill_mckee(a, symmetric_mode=True)
    local_width = max(3, n // 31)
    for j in range(width):
        begin = rng.integers(0, n - local_width)
        supp = order[begin:begin + local_width]
        localized[supp, j] = w[supp] * rng.normal(size=local_width)
    rough = factor.solve(np.sqrt(diagonal)[:, None] * rng.normal(size=(n, width)))
    cancellation = factor.solve(diagonal[:, None] * rough)
    reference = np.column_stack((smooth, localized, cancellation))
    maximum = np.maximum(np.max(np.abs(reference), axis=0), np.max(np.abs(goals @ reference), axis=0))
    return reference * (2e-4 / maximum)


def rank_screen(a, b):
    scaled = b / np.sqrt(a.diagonal())[:, None]
    q = scaled / stable_norm(scaled)
    _, s, _ = np.linalg.svd(q, full_matrices=False)
    return {"columns": b.shape[1], "singular_relative_minimum": float(s[-1] / s[0]),
            "effective_rank_rtol_1e-10": int(np.count_nonzero(s > s[0] * 1e-10)),
            "singular_relative_values": (s / s[0]).tolist()}


def measure(record, experiment, binary, out, factor_cls):
    start = perf_counter()
    a = sparse.load_npz(checked(record["matrix"])).tocsr()
    if not a.has_canonical_format or matrix_digest(a) != record["matrix"]["matrix_digest"]:
        raise ValueError("Wrong new operator digest")
    n = a.shape[0]
    with np.load(checked(record["goals"]), allow_pickle=False) as capsule:
        goal_values = capsule["goals_free"]
    if goal_values.shape != (n, 2) or not np.isfinite(goal_values).all():
        raise ValueError("The exact B20 bank must retain its two native goals")
    goals = sparse.csr_matrix(goal_values.T)
    width = experiment["family_width"]
    factor_pin = record["source"]["RESTART_CHOLESKY.mat"]
    factor, cold = factor_at(checked(factor_pin), factor_cls)
    seed = experiment["seeds"][record["id"]]
    data = independent_displacements(a, goals, factor, width, seed)
    norm_inf = float(np.max(np.asarray(abs(a).sum(axis=1))))
    zero = np.zeros((n, width * 3))
    reference_energy = np.sum(data * (a @ data), axis=0)
    if np.any(reference_energy <= 0.):
        raise ValueError("Nonpositive original manufactured energy")
    with subprocess.Popen(binary, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        bridge = WideResidual(proc, a, width * 3)
        negative_rhs, _ = bridge.query(0, zero, data, zero)
        b = -negative_rhs
        reference_residual, ref_component = bridge.query(0, b, data, zero)
        authority = metrics(a, goals, b, data, zero, data, reference_residual, ref_component,
                            norm_inf, reference_energy)
        if not all(authority["fp128_original_numeric_gate"]):
            raise ValueError("Independent rounded known-answer construction lost true original accuracy")
        rank = rank_screen(a, b)
        print(f"{record['id']} 48 independent RHS constructed, effective rank "
              f"{rank['effective_rank_rtol_1e-10']}", flush=True)
        high, low = factor.solve(b), zero
        stage_metrics = []
        for step in range(experiment["split_refinements"] + 1):
            residual, componentwise = bridge.query(0, b, high, low)
            stage = metrics(a, goals, b, high, low, data, residual, componentwise, norm_inf, reference_energy)
            stage_metrics.append(stage)
            if step < experiment["split_refinements"]:
                high, low = add_split(high, low, factor.solve(residual))
        rounded_residual, rounded_componentwise = bridge.query(0, b, high, zero)
        rounded = metrics(a, goals, b, high, zero, data, rounded_residual, rounded_componentwise,
                          norm_inf, reference_energy)
        proc.stdin.close()
        if proc.wait(timeout=15) != 0:
            raise RuntimeError("Independent precision helper failed")
    artifact = out / (record["id"] + "_INDEPENDENT_48.npz")
    np.savez(artifact, rhs=b, independent_reference=data, split_hi=high, split_lo=low)
    payload = {
        "id": record["id"], "rhs": rank, "families": {"smooth_random": width, "local": width,
                                                      "strong_cancellation": width},
        "seed": seed, "native_csr": record["matrix"], "factor": factor_pin, "goals": record["goals"],
        "goal_count": goals.shape[0], "known_answer_true_relative_residual": authority["true_relative_residual"],
        "known_answer_historical_fp64_relative_residual": authority["historical_fp64_relative_residual_at_hi"],
        "known_answer_both_residuals_pass": authority["both_fp64_and_fp128_original_numeric_gates"],
        "direct_and_two_component_refinement": stage_metrics, "final_binary64_projection": rounded,
        "raw": pinned(artifact), "factor_archive_open_s": cold, "elapsed_s": perf_counter() - start,
    }
    write(out / (record["id"] + "_RESULT.json"), payload)
    return payload


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("program", type=Path)
    p.add_argument("--program-sha256", required=True)
    p.add_argument("--bridge", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--wsl", required=True)
    args = p.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from vkm_world.representations.world0.native_factor_batch import NativeFactorBatch

    ref = {"path": str(args.program), "sha256": args.program_sha256}
    spec = read(checked(ref))
    bank = read(checked(spec["operator_bank"]))
    if spec["gates"] != ORIGINAL_GATES or bank["status"] != "SCOPED_PASS":
        raise ValueError("Independent program lacks fixed native oracle gates")
    if bank["to_clock_s"] >= spec["origin_cutoff_s"] or not all(
        r["id"] in spec["seeds"] for r in bank["operators"]
    ):
        raise ValueError("Operator bank is not a matched pre-origin changed-dt pair")
    if len(bank["operators"]) != 2 or spec["family_width"] != 16:
        raise ValueError("Only the predeclared 96-case stage is enabled")
    drive = args.bridge.drive[0].lower()
    linux_path = "/mnt/" + "/".join([drive, *args.bridge.parts[1:]])
    command = ["wsl.exe", "-d", args.wsl, "--", "env", "OMP_NUM_THREADS=2", linux_path]
    args.output.mkdir()
    rows = [measure(r, spec, command, args.output, NativeFactorBatch) for r in bank["operators"]]
    write(args.output / "RESULT.json", {
        "status": "SCOPED_PASS_INDEPENDENT_96_PRECISION_STUDY", "program": ref,
        "changed_operator_pair": True, "actual_new_cases": 96, "historical_27_used_as_cases": 0,
        "native_field_control_used": False, "training_eligibility_granted": False,
        "gates": ORIGINAL_GATES, "binary128_helper": pinned(args.bridge), "operators": rows,
    })


if __name__ == "__main__":
    main()
