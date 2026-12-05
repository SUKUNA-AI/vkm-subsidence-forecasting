"""Recheck immutable held native RHS with split iterates and a binary128 residual."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.io import loadmat
from scipy.sparse.linalg import spsolve_triangular


ORIGINAL_GATES = {"relative_residual": 1e-10, "relative_energy_norm_error": 1e-6,
                  "goal_max_error_m": 1e-8}


def pinned(path):
    with path.open("rb") as stream:
        return {"sha256": hashlib.file_digest(stream, "sha256").hexdigest(), "path": str(path)}


def checked(binding):
    path = Path(binding["path"])
    if pinned(path)["sha256"] != binding["sha256"].lower():
        raise ValueError(f"Unmatched frozen input {path.name}")
    return path


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, document):
    with path.open("x", encoding="utf-8") as output:
        json.dump(document, output, indent=2, allow_nan=False)
        output.write("\n")


def stable_norm(columns):
    maxima = np.max(np.abs(columns), axis=0)
    safe = np.where(maxima > 0., maxima, 1.)
    return np.sqrt(np.sum((columns / safe) ** 2, axis=0)) * maxima


def add_split(high, low, correction):
    summed = high + correction
    virtual = summed - high
    error = (high - (summed - virtual)) + (correction - virtual) + low
    new_high = summed + error
    return new_high, error - (new_high - summed)


def stable_relative(residual, rhs):
    denom = stable_norm(rhs)
    absolute = stable_norm(residual)
    relative = np.full_like(denom, np.inf)
    np.divide(absolute, denom, out=relative, where=denom != 0.)
    relative[(denom == 0.) & (absolute == 0.)] = 0.
    return relative


def triangular_witness(lower, order, scale, rhs):
    permuted = scale[order, None] * rhs[order]
    middle = spsolve_triangular(lower, permuted, lower=True)
    upper = lower.T.tocsr()
    answer = spsolve_triangular(upper, middle, lower=False)
    result = {}
    for kind, a, x, b in (("lower", lower, middle, permuted), ("upper", upper, answer, middle)):
        residual = b - a @ x
        scale_component = np.abs(b) + abs(a) @ np.abs(x)
        component = np.divide(np.abs(residual), scale_component, out=np.zeros_like(residual),
                              where=scale_component > 0.)
        result[kind] = dict(relative_residual=stable_relative(residual, b).tolist(),
                            componentwise_max=np.max(component, axis=0).tolist())
    return result


def certified_factor(a, path, backend, b):
    raw = loadmat(path, squeeze_me=True, spmatrix=True, variable_names=["L", "p", "d"])
    lower, order, scale = raw["L"].tocsc(), raw["p"] - 1, raw["d"]
    start = perf_counter()
    factor = backend(lower, order, scale)
    init_s = perf_counter() - start
    d = scale[order]
    rng = np.random.default_rng(2026120583)
    defects = []
    for _ in range(3):
        trial = rng.normal(size=a.shape[0])
        x = np.empty_like(trial)
        x[order] = d * trial
        expected = d * (a @ x)[order]
        applied = lower @ (lower.T @ trial)
        defects.append(float(np.linalg.norm(applied - expected) / np.linalg.norm(expected)))
    if max(defects) > 1e-11:
        raise ValueError("Original matrix does not match factor congruence")
    return factor, {"congruence_relative_errors": defects,
                    "triangular_residual": triangular_witness(lower, order, scale, b),
                    "normalization_s": init_s}


class WideResidual:
    def __init__(self, process, a, width):
        self.process = process
        self.shape = (a.shape[0], width)
        self.process.stdin.write(struct.pack("<III", a.shape[0], a.nnz, width))
        for array, dtype in ((a.indptr, "<u4"), (a.indices, "<u4"), (a.data, "<f8")):
            process.stdin.write(np.asarray(array, dtype=dtype).tobytes())
        process.stdin.flush()
        if process.stdout.read(4) != struct.pack("<I", 113):
            raise RuntimeError("Independent process must run actual binary128 arithmetic")

    def query(self, opcode, *arrays):
        stream = self.process.stdin
        stream.write(bytes([opcode]))
        for array in arrays:
            stream.write(array.astype("<f8", copy=False).tobytes(order="F"))
        stream.flush()
        count = self.shape[0] * self.shape[1]
        payload = self.process.stdout.read(8 * (count + self.shape[1]))
        if len(payload) != 8 * (count + self.shape[1]):
            raise RuntimeError("Incomplete independent CSR response")
        values = np.frombuffer(payload, dtype="<f8")
        return values[:count].reshape(self.shape, order="F"), values[count:]


def metrics(a, goals, b, x, low, reference, residual, componentwise, a_norm_inf, reference_energy):
    # FP128 residual is independently evaluated on the exact represented x=hi+lo.
    predictable = stable_relative(residual, b)
    diff = (x - reference) + low
    diff_energy = np.sum(diff * (a @ diff), axis=0)
    energy = np.full_like(reference_energy, np.inf)
    mask = (diff_energy >= 0.) & (reference_energy > 0.)
    energy[mask] = np.sqrt(diff_energy[mask] / reference_energy[mask])
    goal = np.max(np.abs(goals @ diff), axis=0)
    normwise = (np.max(np.abs(residual), axis=0) /
                (a_norm_inf * np.max(np.abs(x), axis=0) + np.max(np.abs(b), axis=0)))
    fp64 = stable_relative(b - (a @ x), b)
    gate = ((predictable <= ORIGINAL_GATES["relative_residual"]) &
            (energy <= ORIGINAL_GATES["relative_energy_norm_error"]) &
            (goal <= ORIGINAL_GATES["goal_max_error_m"]))
    original = gate & (fp64 <= ORIGINAL_GATES["relative_residual"])
    return {
        "true_relative_residual": predictable.tolist(),
        "historical_fp64_relative_residual_at_hi": fp64.tolist(),
        "relative_energy_norm_error_vs_frozen_reference": energy.tolist(),
        "goal_max_error_m_vs_frozen_reference": goal.tolist(),
        "normwise_backward_error_inf": normwise.tolist(),
        "componentwise_backward_error_max": componentwise.tolist(),
        "fp128_original_numeric_gate": gate.tolist(),
        "both_fp64_and_fp128_original_numeric_gates": original.tolist(),
    }


def solve_row(command, row, refinement_steps, sweep_steps, output, backend):
    from scripts.amhf_p04.native_binding import matrix_digest

    start = perf_counter()
    a = sparse.load_npz(checked(row["exact_matrix"])).tocsr()
    if not a.has_canonical_format or matrix_digest(a) != row["exact_matrix"]["matrix_digest"]:
        raise ValueError("Canonical original CSR mismatched")
    ids = row["original_oracle_hold_indices"]
    with np.load(checked(row["rhs"]), allow_pickle=False) as archive:
        b, prior = archive["original_rhs"][:, ids], archive["original_reference"][:, ids]
    if b.dtype != np.float64 or prior.dtype != np.float64 or np.any(stable_norm(b) == 0.):
        raise ValueError("Expected finite nonzero FP64 held RHS")
    goals = sparse.load_npz(checked(row["goals"])).tocsr()
    a_norm_inf = float(np.max(np.asarray(abs(a).sum(axis=1))))
    ref_energy = np.sum(prior * (a @ prior), axis=0)
    factor, witness = certified_factor(a, checked(row["original_factor"]), backend, b)
    high, low = prior.copy(), np.zeros_like(prior)
    history = []
    quantized_history = []
    earliest = np.full(len(ids), -1)
    approved_x = np.zeros_like(b)
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        wide = WideResidual(process, a, len(ids))
        for step in range(refinement_steps + 1):
            residual, componentwise = wide.query(0, b, high, low)
            row_metrics = metrics(a, goals, b, high, low, prior, residual, componentwise,
                                  a_norm_inf, ref_energy)
            history.append({"step": step, **row_metrics})
            if step < refinement_steps:
                high, low = add_split(high, low, factor.solve(residual))
        approx_error = factor.solve(residual)
        approximate_energy = np.sqrt(np.maximum(0., np.sum(residual * approx_error, axis=0)) / ref_energy)
        estimate = {
            "relative_energy_from_inverse_residual": approximate_energy.tolist(),
            "goal_max_m_from_inverse_residual": np.amax(np.abs(goals @ approx_error), axis=0).tolist(),
            "qualification": "numerical estimate by bound factor, no certified spectral dominance",
        }
        x = high.copy()
        count = np.zeros(len(ids))
        zero = np.zeros_like(x)
        for step in range(sweep_steps + 1):
            residual, componentwise = wide.query(0, b, x, zero)
            row_metrics = metrics(a, goals, b, x, zero, prior, residual, componentwise, a_norm_inf, ref_energy)
            quantized_history.append({"step": step, "rounded_coordinates": count.astype(int).tolist(),
                                      **row_metrics})
            new = (earliest < 0) & np.asarray(row_metrics["both_fp64_and_fp128_original_numeric_gates"])
            earliest[new] = step
            approved_x[:, new] = x[:, new]
            if step < sweep_steps:
                x, count = wide.query(1 + step % 2, residual, x)
        process.stdin.close()
        if process.wait(timeout=15) != 0:
            raise RuntimeError("Binary128 process failed to exit")
    vectors = output / f"{row['id']}_witnesses.npz"
    np.savez(vectors, case_id=np.array(ids), split_high=high, split_low=low,
             last_binary64=x, approved_binary64=approved_x[:, earliest >= 0],
             approved_case_id=np.asarray(ids)[earliest >= 0])
    return {"id": row["id"], "indices": ids, "new_witness_ids": [
        f"p08-b01/{row['id']}/rhs-{case}/binary64-phase-{phase}" if phase >= 0 else None
        for case, phase in zip(ids, earliest, strict=True)
    ], "first_eligible_binary64_phase": earliest.tolist(), "archive_holds_unchanged": True,
            "split_fp64_components": history, "binary64_polishing": quantized_history,
            "factor": witness, "independent_solution_error_estimate": estimate,
            "input": {name: row[name] for name in ("exact_matrix", "original_factor", "rhs", "goals")},
            "vectors": pinned(vectors), "elapsed_s": perf_counter() - start}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("--program-sha256", required=True)
    parser.add_argument("--bridge", type=Path, required=True)
    parser.add_argument("--wsl", help="Existing distro for running GCC binary128 helper from Windows")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root), str(root / "src")]
    from vkm_world.representations.world0.native_factor_batch import NativeFactorBatch

    program_ref = {"path": str(args.program), "sha256": args.program_sha256}
    program = read(checked(program_ref))
    frozen = read(checked(program["prior_e01"]))
    if program["original_gate"] != ORIGINAL_GATES or frozen["original_hold_count"] != 27:
        raise ValueError("Numerical oracle thresholds or prior held register changed")
    command = [str(args.bridge)]
    if args.wsl:
        drive = args.bridge.drive[0].lower()
        wsl_path = "/mnt/" + "/".join([drive, *args.bridge.parts[1:]])
        command = ["wsl.exe", "-d", args.wsl, "--", "env", "OMP_NUM_THREADS=2", wsl_path]
    else:
        os.environ["OMP_NUM_THREADS"] = "2"
    args.output.mkdir()
    result = {"scope": "Preserve exact 27 historical held RHS and check changed numerical representation",
              "program": program_ref, "bridge": pinned(args.bridge), "runtime": command,
              "original_gate": ORIGINAL_GATES, "binary128_mantissa_bits": 113, "operators": []}
    prior = {item["operator"]: item["indices"] for item in frozen["operators"]}
    total = 0
    for binding in program["packs"]:
        for row in read(checked(binding))["operators"]:
            if prior[row["id"]] != row["original_oracle_hold_indices"]:
                raise ValueError("Historical held index changed")
            record = solve_row(command, row, program["refine_steps"], program["rounding_sweeps"],
                               args.output, NativeFactorBatch)
            total += len(record["indices"])
            result["operators"].append(record)
            write(args.output / (record["id"] + "_RESULT.json"), record)
            print(record["id"], record["elapsed_s"], flush=True)
    if total != 27 or len(result["operators"]) != 4:
        raise ValueError("Incomplete frozen HOLD register")
    recovered = sum(value is not None for row in result["operators"] for value in row["new_witness_ids"])
    split = sum(sum(row["split_fp64_components"][-1]["fp128_original_numeric_gate"])
                for row in result["operators"])
    result.update(status="SCOPED_PASS" if recovered else "HOLD_ORIGINAL_FP64",
                  unchanged_historical_holds=27, independently_qualified_split_diagnostic=split,
                  new_authoritative_binary64_witnesses=recovered, fp64_rows_still_held=27 - recovered,
                  split_authority="two-component diagnostics; excluded from single-vector teacher/dispatcher")
    write(args.output / "RESULT.json", result)


if __name__ == "__main__":
    main()
