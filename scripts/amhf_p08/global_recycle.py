"""Compare qualified native factors, cross-step reuse and algebraic Schwarz on exact operators."""

import argparse
import gc
import json
from pathlib import Path
import statistics
import sys
from time import perf_counter

import numpy as np
from scipy import linalg, sparse
from scipy.io import loadmat
from scipy.sparse.csgraph import reverse_cuthill_mckee
from scipy.sparse.linalg import LinearOperator, eigsh, splu

from scripts.amhf_p04.native_binding import matrix_digest
from scripts.amhf_p07.hypre_benchmark import native_gate
from scripts.amhf_p08.oracle_precision import checked, pinned, read, stable_norm, write


def verify_spd_action(matrix, solve):
    """Falsification probes in Euclidean working coordinates, complementing the algebra."""
    rng = np.random.default_rng(832519)
    test = rng.normal(size=(matrix.shape[0], 2))
    left = solve(test)
    repeated = solve(test.copy())
    zero = solve(np.zeros((matrix.shape[0], 1)))
    added = solve(test.sum(axis=1, keepdims=True))
    forward = test.T @ left
    scale = np.linalg.norm(forward)
    work = np.diag(forward)
    symmetry = np.linalg.norm(forward - forward.T) / scale
    linearity = stable_norm(added - left.sum(axis=1, keepdims=True))[0] / stable_norm(added)[0]
    if (np.any(work <= 0.) or symmetry > 5e-10 or linearity > 5e-10
            or np.any(zero) or not np.array_equal(left, repeated)):
        raise ValueError("Fixed positive inverse falsified")
    return {"minimum_sample_work": float(work.min()), "symmetry_defect": float(symmetry),
            "linearity_defect": float(linearity), "bitwise_replay": True}


class AlgebraicSchwarz:
    """Weighted overlapping principal submatrices of A, with certified full coordinate cover."""

    def __init__(self, a, count, overlap_fraction, local_modes, seed):
        order = reverse_cuthill_mckee(a, symmetric_mode=True)
        size = a.shape[0]
        self.size = size
        self.records = []
        core = np.array_split(order, count)
        memberships = np.zeros(size, dtype=int)
        supports = []
        for support in core:
            row_weights = np.asarray(abs(a[support, :]).sum(axis=0)).ravel()
            row_weights[support] = 0.
            eligible = np.flatnonzero(row_weights > 0.)
            order = np.lexsort((eligible, -row_weights[eligible]))
            extra = eligible[order[:int(np.ceil(len(support) * overlap_fraction))]]
            union = np.sort(np.concatenate([support, extra]))
            memberships[union] += 1
            supports.append(union)
        if np.any(memberships == 0):
            raise ValueError("Global Schwarz coverage incomplete")
        self.weights = []
        self.factors = []
        self.supports = supports
        columns = np.zeros((size, count * local_modes))
        proof = np.zeros(size)
        random = np.random.default_rng(seed)
        for block, support in enumerate(supports):
            restricted = a[support, :][:, support].tocsc()
            cover = 1. / memberships[support]
            proof[support] += cover
            local = splu(restricted, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.,
                         options={"SymmetricMode": True})
            self.weights.append(cover)
            self.factors.append(local)
            diagonal = sparse.diags(restricted.diagonal(), format="csc")
            inverse = LinearOperator(restricted.shape, matvec=local.solve, dtype=np.float64)
            values, vectors = eigsh(restricted, k=local_modes, M=diagonal, sigma=0., which="LM",
                                    OPinv=inverse, tol=1e-8, maxiter=120,
                                    v0=random.normal(size=len(support)))
            residual = restricted @ vectors - (diagonal @ vectors) * values
            error = stable_norm(residual) / stable_norm(restricted @ vectors)
            if np.any(values <= 0.) or np.max(error) > 2e-6:
                raise ValueError("Local principal generalized eigenproblem failed its residual")
            columns[support, block * local_modes:(block + 1) * local_modes] = cover[:, None] * vectors
            self.records.append({"group": block, "core_dofs": len(core[block]), "overlap_dofs": len(support),
                                 "matrix_nnz": restricted.nnz, "lu_nnz": local.nnz,
                                 "lambdas": values.tolist(), "eigenresiduals": error.tolist()})
        self.modes = columns
        self.cover_defect = float(np.max(np.abs(proof - 1.)))
        if self.cover_defect > 2e-15:
            raise ValueError("Invalid partition of unity")
        self.max_multiplicity = int(memberships.max())

    def apply(self, vectors):
        answer = np.zeros_like(vectors)
        for support, weight, local in zip(self.supports, self.weights, self.factors, strict=True):
            answer[support] += weight[:, None] * local.solve(weight[:, None] * vectors[support])
        return answer


def normalized_coarse(a, candidates):
    mapped = a @ candidates
    energy = np.sum(candidates * mapped, axis=0)
    if np.any(energy <= 0.):
        raise ValueError("Zero or negative coarse candidate work")
    normalized = candidates / np.sqrt(energy)
    h = normalized.T @ (a @ normalized)
    values, vectors = linalg.eigh((h + h.T) * 0.5)
    keep = values > values[-1] * 1e-10
    basis = normalized @ (vectors[:, keep] / np.sqrt(values[keep]))
    # Recompute the actual action after cancellation-prone compression of
    # nearly coincident full/half columns. Rewhiten the small retained Gram.
    gram = basis.T @ (a @ basis)
    triangular = linalg.cholesky((gram + gram.T) * 0.5, lower=True)
    basis = linalg.solve_triangular(triangular, basis.T, lower=True).T
    ab = a @ basis
    defect = np.linalg.norm(basis.T @ ab - np.eye(basis.shape[1]), ord=2)
    if defect > 1e-8:
        raise ValueError(f"Coarse A-orthonormality failed: {defect:.3e}")
    discarded = normalized - basis @ (ab.T @ normalized)
    coverage = np.maximum(0., np.sum(discarded * (a @ discarded), axis=0))
    return basis, {"rank": basis.shape[1], "input_rank": candidates.shape[1],
                   "relative_cutoff": 1e-10, "a_orthonormality_error": float(defect),
                   "candidate_energy_left": coverage.tolist(),
                   "retained_gram_condition": float(values[-1] / values[keep][0])}


class Balanced:
    """Exact coarse Galerkin factor and two adjoint projections around fixed inverse B."""

    def __init__(self, a, basis, base):
        self.z = basis
        self.az = a @ basis
        self.gram = linalg.cho_factor((basis.T @ self.az + self.az.T @ basis) * 0.5)
        self.base = base

    def apply(self, r):
        coarse = linalg.cho_solve(self.gram, self.z.T @ r)
        smoothed = self.base(r - self.az @ coarse)
        post = linalg.cho_solve(self.gram, self.az.T @ smoothed)
        return smoothed + self.z @ (coarse - post)

    def q(self, r):
        return self.z @ linalg.cho_solve(self.gram, self.z.T @ r)


def batched_pcg(a, scaled, weight, b, precondition, maximum, stop):
    """Independent columns, with residual replacement and original-coordinate termination."""
    norms = stable_norm(b)
    safe = np.where(norms > 0., norms, 1.)
    original_rhs = b / safe
    scaled_rhs = weight[:, None] * original_rhs
    y = np.zeros_like(scaled_rhs)
    ncase = b.shape[1]
    live = np.flatnonzero(norms > 0.)
    active_iterations = np.zeros(ncase, dtype=int)
    reason = np.full(ncase, "ZERO_RHS", dtype="U32")
    reason[live] = "ITERATION_LIMIT"
    r = scaled_rhs.copy()
    direction = np.zeros_like(r)
    rho = np.zeros(ncase)
    history = []
    for iteration in range(1, maximum + 1):
        if not live.size:
            break
        z = precondition(r[:, live])
        rho_next = np.sum(r[:, live] * z, axis=0)
        if np.any(rho_next <= 0.) or not np.isfinite(rho_next).all():
            raise ValueError("Nonpositive PCG preconditioned work")
        restart = iteration % 96 == 1
        if restart:
            direction[:, live] = z
        else:
            direction[:, live] = z + direction[:, live] * (rho_next / rho[live])
        rho[live] = rho_next
        ap = scaled @ direction[:, live]
        curvature = np.sum(direction[:, live] * ap, axis=0)
        if np.any(curvature <= 0.) or not np.isfinite(curvature).all():
            raise ValueError("Nonpositive PCG original curvature")
        alpha = rho_next / curvature
        y[:, live] += direction[:, live] * alpha
        r[:, live] -= ap * alpha
        active_iterations[live] = iteration
        if iteration % 8 == 0 or iteration == maximum:
            d = weight[:, None] * y[:, live]
            residual = original_rhs[:, live] - a @ d
            rel = stable_norm(residual)
            history.append({"iteration": iteration, "active_columns": live.tolist(),
                            "true_original_relative_residuals": rel.tolist()})
            done = rel <= stop
            reason[live[done]] = "ORIGINAL_TARGET"
            if iteration % 96 == 0:
                r[:, live] = weight[:, None] * residual
            live = live[~done]
    return weight[:, None] * y * safe, active_iterations.tolist(), reason.tolist(), history


def factor_at(path, factor_cls):
    start = perf_counter()
    data = loadmat(path, squeeze_me=True, spmatrix=True, variable_names=["L", "p", "d"])
    factor = factor_cls(data["L"], data["p"] - 1, data["d"])
    return factor, perf_counter() - start


def report_action(matrix, goals, oracle, b, solver, direct, repeats, repeat_on_admission):
    measurements = []
    for _ in range(repeats):
        start = perf_counter()
        answer, iterations, reason, history = solver(b)
        solution_s = perf_counter() - start
        guard = native_gate(matrix, b, answer, oracle, goals)
        chosen = np.array([entry["accepted"] and flag in ("ORIGINAL_TARGET", "ZERO_RHS", "DIRECT")
                           for entry, flag in zip(guard, reason, strict=True)])
        fallback_s = 0.
        if not chosen.all():
            replacement = perf_counter()
            exact = direct.solve(b[:, ~chosen])
            rescue = native_gate(matrix, b[:, ~chosen], exact, oracle[:, ~chosen], goals)
            if not all(row["accepted"] for row in rescue):
                raise ValueError("Same operator exact fallback failed")
            fallback_s = perf_counter() - replacement
        measurements.append({"solve_s": solution_s, "fallback_s": fallback_s,
                             "complete_s": perf_counter() - start, "admitted": chosen.tolist(),
                             "iterations": iterations, "reasons": reason, "guards": guard,
                             "convergence": history})
        if repeat_on_admission and not chosen.all():
            break
    times = [entry["complete_s"] for entry in measurements]
    return {"rows": measurements, "p50_s": statistics.median(times),
            "p95_s": float(np.quantile(times, .95)), "warm_repetitions": len(times)}


def bound_spectral(src, matrix_id, weight):
    entry = read(checked(src))
    lookup = {"path": entry["basis"], "sha256": entry["basis_sha256"]}
    if entry["matrix_sha256"] != matrix_id or entry["status"] != "BASIS_NUMERICALLY_QUALIFIED":
        raise ValueError("Different operator in spectral provider")
    with np.load(checked(lookup), allow_pickle=False) as archive:
        return archive["global_protected_basis"] / weight[:, None], archive["goal_span"] / weight[:, None]


def paired_work(records, bases, arguments, out, factor_cls):
    from scipy.sparse.linalg import norm as sparse_norm

    for i, record in enumerate(records):
        previous = records[1-i]
        a = sparse.load_npz(checked(record["exact_matrix"])).tocsr()
        if (matrix_digest(a) != record["exact_matrix"]["matrix_digest"]
                or sparse_norm(a - a.T) / sparse_norm(a) > 1e-14):
            raise ValueError("Changed original operator scaling or symmetry")
        unswapped = (a + a.T) * .5
        weight = 1. / np.sqrt(a.diagonal())
        scaled = (unswapped.multiply(weight[:, None]).multiply(weight[None, :])).tocsr()
        if record["matrix_shape"] != previous["matrix_shape"]:
            raise ValueError("Cannot recycle a foreign support")
        exact, exact_archive_open = factor_at(checked(record["original_factor"]), factor_cls)
        donor, donor_archive_open = factor_at(checked(previous["original_factor"]), factor_cls)
        indexes = record["qualified_oracle_rhs_indices"]
        goals = sparse.load_npz(checked(record["goals"])).tocsr()
        with np.load(checked(record["rhs"]), allow_pickle=False) as bank:
            b0, xref0 = bank["original_rhs"][:, indexes], bank["original_reference"][:, indexes]
        with np.load(checked(bases[record["id"]]["independent_eval"]), allow_pickle=False) as eval_set:
            new_rhs, new_ref = eval_set["rhs"], eval_set["reference"]
            names = eval_set["families"].tolist()
        b = np.column_stack((b0, new_rhs, b0[:, 0], np.zeros(a.shape[0]),
                             b0[:, 0] + 1e-10 * b0[:, -1], -1e-80 * b0[:, -1], 1e80 * b0[:, 0]))
        oracle = np.column_stack((xref0, new_ref, xref0[:, 0], np.zeros(a.shape[0]),
                                  xref0[:, 0] + 1e-10 * xref0[:, -1], -1e-80 * xref0[:, -1], 1e80 * xref0[:, 0]))
        # Absolute goal rows follow the unchanged gate. Extreme-scale controls are evaluated
        # after a reversible scale inversion and reported separately from native admission.
        native = len(indexes) + len(names)
        classes = indexes + names + ["duplicate", "zero", "near_dependent", "signed_tiny", "huge"]
        scales = np.ones(b.shape[1])
        scales[-2:] = [1e-80, 1e80]
        measured_b = b / scales
        measured_ref = oracle / scales
        raw_shape = list(b.shape)
        donor_basis, _ = bound_spectral(bases[previous["id"]]["frozen_basis"],
                                        previous["exact_matrix"]["matrix_digest"], weight)
        _, exact_goals = bound_spectral(bases[record["id"]]["frozen_basis"],
                                        record["exact_matrix"]["matrix_digest"], weight)
        start = perf_counter()
        schwarz = AlgebraicSchwarz(scaled, arguments["blocks"], arguments["overlap_fraction"],
                                   arguments["local_modes"], arguments["eigen_seed"])
        schwarz_setup = perf_counter() - start
        start = perf_counter()
        directions = np.column_stack((exact_goals, donor_basis, schwarz.modes))
        coarse, condition = normalized_coarse(scaled, directions)
        if max(condition["candidate_energy_left"][:exact_goals.shape[1]]) > 1e-10:
            raise ValueError("Recycled basis lost protected target adjoints")
        balanced = Balanced(scaled, coarse, schwarz.apply)
        balanced_setup = perf_counter() - start
        fixed_base = verify_spd_action(scaled, schwarz.apply)
        fixed_balance = verify_spd_action(scaled, balanced.apply)
        yref = new_ref / weight[:, None]
        rref = yref - balanced.q(scaled @ yref)
        remaining = np.sum(rref * (scaled @ rref), axis=0) / np.sum(yref * (scaled @ yref), axis=0)
        print(f"{record['id']} 1- and 2-level setup ready, coarse rank {coarse.shape[1]}", flush=True)

        def direct(rhs):
            return exact.solve(rhs), [0] * rhs.shape[1], ["DIRECT"] * rhs.shape[1], []

        def recycled(rhs):
            value = donor.solve(rhs)
            for _ in range(arguments["previous_factor_refinements"]):
                value += donor.solve(rhs - a @ value)
            return (value, [arguments["previous_factor_refinements"] + 1] * rhs.shape[1],
                    ["DIRECT"] * rhs.shape[1], [])

        routes = {}
        plans = [
            ("EXACT_ARCHIVED", direct, False),
            ("OPPOSITE_DT_FIXED_REFINEMENT", recycled, False),
            ("JACOBI_PCG", lambda rhs: batched_pcg(a, scaled, weight, rhs, lambda x: x,
                                                   arguments["pcg_limit"], arguments["inner_original_rtol"]), True),
            ("ALGEBRAIC_SCHWARZ_PCG", lambda rhs: batched_pcg(a, scaled, weight, rhs, schwarz.apply,
                                                             arguments["pcg_limit"],
                                                             arguments["inner_original_rtol"]), True),
            ("BALANCED_RECYCLED_PCG", lambda rhs: batched_pcg(a, scaled, weight, rhs, balanced.apply,
                                                            arguments["pcg_limit"],
                                                            arguments["inner_original_rtol"]), True),
        ]
        for name, method, repeat_if_pass in plans:
            result = report_action(a, goals, measured_ref, measured_b, method, exact,
                                   arguments["repeats"], repeat_if_pass)
            # Retain exact magnitude checks for the iterative algorithm without comparing
            # metre-valued goals on arbitrarily amplified synthetic displacements.
            if name in ("EXACT_ARCHIVED", "OPPOSITE_DT_FIXED_REFINEMENT", "BALANCED_RECYCLED_PCG"):
                begin = perf_counter()
                extreme, steps, why, _ = method(b[:, -2:])
                scaled_extreme = extreme / scales[-2:]
                extreme_guard = native_gate(a, measured_b[:, -2:], scaled_extreme, measured_ref[:, -2:], goals)
                result["actual_magnitude_controls"] = {"factors": scales[-2:].tolist(), "guards": extreme_guard,
                                                       "iterations": steps, "reasons": why,
                                                       "measured_s": perf_counter() - begin}
            routes[name] = result
            write(out / f"{record['id']}_{name}.json", result)
            print(f"{record['id']} {name} p50={result['p50_s']:.3f}s trials={result['warm_repetitions']}",
                  flush=True)
        winner = min((value["p95_s"], key) for key, value in routes.items()
                     if all(all(r["admitted"][:native]) for r in value["rows"]))[1]
        output = {"id": record["id"], "same_support_receipt": arguments["same_support_receipt"],
                  "matrix": record["exact_matrix"], "donor_matrix": previous["exact_matrix"],
                  "receipts": bases[record["id"]], "raw_shape": raw_shape,
                  "cases": classes, "approved_original_rhs": len(indexes), "independent_cases": len(names),
                  "held_reference_indices": record["original_oracle_hold_indices"],
                  "operator_goals": goals.shape[0], "selected_by_warm_p95": winner,
                  "resident_setup": {"exact_archive_reopen_s": exact_archive_open,
                                     "opposite_archive_reopen_s": donor_archive_open,
                                     "algebraic_overlaps": schwarz_setup, "balanced_recycled": balanced_setup},
                  "local_pencil": {"status": "ALGEBRAIC_PRINCIPAL_CSR_PENCIL",
                                   "partition_unity_max_defect": schwarz.cover_defect,
                                   "max_membership": schwarz.max_multiplicity, "subdomains": schwarz.records},
                  "fixed_base_audit": fixed_base, "fixed_balance_audit": fixed_balance,
                  "balanced_basis": condition, "independent_coarse_relative_energy_left": remaining.tolist(),
                  "routes": routes}
        write(out / (record["id"] + "_RESULT.json"), output)
        yield output
        del exact, donor, schwarz, balanced
        gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("--program-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from vkm_world.representations.world0.native_factor_batch import NativeFactorBatch

    program_ref = {"path": str(args.program), "sha256": args.program_sha256}
    program = read(checked(program_ref))
    pack = read(checked(program["matched_pack"]))
    scope = read(checked(program["same_support_receipt"]))
    ids = {scope["outputs"][key]["matrix_digest"] for key in ("A_NATIVE_CSR", "A_HALF_NATIVE_CSR")}
    if {op["exact_matrix"]["matrix_digest"] for op in pack["operators"]} != ids:
        raise ValueError("No exact original common-support witness")
    args.output.mkdir()
    results = list(paired_work(pack["operators"], program["bases"], program, args.output, NativeFactorBatch))
    write(args.output / "RESULT.json", {"status": "SCOPED_PASS", "program": program_ref,
                                        "profile": "native same-support algebraic spectral recycle, no GenEO claim",
                                        "operators": [{key: value for key, value in entry.items() if key != "routes"}
                                                      for entry in results]})


if __name__ == "__main__":
    main()
