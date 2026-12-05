"""Verify an element-based GenEO pencil on a source-owned physical patch."""

import argparse
from pathlib import Path
import sys

import numpy as np
from scipy import linalg, sparse

from scripts.amhf_p04.native_binding import matrix_digest
from scripts.amhf_p07.hypre_benchmark import native_gate
from scripts.amhf_p08.global_recycle import Balanced, factor_at, normalized_coarse
from scripts.amhf_p08.oracle_precision import checked, pinned, read, stable_norm, write


def element_maps(ownership, binding):
    p = sparse.load_npz(checked(binding["outputs"]["P_NATIVE_CSR"])).tocsr()
    with np.load(checked(binding["outputs"]["ALGB_VECTORS"]), allow_pickle=False) as archive:
        free = archive["free_raw"]
        diagonal = archive["D_raw"]
    with np.load(checked(ownership["forms"]), allow_pickle=False) as data:
        ids = data["parent_prisms_0"]
        raw = data["coarse_raw_dof_0"]
        local = data["K"][:, :18, :18].copy()
        points = data["points_m"][:, :6].copy()
        if (len(set(ids)) != len(ids) or not np.isin(raw, free).all()
                or not np.array_equal(data["coarse_raw_D"], diagonal[raw])
                or np.count_nonzero(data["S"])):
            raise ValueError("Selected elements lack exact active support or are not memory inactive")
    elements = []
    for i, index in enumerate(raw):
        mapped = p[index]
        columns = np.unique(mapped.indices)
        if len(columns) != 18:
            raise ValueError("Owned parent cell lacks eighteen distinct original coordinates")
        dense = diagonal[index, None] * mapped[:, columns].toarray()
        elements.append((columns, dense.T @ local[i] @ dense))
    return ids, raw, elements, local, points


def assemble(elements, selected, columns):
    result = np.zeros((len(columns), len(columns)))
    for i in selected:
        addresses, values = elements[i]
        local = np.searchsorted(columns, addresses)
        result[np.ix_(local, local)] += values
    return (result + result.T) * 0.5


def factored_finite_pencil(a, overlap, d, cutoff):
    """Use a verified Neumann energy factor instead of subtracting a singular Schur Gram."""
    from vkm_world.representations.world0.overlap_spectrum import LocalOverlapSpectrum

    aref, avec = linalg.eigh(a)
    if aref[0] < -1e-12 * aref[-1]:
        raise ValueError("Original assembled Neumann energy is indefinite")
    energetic = aref > 1e-12 * aref[-1]
    energy = np.sqrt(aref[energetic])[:, None] * avec[:, energetic].T
    reconstruct = np.linalg.norm(energy.T @ energy - a, 2) / aref[-1]
    if reconstruct > 2e-12:
        raise ValueError("Neumann energy factor changed the original matrix")
    b = d[:, None] * overlap * d
    beta, q = linalg.eigh(b)
    if beta[0] < -1e-12 * beta[-1] or beta[-1] <= 0.:
        raise ValueError("Owned overlap metric is not positive semidefinite")
    active = beta > 1e-12 * beta[-1]
    finite, zero = q[:, active], q[:, ~active]
    if zero.shape[1]:
        left, singular, right = linalg.svd(energy @ zero, full_matrices=False)
        separated = singular ** 2 > 1e-12 * aref[-1]
        minimum_energy_lift = finite - (zero @ right[separated].T) @ (
            (left[:, separated].T @ (energy @ finite)) / singular[separated, None])
        nullity = zero.shape[1] - int(separated.sum())
    else:
        minimum_energy_lift = finite
        nullity = 0
    whitened = minimum_energy_lift / np.sqrt(beta[active])
    f = energy @ whitened
    gram = f.T @ f
    values, vectors = linalg.eigh((gram + gram.T) * 0.5)
    selected = (values <= cutoff)
    eigenvalues = np.maximum(0., values[selected])
    functions = whitened @ vectors[:, selected]
    residual = stable_norm(a @ functions - (b @ functions) * eigenvalues)
    den = stable_norm(functions) * (np.linalg.norm(a, np.inf) + np.linalg.norm(b, np.inf) * eigenvalues)
    return LocalOverlapSpectrum(eigenvalues, functions, residual / den, int(active.sum()), nullity), reconstruct


def patch_pencil(ownership, binding, subdomains, threshold):
    ids, raw, elements, original, points = element_maps(ownership, binding)
    if set().union(*(set(row) for row in subdomains)) != set(range(len(elements))):
        raise ValueError("Incomplete coverage of owned element patch")
    all_columns = np.unique(np.concatenate([row[0] for row in elements]))
    subset_columns = [np.unique(np.concatenate([elements[j][0] for j in row])) for row in subdomains]
    weights = []
    for own, columns in zip(subdomains, subset_columns, strict=True):
        outside = [elements[j][0] for j in range(len(elements)) if j not in own]
        artificial = np.unique(np.concatenate(outside)) if outside else np.empty(0, dtype=int)
        eligible = ~np.isin(columns, artificial)
        weights.append(eligible.astype(float))
    coverage = np.zeros(len(all_columns))
    for address, w in zip(subset_columns, weights, strict=True):
        coverage[np.searchsorted(all_columns, address)] += w
    if np.any(coverage <= 0):
        raise ValueError("Patch artificial boundary leaves an unowned coarse coordinate")
    element_membership = np.bincount(np.concatenate(subdomains), minlength=len(elements))
    if np.count_nonzero(element_membership > 1) == 0:
        raise ValueError("No actual shared elements")
    base = []
    proof = []
    for i, (own, columns, weight) in enumerate(zip(subdomains, subset_columns, weights, strict=True)):
        index = np.searchsorted(all_columns, columns)
        d = weight / coverage[index]
        overlap = [j for j in own if element_membership[j] > 1]
        neumann = assemble(elements, own, columns)
        overlap_form = assemble(elements, overlap, columns)
        if np.any(neumann.diagonal() <= 0.):
            raise ValueError("Nonpositive physical patch diagonal")
        # Equilibrate both forms in the same coordinates. The diagonal commutes
        # with partition weights and neither original physical form changes.
        scale = 1. / np.sqrt(neumann.diagonal())
        congruence = scale[:, None] * scale
        spectrum, factor_defect = factored_finite_pencil(neumann * congruence, overlap_form * congruence,
                                                         d, threshold)
        if not len(spectrum.eigenvalues) or np.any(spectrum.relative_residuals > 1e-8):
            raise ValueError("Owned patch GenEO pencil produced no qualified directions")
        z = np.zeros((len(all_columns), len(spectrum.eigenvalues)))
        physical_functions = scale[:, None] * spectrum.functions
        z[index] = d[:, None] * physical_functions
        scaled_overlap = d[:, None] * overlap_form * d
        res = neumann @ physical_functions - (scaled_overlap @ physical_functions) * spectrum.eigenvalues
        work_scale = (np.linalg.norm(neumann, np.inf) +
                      np.linalg.norm(scaled_overlap, np.inf) * spectrum.eigenvalues)
        original_error = stable_norm(res) / (work_scale * stable_norm(physical_functions))
        if np.any(original_error > 1e-8):
            raise ValueError("Pencil does not close in the original physical coordinates")
        base.append(z)
        proof.append({"subdomain": i, "elements": ids[own].tolist(), "overlap": ids[overlap].tolist(),
                      "active_coordinates": len(columns), "nonzero_partition_weights": int(np.count_nonzero(d)),
                      "neumann_nullity_scaled": int(np.count_nonzero(
                          np.abs(linalg.eigvalsh(neumann)) <= 1e-12 * np.linalg.norm(neumann, 2))),
                      "overlap_rank": spectrum.overlap_rank, "common_nullity": spectrum.common_nullity,
                      "eigenvalues": spectrum.eigenvalues.tolist(),
                      "neumann_energy_factor_defect": factor_defect,
                      "relative_pencil_errors": spectrum.relative_residuals.tolist(),
                      "original_relative_pencil_errors": original_error.tolist()})
    rigid_errors = []
    for kin, xyz in zip(original, points, strict=True):
        relative = xyz - xyz.mean(axis=0)
        translations = np.broadcast_to(np.eye(3), (6, 3, 3))
        rotations = np.stack([np.cross(ax, relative) for ax in np.eye(3)], axis=-1)
        rigid = np.concatenate((translations, rotations), axis=-1).reshape(18, 6)
        rigid_errors.append(float(np.max(stable_norm(kin @ rigid) /
                                         (np.linalg.norm(kin, 2) * stable_norm(rigid)))))
    if max(rigid_errors) > 1e-12:
        raise ValueError("Original owned kernel fails rigid motion")
    total = assemble(elements, list(range(len(elements))), all_columns)
    return all_columns, np.column_stack(base), total, proof, rigid_errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("--program-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from vkm_world.representations.world0.native_factor_batch import NativeFactorBatch

    ref = {"path": str(args.program), "sha256": args.program_sha256}
    spec = read(checked(ref))
    ownership = read(checked(spec["ownership"]))
    binder = read(checked(spec["binding"]))
    if ownership["C1"] != binder["geometry"] or ownership["field_rows_opened"]:
        raise ValueError("Wrong scope for owned mechanical patch")
    cols, local_z, local_k, pencils, rigid = patch_pencil(
        ownership, binder, spec["subdomains"], spec["threshold"])
    args.output.mkdir()
    actual = []
    pack = read(checked(spec["pack"]))
    for row in pack["operators"]:
        a = sparse.load_npz(checked(row["exact_matrix"])).tocsr()
        if matrix_digest(a) != row["exact_matrix"]["matrix_digest"]:
            raise ValueError("Wrong original matrix digest")
        correction = a[cols, :][:, cols].toarray()
        outside = correction - local_k
        eig_outside = linalg.eigvalsh((outside + outside.T) * 0.5)
        if eig_outside[0] < -1e-10 * np.linalg.norm(correction, 2):
            raise ValueError("Owned physical forms are incompatible with the restricted original operator")
        z = np.zeros((a.shape[0], local_z.shape[1]))
        z[cols] = local_z
        principal, condition = normalized_coarse(a, z)
        product = Balanced(a, principal, lambda r: r / a.diagonal()[:, None])
        goals = sparse.load_npz(checked(row["goals"])).tocsr()
        factor, cold = factor_at(checked(row["original_factor"]), NativeFactorBatch)
        random = np.random.default_rng(spec["seed"])
        b = np.zeros((a.shape[0], 3))
        b[cols, :2] = random.normal(size=(len(cols), 2))
        b[:, 2] = random.normal(size=a.shape[0])
        truth = factor.solve(b)
        seed_guard = native_gate(a, b, truth, truth, goals)
        rejected = np.flatnonzero([not item["accepted"] for item in seed_guard])
        if rejected.size:
            truth[:, rejected] += factor.solve(b[:, rejected] - a @ truth[:, rejected])
        reread = native_gate(a, b, truth, truth, goals)
        accepted = np.array([item["accepted"] for item in reread])
        with np.load(checked(row["rhs"]), allow_pickle=False) as archive:
            keys = np.asarray(row["qualified_oracle_rhs_indices"][:2])
            archived_b = archive["original_rhs"][:, keys]
            archived_truth = archive["original_reference"][:, keys]
        archive_gate = native_gate(a, archived_b, archived_truth, archived_truth, goals)
        if not all(item["accepted"] for item in archive_gate):
            raise ValueError("Inherited protected original oracle failed readback")
        candidate = product.q(b)
        remaining = truth - candidate
        delta = np.sum(remaining * (a @ remaining), axis=0) / np.sum(truth * (a @ truth), axis=0)
        archived_q = product.q(archived_b)
        archived_delta = archived_truth - archived_q
        archived_ratio = (np.sum(archived_delta * (a @ archived_delta), axis=0) /
                          np.sum(archived_truth * (a @ archived_truth), axis=0))
        actual.append({"operator": row["id"], "matrix_sha": row["exact_matrix"]["matrix_digest"],
                       "complement_principal_minimum_eigenvalue": float(eig_outside[0]),
                       "patch_basis": condition, "direct_reference_guards_first": seed_guard,
                       "direct_reference_guards": reread,
                       "relative_energy_left_after_coarse_action": [
                           float(val) if flag else None for val, flag in zip(delta, accepted, strict=True)],
                       "coarse_action_original_guards": native_gate(
                           a, b[:, accepted], candidate[:, accepted], truth[:, accepted], goals),
                       "archived_reference_guards": archive_gate,
                       "archived_source_indices": keys.tolist(),
                       "archived_relative_energy_left_after_coarse_action": archived_ratio.tolist(),
                       "archived_coarse_action_guards": native_gate(a, archived_b, archived_q, archived_truth, goals),
                       "direct_archived_factor_reader_s": cold})
    write(args.output / "RESULT.json", {
        "status": "SCOPED_PHYSICAL_ELEMENT_GENEO_PENCIL",
        "scope": "owned patch only, exact primal energy, no complete native GenEO solve",
        "program": ref, "owned_elements": ownership["forms"], "original_support_size": len(cols),
        "local_rigid_residual": rigid, "pencils": pencils, "original_operator_checks": actual,
        "physical_overlap_counts_once_in_original_operator": True,
    })


if __name__ == "__main__":
    main()
