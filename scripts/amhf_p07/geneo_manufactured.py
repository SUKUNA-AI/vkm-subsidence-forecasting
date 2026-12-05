"""Construct the Spillane et al. overlap pencil from actual P1 element energies."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.sparse.linalg import cg

from vkm_world.representations.world0.global_mechanics import GlobalAction, fixed_overlapping_schwarz
from vkm_world.representations.world0.overlap_spectrum import local_overlap_spectrum
from vkm_world.representations.world0.solver_capability import Capability, matrix_fingerprint


def triangular_elasticity(side, contrast):
    row, col = np.indices((side, side))
    lower = row.ravel() * (side + 1) + col.ravel()
    right = lower + 1
    upper = lower + (side + 1)
    diagonal = upper + 1
    tri_nodes = np.stack(
        (np.stack((lower, right, diagonal), axis=1), np.stack((lower, diagonal, upper), axis=1)),
        axis=1,
    ).reshape(-1, 3)
    x, y = np.meshgrid(np.arange(side+1), np.arange(side+1))
    xy = np.column_stack((x.ravel(), y.ravel()))
    local = xy[tri_nodes[:2]]
    gradient = np.linalg.inv(
        np.concatenate((np.ones((2, 3, 1)), local), axis=2)
    )[:, 1:, :]
    b = np.zeros((2, 3, 6))
    b[:, 0, 0::2] = gradient[:, 0]
    b[:, 1, 1::2] = gradient[:, 1]
    b[:, 2, 0::2] = gradient[:, 1]
    b[:, 2, 1::2] = gradient[:, 0]
    material = np.array([[3., 1., 0.], [1., 3., 0.], [0., 0., 1.]])
    cell = 0.5 * (b.transpose(0, 2, 1) @ material @ b)
    mask = (row.ravel() % 7 == 1) | ((col.ravel() % 9 == 4) & (row.ravel() % 3 != 0))
    scale = np.where(mask, contrast, 1.0)
    energies = (scale[:, None, None, None] * cell).reshape(-1, 6, 6)
    free = np.all((0 < xy) & (xy < side), axis=1)
    addresses = np.full((len(xy), 2), -1, dtype=np.int64)
    addresses[free] = np.arange(2 * free.sum()).reshape(-1, 2)
    return addresses[tri_nodes].reshape(-1, 6), energies, 2 * int(free.sum())


def assemble(addresses, energies, count):
    source = np.broadcast_to(addresses[:, :, None], energies.shape).ravel()
    target = np.broadcast_to(addresses[:, None, :], energies.shape).ravel()
    keep = (source >= 0) & (target >= 0)
    result = sparse.coo_matrix(
        (energies.ravel()[keep], (source[keep], target[keep])), shape=(count, count)
    ).tocsr()
    result.eliminate_zeros()
    return result


def subdomains(side, width, overlap):
    tiles = []
    for left in range(0, side, width):
        for bottom in range(0, side, width):
            row = np.arange(max(0, bottom - overlap), min(side, bottom + width + overlap))
            col = np.arange(max(0, left - overlap), min(side, left + width + overlap))
            cells = (row[:, None] * side + col[None, :]).ravel()
            tiles.append((2 * cells[:, None] + np.array([0, 1])).ravel())
    return tiles


def local_data(addresses, count, tiles):
    total_support = np.bincount(addresses[addresses >= 0], minlength=count)
    cover = np.zeros(count, dtype=int)
    element_cover = np.zeros(len(addresses), dtype=int)
    supports = []
    for ids in tiles:
        element_cover[ids] += 1
        local = addresses[ids]
        free = local[local >= 0]
        labels, stars = np.unique(free, return_counts=True)
        interior = stars == total_support[labels]
        cover[labels[interior]] += 1
        supports.append((labels, interior))
    if (cover <= 0).any():
        raise ValueError("Element overlaps do not cover the full support")
    return cover, element_cover, supports


def solve(matrix, preconditioner, rhs, exact):
    iterations = 0

    def counted(_):
        nonlocal iterations
        iterations += 1

    start = perf_counter()
    x, status = cg(matrix, rhs, rtol=2e-11, maxiter=1500, M=preconditioner, callback=counted)
    x_error = x - exact
    return {
        "iterations": iterations, "scipy_status": status,
        "elapsed_s": perf_counter() - start,
        "relative_residual": float(np.linalg.norm(rhs - matrix @ x) / np.linalg.norm(rhs)),
        "relative_energy_error": float(np.sqrt((x_error @ (matrix @ x_error)) / (exact @ rhs))),
    }


def run(side, width, overlap, contrast, cutoff):
    start = perf_counter()
    addresses, elements, count = triangular_elasticity(side, contrast)
    matrix = assemble(addresses, elements, count)
    # Symmetrize only duplicate-summation roundoff, preserving the element form.
    error = np.linalg.norm((matrix - matrix.T).data, ord=np.inf) if (matrix - matrix.T).nnz else 0
    if error > 32 * np.finfo(float).eps * np.abs(matrix.data).max():
        raise ArithmeticError("Element assembly asymmetry exceeds roundoff")
    matrix = (0.5 * (matrix + matrix.T)).tocsr()
    capability = Capability(
        matrix_fingerprint(matrix), "SPD", "PCG",
        "P1 elastic energy with positive Lamé moduli and full fixed boundary removes all rigid modes",
        None,
    )
    tiles = subdomains(side, width, overlap)
    cover, element_cover, supports = local_data(addresses, count, tiles)
    partition = np.zeros(count)
    columns = []
    details = []
    for ids, (labels, inside) in zip(tiles, supports, strict=True):
        local = addresses[ids]
        indices = np.where(local >= 0, np.searchsorted(labels, local), -1)
        neumann = assemble(indices, elements[ids], len(labels)).toarray()
        overlapping = element_cover[ids] > 1
        restricted = assemble(indices[overlapping], elements[ids[overlapping]], len(labels)).toarray()
        weights = inside / cover[labels]
        partition[labels] += weights
        modes = local_overlap_spectrum(neumann, restricted, weights, cutoff=cutoff)
        if len(modes.eigenvalues):
            size = modes.functions.shape[1]
            weighted = weights[:, None] * modes.functions
            columns.append(sparse.coo_matrix(
                (weighted.ravel(), (np.repeat(labels, size), np.tile(np.arange(size), len(labels)))),
                shape=(count, size),
            ).tocsr())
        details.append({
            "local_dof": len(labels), "interior_dof": int(inside.sum()),
            "finite_rank": modes.overlap_rank, "common_nullity": modes.common_nullity,
            "kept": len(modes.eigenvalues), "largest_kept": float(modes.eigenvalues.max(initial=0.0)),
            "max_pencil_defect": float(modes.relative_residuals.max(initial=0.0)),
        })
    partition_defect = float(np.max(np.abs(partition - 1)))
    if partition_defect > 1e-14 or not columns:
        raise ArithmeticError("Partition-of-unity or selected coarse span is empty")
    z = sparse.hstack(columns, format="csr")
    gram = (z.T @ (matrix @ z)).toarray()
    eigen, orientation = eigh(0.5 * (gram + gram.T))
    independent = eigen > 1e-12 * eigen[-1]
    normalized = (z @ orientation[:, independent]) / np.sqrt(eigen[independent])
    spectrum_s = perf_counter() - start

    start = perf_counter()
    local = fixed_overlapping_schwarz(matrix, capability, [labels[inside] for labels, inside in supports])
    local_setup_s = perf_counter() - start
    start = perf_counter()
    additive = GlobalAction(matrix, capability, normalized, base=local)
    balanced = GlobalAction(matrix, capability, normalized, base=local, balanced=True)
    coarse_setup_s = perf_counter() - start
    rng = np.random.default_rng(7559)
    exact = rng.normal(size=count)
    rhs = matrix @ exact
    return {
        "side": side, "dof": count, "nnz": matrix.nnz, "modulus_contrast": contrast,
        "vertices_per_block": width+1, "overlap_elements": overlap, "subdomains": len(tiles),
        "partition_of_unity_max_defect": partition_defect, "cutoff": cutoff,
        "coarse_candidates": z.shape[1], "coarse_rank": normalized.shape[1],
        "spectral_setup_s": spectrum_s, "local_setup_s": local_setup_s, "coarse_setup_s": coarse_setup_s,
        "local_spectra": details,
        "one_level": solve(matrix, local.operator, rhs, exact),
        "additive": solve(matrix, additive.as_preconditioner().operator, rhs, exact),
        "balanced": solve(matrix, balanced.as_preconditioner().operator, rhs, exact),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    settings = json.loads(args.program.read_text(encoding="utf-8-sig"))
    cases = []
    for config in settings["cases"]:
        result = run(**config)
        cases.append(result)
        print({k: v for k, v in result.items() if k != "local_spectra"}, flush=True)
    args.out.write_text(json.dumps({
        "scope": "MANUFACTURED_PLANE_STRAIN_P1_ELEMENT_GENE0",
        "publication": "https://doi.org/10.1007/s00211-013-0576-y",
        "physical_admission": False, "cases": cases,
    }, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
