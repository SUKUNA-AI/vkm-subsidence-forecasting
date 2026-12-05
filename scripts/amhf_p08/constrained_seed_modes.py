"""Screen physical affine seeds on hash-bound native free coordinates."""

import argparse
from pathlib import Path

import numpy as np
from scipy import linalg, sparse

from scripts.amhf_p04.native_binding import matrix_digest
from scripts.amhf_p08.oracle_precision import checked, pinned, read, stable_norm, write


def constrained_affine_modes(free, diagonal, basis, xyz, parent, raw):
    free = np.asarray(free)
    if (parent.ndim != 1 or len(parent) != len(raw) or len(parent) % 3
            or len(np.unique(raw)) != len(raw) or len(np.unique(parent)) != len(parent)
            or np.any(parent < 0) or np.any(parent >= xyz.size) or not np.isin(raw, free).all()):
        raise ValueError("Invalid certified physical scatter")
    triples = parent.reshape(-1, 3)
    if (not np.all(triples % 3 == [0, 1, 2])
            or not np.all(triples // 3 == triples[:, :1] // 3)):
        raise ValueError("Physical affine seeds require complete parent Cartesian triples")
    retained = basis[free]
    if (retained.nnz != free.size or not np.array_equal(retained.indices, np.arange(free.size))
            or not np.all(retained.data == 1.) or not np.all(diagonal > 0.)):
        raise ValueError("Invalid native constraint basis")
    centered = xyz - xyz[(triples[:, 0] // 3)].mean(axis=0)
    radius = np.max(np.linalg.norm(centered, axis=1))
    if radius <= 0.:
        raise ValueError("Physical point cloud cannot support rotations")
    translations = np.broadcast_to(np.eye(3), (len(xyz), 3, 3))
    rotations = np.stack([np.cross(ax, centered / radius) for ax in np.eye(3)], axis=-1)
    raw_seed = np.concatenate((translations, rotations), axis=-1).reshape(xyz.size, 6)[parent]
    inverse = np.full(basis.shape[0], -1, dtype=int)
    inverse[free] = np.arange(len(free))
    constrained = np.zeros((len(free), 6))
    constrained[inverse[raw]] = raw_seed / diagonal[raw, None]
    physical = diagonal[:, None] * (basis @ constrained)
    component_error = stable_norm(physical[raw] - raw_seed) / stable_norm(raw_seed)
    fully_constrained = basis.getnnz(axis=1) == 0
    if np.max(component_error) > 1e-13 or np.any(physical[fully_constrained]):
        raise ValueError("Affine seeds violate the original kinematic support")
    return constrained, float(np.max(component_error)), int(fully_constrained.sum())


def screen(a, seeds, mu_max, rank_rtol):
    qdiag = np.sqrt(a.diagonal())
    left, sigma, _ = np.linalg.svd(qdiag[:, None] * seeds, full_matrices=False)
    rank = int(np.count_nonzero(sigma > rank_rtol * sigma[0])) if sigma.size else 0
    if not rank:
        raise ValueError("No linearly independent physical direction")
    trial = left[:, :rank] / qdiag[:, None]
    small = trial.T @ (a @ trial)
    values, vectors = linalg.eigh((small + small.T) * 0.5)
    if values[0] <= 0.:
        raise ValueError("Original qualified SPD operator has an unresolved direction")
    accept = values <= mu_max
    modes = trial @ vectors[:, accept]
    return modes, {"candidate_rank": rank, "scaled_rayleigh_eigenvalues": values.tolist(),
                   "predeclared_low_energy_max": mu_max, "accepted_low_energy_rank": modes.shape[1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("--program-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ref = {"path": str(args.program), "sha256": args.program_sha256}
    spec = read(checked(ref))
    geom = read(checked(spec["geometry"]))
    pack = read(checked(spec["pack"]))
    basis = sparse.load_npz(checked(geom["constraint"])).tocsr()
    with np.load(checked(geom["arrays"]), allow_pickle=False) as archive:
        free, diagonal, xyz, parent, raw = (
            archive[name] for name in ("free_raw", "raw_scale", "xyz", "known_parent_dofs", "native_raw_of_known"))
    seeds, defect, constrained = constrained_affine_modes(free, diagonal, basis, xyz, parent, raw)
    args.output.mkdir()
    reports = []
    for row in pack["operators"]:
        a = sparse.load_npz(checked(row["exact_matrix"])).tocsr()
        identity = row["exact_matrix"]["matrix_digest"]
        if matrix_digest(a) != identity or identity not in geom["operators"]:
            raise ValueError("Constraint support does not belong to this exact operator")
        modes, check = screen(a, seeds, spec["mu_max"], spec["rank_rtol"])
        if modes.shape[1]:
            path = args.output / (row["id"] + "_PROJECTED_AFFINE_MODES.npz")
            np.savez(path, modes=modes)
            check["qualified_payload"] = pinned(path)
        reports.append({"id": row["id"], "matrix_sha": identity, **check})
    write(args.output / "RESULT.json", {
        "status": "SCOPED_SCREENED_CONSTRAINED_PHYSICAL_AFFINE_SEEDS", "program": ref,
        "physical_source": spec["geometry"], "source_coordinates_proven_count": len(parent),
        "unclassified_coordinates": len(free) - len(parent), "exact_zero_constraint_rows": constrained,
        "physical_reconstruction_relative_error": defect, "qualified_operators": reports,
        "unmapped_extension": "zero on unproven free coordinates before exact constraint lifting",
        "mode_scope": "partial physical-support affine templates; no claim of global rigid motion or Hessian kernel",
    })


if __name__ == "__main__":
    main()
