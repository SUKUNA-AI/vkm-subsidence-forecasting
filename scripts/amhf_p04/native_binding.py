"""Export an actually solved subproblem of the adopted B23 fixed-carrier interval."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.sparse import load_npz, save_npz


ORIGIN_RECEIPT_SHA256 = "3771294222d01da86b8e91c246764623325a488a62a808f3eb42717d05bfeef0"
ORIGIN_STATE_SHA256 = "ea4a39729958c777dd5e8c41ca4ef873c0b55f632c2a63c951cb223562ac3912"
ORIGIN_INDEX_SHA256 = "7783502075bb405aedd18d0281473f603ec4cb0d5137a868ec16f9e625f09393"
DT_S = 3_524_220


def canonical(matrix):
    csr = matrix.tocsr(copy=True)
    csr.sum_duplicates()
    csr.sort_indices()
    return csr


def matrix_digest(matrix):
    csr = canonical(matrix)
    digest = hashlib.sha256()
    for array in (np.asarray(csr.shape, dtype="<i8"), csr.indptr.astype("<i8"),
                  csr.indices.astype("<i8"), csr.data.astype("<f8")):
        digest.update(array.tobytes())
    return digest.hexdigest()


def bind_origin(args):
    sys.path.insert(0, str(args.public / "scripts" / "amhf_p03"))
    import native_forward as adopted

    p03 = args.p03 / "a1"
    origin_ref = adopted.pin(p03 / "origin_2004_01" / "ORIGIN_2004_RECEIPT.json", ORIGIN_RECEIPT_SHA256)
    index_ref = adopted.pin(p03 / "ORIGIN_INDEX.json", ORIGIN_INDEX_SHA256)
    origin = adopted.read(origin_ref)
    index = adopted.read(index_ref)
    expected_clock = adopted.clock(2004)
    adopted.require(origin["native"]["data"]["sha256"] == ORIGIN_STATE_SHA256
                    and origin["clock_s"] == expected_clock and origin["research_cursor"] == 23
                    and len(origin["committed_ids"]) == 256 and not origin["calendar_write"],
                    "Origin payload is not the fixed P03 B23 accepted input")
    entry, = [item for item in index["rows"] if item["year"] == 2004]
    adopted.require(entry["physical_operator_sha256"] == origin["physical_operator_sha256"]
                    and entry["committed_ids"] == origin["committed_ids"],
                    "P03 accepted prefix or operator differs from origin")
    model = adopted.BoundInterval(args.history, entry, time.monotonic() + args.max_wall_s)
    adopted.require(model.recipe_sha256 == origin["operator_recipe_sha256"], "Unexpected operator recipe")
    fields = model.engine.birth.b14.reopened(origin["native"])
    model.tally = model.engine.validate_budget(origin["accuracy_budget"])
    return adopted, model, fields, origin_ref, index_ref, origin


def bind(args):
    started = time.monotonic()
    adopted, bound, fields, origin_ref, index_ref, origin = bind_origin(args)
    args.output.mkdir(parents=True, exist_ok=False)
    engine, model = bound.engine, bound.model
    snapshot = engine.fields_sha(fields)
    calendar = adopted.pin(bound.store / "checkpoint.json")
    full_factor = bound.factor(DT_S)
    half_factor = bound.factor(DT_S // 2)
    matrix = canonical(full_factor["A"])
    half_matrix = canonical(half_factor["A"])
    P = canonical(model["P"])
    free = model["free"]
    reduced_D = model["reduced_D"]
    adopted.require(matrix.dtype == np.float64 and np.isfinite(matrix.data).all()
                    and np.array_equal(reduced_D, fields["D"][free]) and np.all(reduced_D > 0),
                    "Physical basis or FP64 operator changed")
    retained = P[free]
    np.testing.assert_array_equal(retained.diagonal(), np.ones(len(free)))
    adopted.require(retained.nnz == len(free), "Raw-to-free rows are not exact identity")
    captured = {}

    def capture(rhs):
        adopted.require(not captured, "Native substep invoked multiple global linear corrections")
        x_ref = full_factor["solve"](rhs)
        captured.update(rhs=rhs.copy(), x_ref=x_ref.copy())
        return x_ref

    _, guard = engine.substep(model, bound.cohorts, fields, DT_S,
                              {**full_factor, "solve": capture})
    adopted.require(captured and snapshot == engine.fields_sha(fields)
                    and calendar == adopted.pin(bound.store / "checkpoint.json"),
                    "Native capture changed accepted inputs or calendar")
    z_prior = (fields["U"][free] / reduced_D).copy()
    rhs, x_ref = captured["rhs"], captured["x_ref"]
    rhs_absolute = matrix @ z_prior - rhs
    z_ref = z_prior - x_ref
    force = sum((item["force"] for item in bound.cohorts), start=np.zeros_like(fields["D"]))
    r = engine.physics.RATE * DT_S
    off = engine.physics.check_virtual_memory(model, fields)
    offset_load = np.asarray(P.T @ (model["raw_forms"]["S"] @ off)).ravel() / (1. + r)
    installed_force = np.asarray(P.T @ force).ravel()
    S_free = canonical(model["forms"]["S"])
    F_free = model["forms"]["F"]
    q_prior_free = fields["Q"][free] / reduced_D
    hereditary_force = S_free @ q_prior_free / (1. + r)
    lhs_reference = matrix @ z_prior
    rebuilt = lhs_reference - hereditary_force - (F_free + offset_load + installed_force)
    np.testing.assert_allclose(rebuilt, rhs, rtol=2e-10, atol=1e-5)
    oracle_rel = float(np.linalg.norm(matrix @ x_ref - rhs) / max(1., np.linalg.norm(rhs)))
    adopted.require(oracle_rel < 5e-8, "Adopted Cholesky oracle failed its bound")
    asymmetry = matrix - matrix.T
    asymmetry_rel = float(np.max(np.abs(asymmetry.data), initial=0.)
                          / np.max(np.abs(matrix.data), initial=1.))
    adopted.require(asymmetry_rel < 1e-12, "Unqualified symmetry defect")

    factor_binding = adopted.read(bound.factor_refs[str(DT_S)])
    entries = {Path(p["path"]).name: p for p in factor_binding["factors"]}
    factor = loadmat(Path(entries["RESTART_CHOLESKY.mat"]["path"]), squeeze_me=True,
                     variable_names=("L", "p", "d"))
    L, permutation, scaling = factor["L"].tocsc(), factor["p"] - 1, factor["d"]
    min_pivot = float(np.min(L.diagonal()))
    adopted.require(min_pivot > 0 and np.all(scaling > 0) and
                    np.array_equal(np.sort(permutation), np.arange(matrix.shape[0])),
                    "Malformed qualified Cholesky witness")
    scales = scaling[permutation]
    rng = np.random.default_rng(411)
    factor_relative = []
    for i in range(3):
        sample = rng.standard_normal(matrix.shape[0])
        represented = L @ (L.T @ sample)
        x = np.empty_like(sample)
        x[permutation] = scales * sample
        expected = scales * (matrix @ x)[permutation]
        factor_relative.append(float(np.linalg.norm(represented - expected) / np.linalg.norm(expected)))
    adopted.require(max(factor_relative) <= 1e-11, "Congruence action disagrees with Cholesky witness")
    references = {}
    for label, blob in dict(A_NATIVE_CSR=matrix, A_HALF_NATIVE_CSR=half_matrix,
                            P_NATIVE_CSR=P).items():
        path = args.output / f"{label}.npz"
        save_npz(path, blob, compressed=False)
        adopted.require(matrix_digest(load_npz(path)) == matrix_digest(blob), "Sparse export hash changed")
        references[label] = {**adopted.pin(path), "matrix_digest": matrix_digest(blob),
                             "shape": list(blob.shape), "nnz": blob.nnz}
    path = args.output / "ALGB_VECTORS.npz"
    np.savez(path, rhs=rhs, x_ref=x_ref, x_previous=np.zeros_like(rhs), z_prior=z_prior,
             rhs_absolute=rhs_absolute, z_ref=z_ref, free_raw=free, D_raw=fields["D"], D_free=reduced_D,
             interface_free=model["interface"], goals_free=model["goals"], force_static=F_free,
             force_installed=installed_force, force_affine_memory=offset_load,
             force_projected_memory=hereditary_force, q_prior_free=q_prior_free)
    references["ALGB_VECTORS"] = adopted.pin(path)
    return adopted.put(args.output / "ALGB_BINDING.json", dict(
        task="D01", status="SCOPED_PASS", scope="ACTUAL_B23_CONSTRAINED_GLOBAL_MAXWELL_LINEAR_CORRECTION",
        clock_s=origin["clock_s"], dt_s=DT_S, paired_dt_s=DT_S//2, geometry=origin["geometry"],
        research_cursor=origin["research_cursor"], committed_event_count=len(origin["committed_ids"]),
        origin=origin_ref, origin_state=origin["native"]["data"], origin_index=index_ref,
        full_operator_sha256=origin["physical_operator_sha256"], rock_recipe_sha256=bound.recipe_sha256,
        factors=bound.factor_refs, matrix_file=entries["MATRIX.mat"],
        authoritative_factor_file=entries["RESTART_CHOLESKY.mat"],
        authoritative_solver="advance_b02_pre.factor_data / scaled-permuted MATLAB Cholesky, SciPy triangular CPU solves",
        equation="A x = A z_prior - S_free q_prior/(1+r) - F_free - P.T@S_raw@affine_Q/(1+r) - P.T@installed_force",
        A="K_free - r/(1+r)*S_free", rate_per_s=engine.physics.RATE, dtype="float64",
        coordinates="z_prior=U_raw[free]/D_free; u_raw=P z; x is the correction subtracted before local patch correction",
        constraints="actual zero affine displacement lift in P; full-Q affine memory load captured",
        classification="SPD_QUALIFIED_ADOPTED_CHOLESKY_SCOPE",
        spd_evidence={"exact_A_vs_factor_input": True, "positive_L_min_diagonal": min_pivot,
                      "relative_asymmetry_max_entry": asymmetry_rel,
                      "scaled_permuted_congruence_relative_probes": factor_relative,
                      "qualification_not_based_on_symmetry_and_positive_diagonal": True},
        original_algb_relative_residual=oracle_rel, previous_guess_is_zero_correction_about_origin=True,
        rhs_component_reconstruction_max_abs=float(np.max(np.abs(rhs - rebuilt))),
        outputs=references, origin_field_sha256=snapshot,
        accepted_contacts=list(guard["installed_cohorts"]),
        full_substep_guard={k:guard[k] for k in ("equilibrium_relative", "energy_relative", "peak_strain", "trace_m")},
        algebraic_scope_only=True, physical_ownership_admitted=False, calendar_write=False,
        no_post_origin_archive_fields_loaded=True, train_actual_origin_rhs_or_successor=False,
        elapsed_s=time.monotonic()-started, implementation=adopted.pin(Path(__file__))))


def parser(description):
    machine = argparse.ArgumentParser(description=description)
    for path in ("public", "p03", "history", "output"):
        machine.add_argument("--"+path, type=Path, required=True)
    machine.add_argument("--max-wall-s", type=float, default=600.)
    return machine


if __name__ == "__main__":
    print(json.dumps(bind(parser(__doc__).parse_args()), ensure_ascii=True), flush=True)
