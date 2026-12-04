"""Check frozen coarse basis transfer on the known B24 L2 operator without state fields."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.io import loadmat
import torch

from vkm_world.representations.world0.batched_native_pcg import equilibrate
from learned_coarse import algebraic_supports, assemble_fixed_basis, checked_gram, classical_directions
from train_fixed_coarse import Support, checked, model_for, ref, save_json
from vkm_world.representations.world0.solver_capability import matrix_fingerprint


def document(pin):
    return json.loads(checked(pin).read_bytes())


def original_factor_matrix(pin, expected_digest):
    matrix = loadmat(checked(pin), variable_names=("A",))["A"].tocsr()
    matrix.sum_duplicates()
    matrix.sort_indices()
    if matrix_fingerprint(matrix) != expected_digest:
        raise ValueError("Frozen operator source does not match the assessed exact native matrix")
    return matrix


def cast_scope(bank, layout, front):
    prior_p = sparse.load_npz(checked(bank["pins"]["P_NATIVE_CSR"])).tocsr()
    with np.load(checked(bank["pins"]["ALGB_VECTORS"]), allow_pickle=False) as archive:
        prior_free = archive["free_raw"]
        prior_scale = archive["D_raw"]
    with np.load(checked(layout), allow_pickle=False) as edges:
        current_free = edges["new_free"]
        tail_scale = edges["tail_D"]
    with np.load(checked(front["trace_graph"]), allow_pickle=False) as native:
        verify_free = native["free_raw"]
        verify_scale = native["D"]
        native_vertices = native["vertices_0"]
    old_raw, old_free = prior_p.shape
    added = front["active_tail_dofs"]
    if (added != 741 or tail_scale.shape != (added,) or not np.isfinite(tail_scale).all()
            or np.any(tail_scale <= 0) or not np.array_equal(verify_free, current_free)
            or not np.array_equal(current_free, np.r_[prior_free, np.arange(old_raw, old_raw + added)])
            or not np.array_equal(verify_scale, np.r_[prior_scale, tail_scale])):
        raise ValueError("Actual B24 added state-free physical coordinates differ from the accepted L2 transfer")
    trace = sparse.load_npz(checked(front["front_operator"])).tocsr()
    if trace.shape != (3 * len(native_vertices), old_free + added) or trace[:, old_free:].nnz:
        raise ValueError("New local edge modes changed the inherited front trace")
    if (front["status"] != "PASS_SCOPED_NATIVE_FRONT_AND_CONTACT_PORTS"
            or front["contact_owned_by"] != "B22 installed kernel, original law and open roof guard retained"):
        raise ValueError("B24 contact/front evidence is missing")
    return prior_p, trace, verify_scale, added


def inspect_target(profile, prior, old_size):
    target = original_factor_matrix(profile["native_b24_factor"]["MATRIX.mat"], profile["matrix_digest"])
    original_inputs = document(profile["native_b23_factor"])
    inherited_pin, = [item for item in original_inputs["factors"] if Path(item["path"]).name == "MATRIX.mat"]
    host = original_factor_matrix(inherited_pin, prior["matrix_digest"])
    if (host.shape != (old_size, old_size) or (target[:old_size, :old_size] != host).nnz
            or target.shape != tuple(profile["matrix_shape"])
            or profile["factor_capability"] != "SPD_ADOPTED_CHOLESKY_WITH_EXACT_MATCH"
            or profile["positive_cholesky_pivot_min"] <= 0):
        raise ValueError("Actual B24 operator loses the exact inherited opaque B23 mechanical root")
    return target, inherited_pin


def dual_check(trace, scale):
    rng = np.random.default_rng(5919)
    q = rng.standard_normal((trace.shape[1], 6))
    f = rng.standard_normal((trace.shape[0], 4))
    direction = scale[:, None] * q
    values = trace @ direction
    work = f.T @ values
    dual = (scale[:, None] * (trace.T @ f)).T @ q
    angle = np.pi / 6
    frame = np.array([[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]])
    rotated_value = np.einsum("ab,ibj->iaj", frame, values.reshape(-1, 3, 6)).reshape(values.shape)
    rotated_force = np.einsum("ab,ibj->iaj", frame, f.reshape(-1, 3, 4)).reshape(f.shape)
    rotated_work = rotated_force.T @ rotated_value
    scale_work = np.linalg.norm(work, ord=np.inf)
    defect = float(np.linalg.norm(work - dual, ord=np.inf) / scale_work)
    rotated = float(np.linalg.norm(work - rotated_work, ord=np.inf) / scale_work)
    if max(defect, rotated) > 5e-12:
        raise ValueError("B24 exact trace failed its conditioned mechanical work")
    return dict(relative_work_defect=defect, relative_rotated_work_defect=rotated,
                checked_physical_triplets=trace.shape[0] // 3)


@torch.no_grad()
def infer(model, operator, trace, row_scale, target_rows, *, basis_output=None, label=None):
    basis_started = perf_counter()
    blocks = []
    classical = []
    groups = algebraic_supports(operator, target_rows)
    for indices in groups:
        matrix = operator[indices][:, indices]
        anchors = classical_directions(matrix, model.rank)
        graph, anchor = Support(matrix, indices, np.zeros((len(indices), 3)), anchors).tensors("cpu")
        blocks.append((indices, model(graph, anchor).double().numpy()))
        classical.append((indices, anchors))
    evidence = {}
    for kind, values in (("LEARNED", blocks), ("CLASSICAL", classical)):
        basis = assemble_fixed_basis(values, operator.shape[0])
        gram = checked_gram(operator, basis)
        port_values = (trace @ sparse.diags(row_scale) @ basis).toarray()
        evidence[kind] = dict(
            rank=basis.shape[1], nnz=basis.nnz, gram_condition=gram.condition,
            gram_relative_defect=gram.factor_residual,
            physical_front_trace_rank=int(np.linalg.matrix_rank(port_values)))
        if basis_output is not None:
            if not label:
                raise ValueError("An exact operator label is required to save a basis")
            path = basis_output / f"{label}_{kind}_Z.npz"
            if path.exists():
                raise FileExistsError(path)
            sparse.save_npz(path, basis)
            evidence[kind]["basis"] = ref(path)
    return dict(results=evidence, setup_interim_s=perf_counter()-basis_started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--program", type=Path, required=True)
    parser.add_argument("--program-sha", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    program = document(dict(path=str(args.program), sha256=args.program_sha))
    if (program["scope"] != "B24_KNOWN_GEOMETRY_CONDITIONAL_NUMERIC_TRANSPORT"
            or program["allowed_data_role"] != "EVALUATION_ONLY"):
        raise ValueError("Frozen candidate transport must stay separate from origin development")
    recipe = document(program["training_recipe"])
    post = document(program["b24_profile"])
    pre = document(program["b23_profile"])
    bank = document(program["b23_bank"])
    front = document(program["front_receipt"])
    if (post["case"] != "B24" or pre["case"] != "B23" or post["status"] != "SCOPED_PASS" or pre["status"] != "SCOPED_PASS"):
        raise ValueError("A2 exact native R0 evidence is required for both sides")
    model_path = checked(program["frozen_model"])
    weights = torch.load(model_path, weights_only=True, map_location="cpu")
    if weights["recipe_sha256"] != program["training_recipe"]["sha256"]:
        raise ValueError("Conditional transport must read the already frozen original weights")
    torch.set_num_threads(4)
    network = model_for(recipe, "cpu")
    network.load_state_dict(weights["state"])
    network.eval()
    p, trace, native_scale, tail_size = cast_scope(bank, program["l2_layout"], front)
    records = []
    for dt in program["durations_s"]:
        rec = post["profile"][str(dt)]
        original, inherited_pin = inspect_target(rec, pre["profile"][str(dt)], p.shape[1])
        working, scale, defect = equilibrate(original)
        if (working != working.T).nnz:
            raise ValueError("B24 fixed Galerkin representation requires the same exact congruence procedure")
        result = infer(network, working, trace, 1.0 / scale, recipe["target_block_rows"])
        records.append(dict(dt_s=dt, matrix_digest=rec["matrix_digest"], size=working.shape[0],
                            inherited_operator=inherited_pin, roundoff_symmetry_defect=defect,
                            port=dual_check(trace, 1.0 / scale), **result))
    save_json(args.output, dict(task="G59", status="SCOPED_PASS",
                               scope="B24_FROZEN_BASIS_ON_EXACT_L2_ALGEBRAIC_CARRIER_ONLY",
                               inputs=ref(args.program), source=ref(Path(__file__)),
                               physical_old_dofs=p.shape[1], new_dofs=tail_size, physical_raw_size=len(native_scale),
                               basis_trained_on_target=False, archive_native_state_opened=False,
                               calibration_or_field_scoring_run=False, actual_B24_learned_step_committed=False,
                               results=records))


if __name__ == "__main__":
    main()
