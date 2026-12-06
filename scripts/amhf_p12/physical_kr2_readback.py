"""Read the retained KrII floor strain on the own P11 frontier without a new solve."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_bytes())


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def checked(binding):
    path = Path(binding["path"])
    if sha256(path) != binding["sha256"]:
        raise ValueError(f"Changed readback input {path.name}")
    return path


def run(history, p11, output):
    project = Path(__file__).resolve().parents[2]
    modules = ("final_tail_kr2_five_20261203", "final_retained_frontier_156562", "b20_research_ready",
               "b24_retained_tet_143798", "b22_b25_mixed_ready", "b21_b24_birth_ready", "local_mesh")
    sys.path[:0] = [str(project / "src"), str(history), *(str(history / name) for name in modules)]

    import numpy as np
    import audit_kinematics as known
    import inspect_final_retained_tets as geometry
    from vkm_world.representations.world0.checkpoint_generation import reopen_generation, resolve_generation
    from vkm_world.representations.world0.event_state_io import array_digest
    from vkm_world.representations.world0.forecast_runtime import ForecastRuntime, _load_state

    previous = history / modules[0]
    old_contract = read(previous / "RESUME.json")
    old_kinematic = read(checked(dict(path=previous / "KINEMATICS.json", sha256=old_contract["readbacks"]["KINEMATICS.json"])))
    old_material = read(checked(dict(path=previous / "MATERIAL.json", sha256=old_contract["readbacks"]["MATERIAL.json"])))
    material = old_material["frozen_constitutive_card"]
    card_path = checked(old_kinematic["material_support_sources"]["named_A"])
    card = read(card_path)["body_cards"][4]
    if any(card[key] != material[key] for key in ("body_id", "E_pa", "nu", "rho_kg_m3")):
        raise ValueError("Foreign KrII floor material assignment")
    check = p11 / "final_own_02"
    root = check / "accepted"
    status = read(check / "P11_FINAL_RESUME.json")
    cold = read(check / "NATIVE_COLD_READBACK.json")
    if status["status"] != "HOLD_ORIGINAL_PHYSICS" or not status["accepted_tail"]:
        raise ValueError("The source must contain the admitted P11 continuation and its original HOLD")
    current = resolve_generation(root)
    frontier = ForecastRuntime(root, trajectory_id=read(current.admission)["identity"]["trajectory_id"]).current()
    if (frontier.clock_s, frontier.event_cursor, len(frontier.fields), frontier.generation, sha256(current.payload)) != (
            cold["clock_s"], cold["cursor"], cold["all_fields"], cold["generation"], cold["sha256"]):
        raise ValueError("Foreign own P11 frontier or physical state bytes")

    mesh, _, parent, moments, retained, old_cut, rankine = geometry.load_geometry()
    if array_digest(mesh["T"].data) != old_kinematic["original_native_T_sha256"]:
        raise ValueError("The retained native T trace differs from the original point support")
    trace = mesh["T"].tocsr()
    requested = np.asarray(old_contract["TET_native_1based"], dtype=int) - 1
    target = 156562 - 1
    if target not in requested or not set(requested) <= set(retained) or np.any(mesh["mat"][requested] != 4):
        raise ValueError("Expected the own positive retained KrII floor elements")
    if np.any(mesh["re"][requested]) or np.intersect1d(rankine, requested).size or np.any(old_cut[mesh["orig"][requested]] != 1.):
        raise ValueError("The selected material points do not have the stated elastic law")
    b25 = read(p11 / "b25_own_event_02" / "OWN_B25_QUALIFIED.json")
    signed_b25 = b25["recipe"]["signed_delta"]
    affected = {int(row["prism"]) for row in read(checked(signed_b25))["cells"]}
    if set(parent[requested]) & affected:
        raise ValueError("B25 altered the original signed retained material of the selected elements")

    face_ring = np.flatnonzero(np.count_nonzero(np.isin(mesh["t"], mesh["t"][target]), axis=1) == 3)
    face_ring = np.setdiff1d(np.intersect1d(face_ring, retained), rankine)
    ring = face_ring[(mesh["mat"][face_ring] == 4) & (mesh["re"][face_ring] == 0) &
                     (old_cut[mesh["orig"][face_ring]] == 1.)]
    ring = ring[~np.isin(parent[ring], list(affected))]
    sites = np.union1d(requested, ring)
    nodes = mesh["t"][sites]
    node_rows = (3*nodes[:, :, None] + np.arange(3)).ravel()
    selectors = trace[node_rows]
    xyz = mesh["X"][nodes]
    centre = xyz[:, :1]
    edge = (xyz - centre)[:, 1:]
    shear, bulk = material["shear_Pa"], material["bulk_Pa"]

    def body_metrics(U):
        displacements = (selectors @ U[:trace.shape[1]]).reshape(len(sites), 4, 3)
        rel = displacements - displacements[:, :1]
        fitted = np.linalg.solve(edge, rel[:, 1:]).transpose(0, 2, 1)
        inherited = np.einsum("nki,nkj->nij", rel, mesh["grad"][sites])
        np.testing.assert_allclose(fitted, inherited, rtol=3e-11, atol=3e-14)
        values = []
        for tet, g, ref, basis in zip(sites, fitted, inherited, edge, strict=True):
            eps = known.sym(g)
            dev = eps - np.trace(eps) * np.eye(3) / 3.
            stress = 2.*shear*dev + bulk*np.trace(eps)*np.eye(3)
            deformation = np.eye(3)+g
            determinant = float(np.linalg.det(deformation))
            if determinant <= 0.:
                raise ValueError("The retained physical point has an inverted deformation")
            stretches = np.linalg.svd(deformation, compute_uv=False)
            original = old_kinematic["cells"].get(str(tet+1))
            volume = float(moments[tet].sum()) if tet in moments else float(mesh["V"][tet])
            if volume <= 0.:
                raise ValueError("Nonpositive retained support")
            result = dict(tet_1based=int(tet+1), C1_tet_1based=int(mesh["orig"][tet]+1),
                C1_prism_0based=int(parent[tet]), retained_volume_m3=volume,
                strain=float(np.linalg.norm(eps)), independent_gradient_difference=float(np.linalg.norm(g-ref)),
                principal_linear_stress_Pa=np.linalg.eigvalsh(stress).tolist(),
                J=determinant, Hencky_norm=float(np.linalg.norm(np.log(stretches))),
                Green_Lagrange_norm=float(np.linalg.norm((stretches**2-1.)/2.)),
                distinct_material_from_active_Maxwell=True, local_B01_rankine=False)
            if original:
                np.testing.assert_allclose(volume, original["retained_volume_m3"], rtol=1e-12, atol=0.)
                chord = np.asarray(original["geometry"]["weak_width_reference_chord_xyz_m"])
                result.update(weak_width_m=original["geometry"]["retained_width_along_weak_direction_m"],
                              displacement_difference_on_weak_chord_m=float(np.linalg.norm(g @ chord)),
                              parent_simplex_condition=float(np.linalg.cond(basis)))
            values.append(result)
        return values

    clock_points = []
    for row in status["accepted_tail"]:
        resolved = reopen_generation(root, row["generation"], row["manifest_sha256"])
        fields = frontier.fields if resolved.generation == frontier.generation else _load_state(
            resolved, read(resolved.admission)).fields
        clock_points.append(dict(clock_s=row["clock_s"], generation=row["generation"],
                                 manifest_sha256=row["manifest_sha256"], cells=body_metrics(fields["U"])))
    recorded = [item for item in clock_points[-1]["cells"] if item["tet_1based"] == target+1][0]
    accepted_peak = frontier.admission["original_guards"]["physical_phase_receipts"][-1]["summary"]["peak_strain"]
    np.testing.assert_allclose(recorded["strain"], accepted_peak, rtol=0., atol=3e-13)
    rejected = []
    for path in sorted(check.glob("FINAL_HOLD_*.json")):
        item = read(path)
        for guard in item["guards"]:
            if guard["own_p11_explicit_tet_1based"] != target+1 or guard["peak"] <= old_contract["existing_strain_gate"]:
                raise ValueError("The reported late HOLD also has another cause")
            rejected.append(dict(source=path.name, sha256=sha256(path), strain=guard["peak"],
                                 note="Original immutable P11 trial guard, displacement state not committed"))
    if not rejected:
        raise ValueError("Without the original P11 refused steps this only establishes the admitted frontier")

    result = dict(status="HOLD_LOCAL_MATERIAL_SCOPE", numerical_geometry_defect_identified=False,
        cold_frontier=dict(clock_s=frontier.clock_s, generation=frontier.generation, payload_sha256=cold["sha256"]),
        frozen_guard=old_contract["existing_strain_gate"], material_card_sha256=sha256(card_path),
        source_kinematic_sha256=old_contract["readbacks"]["KINEMATICS.json"],
        source_material_sha256=old_contract["readbacks"]["MATERIAL.json"], signed_b25_sha256=signed_b25["sha256"],
        target=recorded, unchanged_face_neighbors_1based=(ring+1).tolist(), clock_points=clock_points,
        original_rejected_guard_receipts=rejected, requested_final_s=status["requested_s"],
        mechanical_solve_run=False, adopted_state_changed=False,
        applicability="Elastic trial readback. A physical material envelope or a separately scoped owner decision is needed for continuation.")
    output.mkdir(parents=True, exist_ok=False)
    (output / "KRII_READBACK.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(result["status"], frontier.clock_s, recorded, flush=True)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--history", type=Path, required=True)
    cli.add_argument("--p11-physical", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    run(args.history, args.p11_physical, args.output)
