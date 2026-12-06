"""Check the actual P11 B25 carrier against independent native surface coordinates."""

from pathlib import Path
import sys

from physical_continue import _REPO, bind_native, digest, parser, read, record


def run(args):
    sys.path[:0] = [str(_REPO / name) for name in ("src", "scripts/amhf_p04", "scripts/amhf_p09", "scripts/amhf_p10")]
    sys.path[:0] = [str(args.history / name) for name in (
        "b24_retained_tet_143798", "b22_b25_mixed_ready", "b21_b24_birth_ready")]
    import numpy as np
    from scipy import sparse
    import run_b25_after_p2 as original
    from read_surface_forecasts import build_supports, checked
    from vkm_world.representations.world0.checkpoint_generation import resolve_generation
    from vkm_world.representations.world0.forecast_runtime import ForecastRuntime

    native = bind_native(args)
    p09 = args.previous / "refine"
    sources = read(p09 / "LOCATOR_PROGRAM.json")["pins"]
    traces = read(p09 / "EXEC_PROGRAM_03.json")["pins"]
    provider = checked(read(p09 / "PATCH_PROGRAM_02.json")["pins"]["frozen_carrier"])
    import bind_late_birth
    if Path(bind_late_birth.__file__).resolve() != provider.resolve():
        raise ValueError("C1 surface node numbering did not use the exact adopted native provider")
    _, host, _, compact, raw, d, *_ = bind_late_birth.frozen_carrier()
    with (np.load(checked(sources["surface"]), allow_pickle=False) as g,
          np.load(checked(traces["trace"]), allow_pickle=False) as t,
          np.load(checked(traces["owned_forms"]), allow_pickle=False) as forms):
        horizon = g["horizon_names"].tolist().index("SURFACE")
        xyz = np.column_stack((g["xy"], g["z"][:, horizon]))
        faces = g["triangles"]
        owners = faces[t["plan_triangles_0"]]
        extra = forms["tail_raw_dof_0"]
        np.testing.assert_array_equal(xyz[owners], t["old_surface_triangle_xyz_m"])
        np.testing.assert_array_equal(extra[:, 2], t["new_vertical_raw_dof"])
        n = len(faces)
        top = host["cells"][n*(horizon-1):n*horizon, 3:]
        np.testing.assert_array_equal(host["xyz"][top], xyz[faces])
        top_nodes = np.full(len(xyz), -1)
        top_nodes[faces.ravel()] = top.ravel()
        np.testing.assert_array_equal(top_nodes[faces], top)
        addresses = compact[(3*top_nodes[:, None]+np.arange(3)).ravel()]
        if np.any(top_nodes < 0) or np.any(addresses < 0):
            raise ValueError("The complete C1 surface could not be bound to the exact native node addresses")
        indices = raw[addresses]
        np.testing.assert_array_equal(indices[2::3], t["old_raw_dof"])

    scope = read(args.b25 / "OWN_B25_QUALIFIED.json")
    level = read(native.checked(scope["levels"][-1]["checkpoint"]))
    projection_proof = read(native.checked(level["projection"]["proof"]))
    before_path = args.resume_from / "accepted"
    old_meta = read(resolve_generation(before_path).admission)
    before = ForecastRuntime(before_path, trajectory_id=old_meta["identity"]["trajectory_id"]).current()
    if before.generation != scope["source_b25_pre_generation"]:
        raise ValueError("The tested B25 projection must descend from the supplied own PRE")
    lifted = original.fixed.b14.reopened(level["projection"]["candidate"])
    prefix, width = len(before.fields["D"]), len(lifted["D"])
    np.testing.assert_array_equal(d[addresses], lifted["D"][indices])

    # Native U is already a displacement. D scales the temporary linear-solve
    # coordinate z=U/D and its work-conjugate loads, never the geometric map.
    host_xyz = sparse.csr_matrix((np.ones(len(indices)), (np.arange(len(indices)), indices)),
                                 shape=(len(indices), width))
    centre_index = 3*owners[:, :, None]+np.arange(3)
    centres = sum(host_xyz[centre_index[:, col].ravel()] for col in range(3))/3
    enrichment = sparse.csr_matrix((np.ones(extra.size), (np.arange(extra.size), extra.ravel())), shape=centres.shape)
    operator = sparse.vstack((host_xyz, centres+enrichment), format="csr")
    original_supports = build_supports(sources["surface"], sources["observation_support"], traces["trace"], prefix)
    lifted_supports = build_supports(sources["surface"], sources["observation_support"], traces["trace"], width)
    if (operator[:, prefix:].nnz or (operator[2::3] != lifted_supports[0].vertical_operator).nnz
            or any(a.trace_digest != b.trace_digest or a.geometry_digest != b.geometry_digest
                   for a, b in zip(original_supports[:2], lifted_supports[:2], strict=True))):
        raise ValueError("The enriched XYZ or PL-12 trace changed through the B25 local representation")

    delta = lifted["U"] - np.pad(before.fields["U"], (0, width-prefix))
    host_goals = np.pad(native.model["raw_goals"], ((0, width-prefix), (0, 0)))
    direct_goals = (host_goals / lifted["D"][:, None]).T @ delta
    np.testing.assert_allclose(direct_goals, projection_proof["goals_change_m"], rtol=0., atol=1e-15)
    first = (host_goals/lifted["D"][:, None])[:, 0]
    z_indices = indices[2::3]
    if not np.all(np.isin(first.nonzero()[0], z_indices)):
        raise ValueError("The protected surface goal goes outside the registered C1 vertical support")
    xyz_increment = (operator @ delta).reshape(-1, 3)
    projected_surface_goal = first[z_indices] @ xyz_increment[:len(z_indices), 2]
    np.testing.assert_allclose(projected_surface_goal, direct_goals[0], rtol=0., atol=1e-15)

    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / "B25_C1_SURFACE_XYZ_OPERATOR.npz"
    sparse.save_npz(path, operator)
    result = dict(status="PASS_OWN_B25_NATIVE_SURFACE_SCALING", own_pre=before.generation,
        own_B25_projection=level["projection"]["proof"], raw_prefix=prefix, raw_width=width,
        native_position_m="XYZ operator directly on stored U in metres", native_solver_coordinate="z=U/D",
        xyz_sha256=digest(path), shape=list(operator.shape), protected_goal_surface_covector_sum=float(first.sum()),
        protected_goal_support_count=int(np.count_nonzero(first)), protected_goal_projection_m=direct_goals.tolist(),
        independent_geometric_surface_goal_projection_m=float(projected_surface_goal),
        projection_component_differences_linf_m=np.max(np.abs(xyz_increment), axis=0).tolist(),
        surface_trace_sha256=lifted_supports[0].trace_digest, PL12_trace_sha256=lifted_supports[1].trace_digest)
    record(args.output / "B25_SURFACE_TRACE_READBACK.json", result)
    print(result, flush=True)
    return result


if __name__ == "__main__":
    import os
    cli = parser()
    cli.add_argument("--b25", type=Path, required=True)
    args = cli.parse_args()
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[variable] = str(args.threads)
    run(args)
