"""Export immutable, group-aware full-domain teachers from retained P12 physical intervals."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import numpy as np
from scipy import linalg, sparse
from scipy.io import loadmat

from scripts.amhf_p12 import native_bank as bank
from scripts.amhf_p12.native_material_context import build_material_context
from vkm_world.representations.world0.solver_capability import CholeskyBinding, matrix_fingerprint


TEACHER_TOLERANCE = 1e-8
FORCE_AMPLITUDES_N = (1e3, 1e4, 1e5, 1e6)
MAX_RHS_BATCH = 12


def typed_force_patterns(kinematics, coordinates, interface_nodes, seed, *, variants=16):
    """Manufacture forces on physical nodal rows and restrict their signed effort."""
    xyz = np.asarray(coordinates)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 2 or len(xyz) * 3 != kinematics.lift.shape[0]:
        raise ValueError("Physical force geometry and trace row codec disagree")
    interface_nodes = np.asarray(interface_nodes, dtype=np.int64)
    if not len(interface_nodes) or np.any(interface_nodes < 0) or np.any(interface_nodes >= len(xyz)):
        raise ValueError("Need admitted interface geometry for patch loads")
    rng = np.random.default_rng(seed)
    box = np.maximum(np.ptp(xyz, axis=0), 1.)
    unit_xyz = (xyz - np.min(xyz, axis=0)) / box
    dist = lambda location: np.sum((unit_xyz - location)**2, axis=1)
    upper = unit_xyz[:, 2] >= np.quantile(unit_xyz[:, 2], .75)
    upper_xyz = unit_xyz[upper]
    interface = np.isin(np.arange(len(xyz)), interface_nodes)
    for variant in range(variants):
        scale = rng.uniform(.04, .20)
        p, q = unit_xyz[rng.choice(len(xyz), size=2, replace=False)]
        close = np.exp(-dist(p) / scale**2)
        distant = np.exp(-dist(q) / scale**2)
        patch = unit_xyz[interface_nodes[rng.integers(len(interface_nodes))]]
        surface = upper_xyz[rng.integers(len(upper_xyz))]
        flow = unit_xyz @ rng.normal(size=3)
        phase = rng.uniform(-np.pi, np.pi)
        low = np.sin(flow * rng.uniform(2., 12.) + phase)
        potential = (
            ("local_nodal", close), ("long_wave", low),
            ("local_dipole", close / np.linalg.norm(close) - distant / np.linalg.norm(distant)),
            ("high_frequency", np.sin(flow * rng.uniform(35., 125.) + phase)),
            ("interface_patch", np.exp(-dist(patch) / scale**2) * interface),
            ("upper_band", np.exp(-dist(surface) / scale**2) * upper),
        )
        for label, scalar in potential:
            length = np.linalg.norm(scalar)
            if not np.isfinite(length) or length <= 1e-14:
                raise ValueError("A physical force patch is empty or numerically unresolved")
            for axis in range(3):
                amplitudes = np.zeros((len(xyz), 3), dtype=np.float64)
                magnitude = 10. ** rng.uniform(3., 6.)
                amplitudes[:, axis] = scalar * (magnitude / length)
                load = kinematics.pull(amplitudes)
                if not np.any(load):
                    raise ValueError("An intended physical force has no work-admissible support")
                yield load, dict(kind=label, physical_axis=axis, nominal_force_l2_N=magnitude,
                                  source_space="physical_nodal", variant=variant)


def typed_spectral_teachers(matrix, diagonal_scale, force_trials, goals, opaque, seed):
    """Ritz modes of the equilibrated tangent restricted to mixed supported trials."""
    rng = np.random.default_rng(seed)
    trial_list = [diagonal_scale * row for row in force_trials]
    trial_list.extend(diagonal_scale * row for row in goals)
    if np.any(opaque):
        # Abstract algebraic probes carry no inferred physical direction.
        for _ in range(4):
            probe = np.zeros(len(opaque))
            probe[opaque] = rng.choice((-1., 1.), size=np.count_nonzero(opaque))
            trial_list.append(probe)
    trials = np.column_stack(trial_list)
    trials /= np.maximum(np.linalg.norm(trials, axis=0), np.finfo(float).tiny)
    basis, r, _ = linalg.qr(trials, mode="economic", pivoting=True)
    diagonal = np.abs(np.diag(r))
    rank = int(np.count_nonzero(diagonal > diagonal[0] * 1e-10))
    if rank < 24:
        raise ValueError("The typed Ritz trial space has fewer than 24 independent directions")
    basis = basis[:, :rank]
    scale_basis = diagonal_scale[:, None] * basis
    image = matrix @ scale_basis
    gram = scale_basis.T @ image
    eigenvalues, eigenvectors = linalg.eigh((gram + gram.T) * 0.5)
    if not np.isfinite(eigenvalues).all() or eigenvalues[0] <= 0.:
        raise ValueError("The native restricted Ritz form failed SPD")
    pick = np.r_[np.arange(12), np.arange(rank - 12, rank)]
    values, vectors = eigenvalues[pick], eigenvectors[:, pick]
    defect = diagonal_scale[:, None] * (image @ vectors) - (basis @ vectors) * values
    return (scale_basis @ vectors).T, dict(
        trial_rank=rank, low_high_counts=[12, 12], ritz_values=values.tolist(),
        full_equilibrated_absolute_ritz_defect=np.linalg.norm(defect, axis=0).tolist(),
    )


def load_predecessor(parent, family):
    """Reuse an immutable receipt adjacent to the existing retained training lineage."""
    original = next(row for row in parent["families"] if row["family"] == "B18")
    calendar = bank.checked(original["state_receipt"]).parent
    receipt = bank.pin(calendar / f"B{int(family[1:]) + 1:02d}_PRE_RESUME.json")
    pre = bank.read(bank.checked(receipt))
    return dict(family=family, state_receipt=receipt, state=pre["state"], clock_s=pre["clock_s"])


def load_tangent(factors):
    original = loadmat(bank.checked(factors["MATRIX.mat"]), variable_names=("A", "goals", "ix"))
    matrix = original["A"].tocsr()
    matrix.sum_duplicates()
    matrix.sort_indices()
    interface = original["ix"].ravel() - 1
    if (matrix.dtype != np.float64 or matrix.shape[0] != matrix.shape[1]
            or not np.isfinite(matrix.data).all() or np.any(matrix.diagonal() <= 0.)
            or len(interface) < 2 or np.any(interface < 0) or np.any(interface >= matrix.shape[0])):
        raise ValueError("Archived tangent has invalid constrained coordinates")
    goals = original["goals"].T.copy()
    return matrix, goals, interface


def spectral_teachers(matrix, xyz, raw, diagonal_scale):
    """Ritz modes in a smooth native trial space with equilibration by the A diagonal."""
    extent = np.maximum(np.ptp(xyz, axis=0), 1.)
    coordinates = (xyz - np.min(xyz, axis=0)) / extent
    direction_fields = np.column_stack((np.ones(len(raw)), coordinates, np.sin(np.pi * coordinates)))
    axes = raw % 3
    trials = np.column_stack([direction_fields * (axes == axis)[:, None] for axis in range(3)])
    basis, r = np.linalg.qr(trials)
    if np.min(np.abs(np.diag(r))) <= 1e-12 * np.max(np.abs(np.diag(r))):
        raise ValueError("Dependent smooth trial space for the retained Ritz basis")
    scaled_basis = diagonal_scale[:, None] * basis
    image = matrix @ scaled_basis
    gram = scaled_basis.T @ image
    gram = (gram + gram.T) * 0.5
    values, modes = linalg.eigh(gram, subset_by_index=(0, 5))
    if not np.isfinite(values).all() or np.min(values) <= 0.:
        raise ValueError("Smooth projected tangent is not SPD")
    coordinate_modes = basis @ modes
    targets = (scaled_basis @ modes).T
    # Report the global Ritz residual explicitly. These are projected low-energy modes.
    defects = np.linalg.norm(diagonal_scale[:, None] * (image @ modes) - coordinate_modes * values, axis=0)
    return targets, dict(ritz_values=values.tolist(), full_equilibrated_absolute_ritz_defect=defects.tolist())


def write_array(output, stem, key, array):
    path = output / f"{stem}_{key}.npy"
    np.save(path, np.ascontiguousarray(array, dtype=np.float64), allow_pickle=False)
    return {"name": path.name, "sha256": bank.sha(path), "shape": list(array.shape)}


def solve_bounded(matrix, factor, loads):
    solutions = np.empty_like(loads)
    errors = np.empty(len(loads))
    for start in range(0, len(loads), MAX_RHS_BATCH):
        sl = slice(start, start + MAX_RHS_BATCH)
        solutions[sl], errors[sl] = bank.qualified_teacher(matrix, factor, loads[sl], TEACHER_TOLERANCE)
    return solutions, errors


def examples(output, source, prepared, merged_source, merged_interval, dt_s, geometry, motion_tasks, seed,
             *, typed=False, force_variants=16):
    family = source["family"]
    stem = f"{family}_{dt_s}"
    began = perf_counter()
    _, _, state, ledger, _, context = prepared
    factors = ledger["factors"][str(dt_s)]
    matrix, goals, interface = load_tangent(factors)
    matrix_digest = bank.native_operator_digest(matrix)
    matrix_file = output / f"{stem}_matrix.npz"
    sparse.save_npz(matrix_file, matrix, compressed=False)
    matrix_ref = dict(bank.pin(matrix_file), shape=list(matrix.shape), nnz=matrix.nnz, matrix_digest=matrix_digest)
    operator = dict(source=factors, matrix=matrix_ref)
    record = dict(source, matrix=matrix_ref, dt_s=dt_s, group=bank.FAMILY_GROUP[family], split="train",
                  seed=seed, original_tasks=motion_tasks)
    factor, pivot, defects = bank.factor_witness(matrix, operator)
    raw, scale = context["active"], context["D"]
    coords, known_coords = bank.carrier_xyz(geometry[0], raw, geometry[1], matrix)
    with np.load(bank.checked(source["state"]), allow_pickle=False) as fields:
        np.testing.assert_array_equal(fields["field_D"], scale)
        u, q = fields["field_U"][raw], fields["field_Q"][raw]
    material, material_proof = build_material_context(record, operator, family, matrix, raw, scale[raw], dt_s,
                                                     retained_context=context, geometry=geometry[2])
    predictors, pu, pq, sources, _ = bank.admitted_predictors(
        record, operator, matrix, raw, scale[raw], dt_s, prepared_interval=prepared, sample_limit=None)
    merged_material_proof = None
    if merged_interval is not None:
        merged_factors = merged_interval[3]["factors"][str(dt_s)]
        merged_operator = dict(source=merged_factors, matrix=matrix_ref)
        merged_record = dict(merged_source, matrix=matrix_ref, dt_s=dt_s)
        merged_material, merged_material_proof = build_material_context(
            merged_record, merged_operator, merged_record["family"], matrix, raw, scale[raw], dt_s,
            retained_context=merged_interval[5], geometry=geometry[2])
        for key in ("history_active", "history_known", "maxwell_rate_s"):
            np.testing.assert_array_equal(material[key], merged_material[key])
        shear = material["shear_modulus_pa"]
        merged_shear = merged_material["shear_modulus_pa"]
        shear[shear != merged_shear] = np.nan
        extra = bank.admitted_predictors(merged_record, merged_operator, matrix, raw, scale[raw], dt_s,
                                        prepared_interval=merged_interval, sample_limit=None)
        predictors = np.concatenate((predictors, extra[0]))
        pu = np.concatenate((pu, extra[1]))
        pq = np.concatenate((pq, extra[2]))
        sources.extend(extra[3])
    kinematics = None
    if typed:
        kinematics = bank.NativeKinematics.bind(geometry[0], raw, scale[raw], len(geometry[1]))
        generator = typed_force_patterns(kinematics, geometry[1], context["mesh"][4], seed + 607,
                                         variants=force_variants)
    else:
        generator = bank.legacy_force_patterns(coords, raw, scale[raw], known_coords,
                                               FORCE_AMPLITUDES_N, seed + 607)
    forces, force_metadata = zip(*generator, strict=True)
    loads = np.concatenate((predictors, forces))
    solved, errors = solve_bounded(matrix, factor, loads)
    usable = np.isfinite(errors) & (errors <= TEACHER_TOLERANCE)
    if not np.all(usable[:len(predictors)]) or not np.any(usable[len(predictors):]):
        raise ValueError("The original physical predictor teacher residual exceeds its contract")

    diagonal_scale = 1. / np.sqrt(matrix.diagonal())
    if typed:
        hop = max(len(forces) // 54, 1)
        modes, spectrum = typed_spectral_teachers(matrix, diagonal_scale, forces[::hop], goals,
                                                 kinematics.kind == "algebraic_untraced", seed + 808)
    else:
        modes, spectrum = spectral_teachers(matrix, coords, raw, diagonal_scale)
    mode_rhs = (matrix @ modes.T).T
    checked_modes, mode_errors = solve_bounded(matrix, factor, mode_rhs)
    if not np.isfinite(mode_errors).all() or np.max(mode_errors) > TEACHER_TOLERANCE:
        raise ValueError("The accepted factor does not read back the manufactured Ritz loads")
    relative_mode_error = np.linalg.norm(checked_modes - modes, axis=1) / np.linalg.norm(modes, axis=1)

    protected_rows = np.unique(interface[[0, -1]])
    protected = np.zeros((len(raw), len(protected_rows)))
    protected[protected_rows, np.arange(len(protected_rows))] = 1.
    payload = output / f"{stem}.npz"
    static = {} if kinematics is None else dict(trace_axis=kinematics.axis, trace_kind=kinematics.kind)
    np.savez(payload, xyz=coords, exact_xyz=known_coords, raw=raw, U=u, Q=q, D=scale[raw], goals=goals,
             protected=protected, rhs=np.empty((0, len(raw))), reference=np.empty((0, len(raw))), **material, **static)
    additional_rhs = np.concatenate((loads[usable], mode_rhs))
    additional_solution = np.concatenate((solved[usable], modes))
    values = dict(additional_rhs=additional_rhs, additional_solution=additional_solution, predictor_u=pu, predictor_q=pq)
    arrays = {name: write_array(output, stem, name, value) for name, value in values.items()}
    proof = output / f"{stem}_EVIDENCE.json"
    put_force_errors = [dict(meta, accepted=bool(use), original_rhs_relative=float(err))
                        for meta, use, err in zip(force_metadata, usable[len(predictors):],
                                                  errors[len(predictors):], strict=True)]
    typed_proof = {}
    if kinematics is not None:
        signed = sparse.csr_matrix(kinematics.lift)
        path = output / f"{stem}_kinematics.npz"
        sparse.save_npz(path, signed, compressed=True)
        typed_proof.update(physical_nodal_kinematics=dict(
            map=bank.pin(path), equation="u_phys = L q, b_q = L.T f_phys; L = T[:, free] diag(D[free])",
            virtual_work_scaled_defect=kinematics.work_witness(seed), source=geometry[2],
            signed_unit_nodal=int(np.sum(kinematics.kind == "signed_unit_nodal")),
            mapped_shape=int(np.sum(kinematics.kind == "mapped_shape")),
            untraced_algebraic=int(np.sum(kinematics.kind == "algebraic_untraced")),
            legacy_axis_mismatch=int(np.sum((kinematics.axis >= 0) & (kinematics.axis != raw % 3))),
        ), serialized_early_ledger=context["interval_program"].get("ledger_source"))
    bank.put(proof, dict(
        matrix=matrix_ref, historical_factor=factors, original_rhs_residual_limit=TEACHER_TOLERANCE,
        predictor_equation="F_total + S Q_n/(D(1+rate*dt)) - A U_n/D (rock predictor, before interface corrector)",
        predictor_rows=[dict(row, teacher_relative_residual=float(err))
                        for row, err in zip(sources, errors[:len(predictors)], strict=True)],
        force_rows=put_force_errors, material=material_proof, merged_material=merged_material_proof,
        spectrum=dict(spectrum, factor_original_rhs_relative=mode_errors.tolist(),
                      factor_motion_readback_relative=relative_mode_error.tolist()), elapsed_s=perf_counter() - began,
        **typed_proof,
    ))
    cholesky = CholeskyBinding(matrix_fingerprint(matrix), factors["RESTART_CHOLESKY.mat"]["sha256"],
                               source["state_receipt"]["sha256"], bank.sha(proof), dt_s, matrix.shape,
                               pivot, max(defects), 1e-11)
    record.update(tasks=motion_tasks + len(additional_rhs), spectral_tasks=len(modes), cholesky=asdict(cholesky),
                  payload=dict(name=payload.name, sha256=bank.sha(payload)), array_shards=arrays,
                  evidence=dict(name=proof.name, sha256=bank.sha(proof)),
                  predictor_state_sha256=sorted({row["native_state"]["sha256"] for row in sources}),
                  teacher_summary=dict(compatible=motion_tasks, accepted_predictor=len(predictors),
                                       prescribed_force=int(usable[len(predictors):].sum()), spectral_motion=len(modes),
                                       rejected_force=int((~usable[len(predictors):]).sum()),
                                       max_original_rhs_relative=float(max(np.max(errors[usable]), np.max(mode_errors)))))
    if typed:
        nparents = len(additional_rhs)
        record.update(parent_tasks=nparents, tasks=nparents * (len(bank.SOLVER_STAGES) + 1),
                      solver_stages=bank.SOLVER_STAGES)
    if merged_source:
        record["related_physical_state"] = merged_source
    print(f"{stem}: {record['teacher_summary']}", flush=True)
    return record


def expand(baseline, output, *, typed=False, force_variants=16, early=True):
    baseline, output = baseline.resolve(), output.resolve()
    parent = bank.read(baseline)
    bank.validate_split(parent)
    document = bank.read(bank.checked(parent["source_program"]))
    geometry_ref = document["geometry"]
    trace, coords, _ = bank.native_mesh(geometry_ref)
    geometry = trace, coords, geometry_ref
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for row in parent["families"]:
        if row["split"] == "train":
            continue
        records.append(row)
        keys = ["evidence", "payload"]
        if row.get("correction"):
            keys.append("correction")
        for key in keys:
            ref = row[key]
            source = bank.checked({"path": baseline.parent / ref["name"], "sha256": ref["sha256"]})
            copyfile(source, output / source.name)

    prior = {}
    for name, reference_dt in (("B18", 3944700), ("B19", 1972350)):
        matching = [row for row in parent["families"] if row["family"] == name]
        prior[name] = next((row for row in matching if row["dt_s"] == reference_dt), matching[0])
    if typed and early:
        for name in ("B06", "B07"):
            source = load_predecessor(parent, name)
            prepared = bank.admitted_interval(source)
            for dt_s in sorted(map(int, prepared[3]["factors"]), reverse=True):
                records.append(examples(output, source, prepared, None, None, dt_s, geometry,
                                        0, 33000 + dt_s + int(name[1:]), typed=True,
                                        force_variants=force_variants))
            del prepared
    earlier = {family: load_predecessor(parent, family) for family in ("B16", "B17")}
    b16, b17 = (bank.admitted_interval(earlier[family]) for family in ("B16", "B17"))
    family = earlier["B16"]
    for dt_s in sorted(map(int, b16[3]["factors"]), reverse=True):
        # The two intervals share exact A; their different retained cohorts are supplied as distinct physical RHS.
        standard_step = dt_s in (3944700, 1972350)
        count = 0 if typed else 3072 if standard_step else 1024
        records.append(examples(output, family, b16, earlier["B17"], b17, dt_s, geometry, count, 18700 + dt_s,
                                typed=typed, force_variants=force_variants))
    del b16, b17
    for family, row in prior.items():
        prepared = bank.admitted_interval(row)
        for dt_s in sorted(map(int, prepared[3]["factors"]), reverse=True):
            original = dt_s == ({"B18": 3944700, "B19": 1972350}[family])
            count = 0 if typed else 4096 if original else 1024
            records.append(examples(output, dict(family=family, state=row["state"], clock_s=row["clock_s"],
                                                state_receipt=row["state_receipt"]),
                                    prepared, None, None, dt_s, geometry, count,
                                    row["seed"] if original else row["seed"] + dt_s,
                                    typed=typed, force_variants=force_variants))
        del prepared

    training = [row for row in records if row["split"] == "train"]
    manifest = dict(schema=bank.TYPED_SCHEMA if typed else bank.STREAMING_SCHEMA, status="SCOPED_PASS", cutoff_s=bank.CUTOFF,
                    policy=parent["policy"], previous_bank=bank.pin(baseline), families=records,
                    source_program=parent["source_program"], builder=bank.pin(__file__), native_bank=bank.pin(bank.__file__),
                    operator_variants=len({row["matrix"]["matrix_digest"] for row in training}),
                    training_parent_groups=sorted({row["group"] for row in training}),
                    total_train_tasks=sum(row["tasks"] for row in training), original_carrier_not_modified=True,
                    no_field_targets=True, storage="FP64 mmap immutable teacher shards; procedural motion tasks",
                    limits="B16/B17 share four A but have distinct fill loads; B18/B19 share near-identical springs "
                           "at matched dt, remain in one lineage. No new development or independent groups.")
    if typed:
        nparents = sum(row["parent_tasks"] for row in training)
        manifest.update(parent_tasks=nparents, derived_recipes=manifest["total_train_tasks"] - nparents,
                        unique_physical_parent_states=len({pin for row in training for pin in row["predictor_state_sha256"]}),
                        generated_model_presentations=0, solver_stages=bank.SOLVER_STAGES,
                        storage="FP64 mmap immutable parent teachers; shared derivative recipes without duplicate vectors",
                        scope="Admitted pre-origin native states and manufactured signed forces. Numerical scenarios only.",
                        sealed_policy="B08 dev; B20 used independent numerical regression; B23 excluded.")
    bank.validate_split(manifest)
    bank.put(output / "BANK.json", manifest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("baseline", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--typed", action="store_true", help="Build V3 signed physical rows and derivative recipes.")
    cli.add_argument("--r1", action="store_true", help="Build signed R1 streaming shards with strict FP64 admission.")
    cli.add_argument("--force-variants", type=int, default=16)
    cli.add_argument("--skip-early", action="store_true", help="Run V3 for B16–B19 when qualifying this subset.")
    cli.add_argument("--admission", type=Path)
    cli.add_argument("--readback", type=Path)
    cli.add_argument("--recovery", type=Path)
    cli.add_argument("--operator", action="append", metavar="FAMILY:DT")
    cli.add_argument("--rhs-batch", type=int, default=8)
    cli.add_argument("--seed", type=int, default=28160)
    cli.add_argument("--stage-plan", type=Path)
    cli.add_argument("--stage-checkpoint", type=Path)
    cli.add_argument("--stage-stride", type=int, default=1)
    cli.add_argument("--goal-origin", type=Path)
    cli.add_argument("--merge-worker", type=Path, action="append", metavar="OUTPUT_DIRECTORY")
    cli.add_argument("--merge-stage-worker", type=Path, action="append", metavar="OUTPUT_DIRECTORY")
    cli.add_argument("--archive-bank", type=Path, action="append")
    cli.add_argument("--archive-worker", type=Path, metavar="BOUND_WORKER_DIRECTORY")
    cli.add_argument("--classical-worker", type=Path, metavar="BOUND_R1_SNAPSHOT")
    cli.add_argument("--classical-metadata-only", action="store_true", help="Qualify stages without writing new iterate vectors.")
    cli.add_argument("--archive-variants", type=int, default=0, choices=range(65), metavar="0..64")
    cli.add_argument("--arithmetic-diagnostics", type=Path)
    cli.add_argument("--complete-classical", choices=("protected", "all"))
    cli.add_argument("--live-workers", action="store_true", help="Use only operator receipts already committed by workers.")
    cli.add_argument("--hard-job", type=Path, action="append", nargs=2, metavar=("CORE_SNAPSHOT", "HARD_DIRECTORY"))
    cli.add_argument("--finish", action="store_true", help="Finalize the assembled bank after all appends.")
    args = cli.parse_args()
    operators = []
    for value in args.operator or ():
        family, separator, dt = value.partition(":")
        if not separator or not dt.isdecimal():
            cli.error("--operator requires FAMILY:DT with Δt in seconds")
        operators.append((family, int(dt)))
    if args.classical_worker:
        if args.complete_classical is None or args.merge_worker or args.archive_worker:
            cli.error("--classical-worker takes a pinned R1 view and --complete-classical")
        from scripts.amhf_p12.hp_campaign import classical_worker

        classical_worker(args.baseline, args.output, args.classical_worker, complete=args.complete_classical,
                         operators=operators or None, cache_pcg48=not args.classical_metadata_only)
    elif args.archive_worker:
        if len(args.archive_bank or ()) != 1 or args.merge_worker:
            cli.error("--archive-worker requires an archive source bank and an existing campaign binding")
        from scripts.amhf_p12.hp_campaign import archive_worker

        archive_worker(args.baseline, args.output, args.archive_worker, args.archive_bank[0],
                       expansion=args.archive_variants, operators=operators or None)
    elif args.merge_worker:
        from scripts.amhf_p12.hp_campaign import assemble_r1

        assemble_r1(args.baseline, args.output, args.merge_worker, archives=args.archive_bank or (),
                    arithmetic=args.arithmetic_diagnostics, classical=args.complete_classical, finish=args.finish,
                    live_workers=args.live_workers, hard_jobs=args.hard_job or (),
                    stage_workers=args.merge_stage_worker or ())
    elif args.r1:
        if args.typed or args.skip_early or args.admission is None or args.readback is None:
            cli.error("--r1 requires --admission and --readback and selects exact TRAIN operators")
        from scripts.amhf_p12.hp_campaign import build_r1

        build_r1(args.baseline, args.output, admission=args.admission, readback=args.readback,
                 recovery=args.recovery, operators=operators or None, variants=args.force_variants,
                 batch_size=args.rhs_batch, seed=args.seed, stage_plan=args.stage_plan,
                 stage_checkpoint=args.stage_checkpoint, stage_stride=args.stage_stride, goal_origin=args.goal_origin)
    else:
        if args.force_variants < 4:
            cli.error("--force-variants must be at least 4")
        expand(args.baseline, args.output, typed=args.typed, force_variants=args.force_variants,
               early=not args.skip_early)
