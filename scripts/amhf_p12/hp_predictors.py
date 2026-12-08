"""Read-only causal predictor inputs from qualified pre-origin archive intervals."""

from __future__ import annotations

import importlib
from pathlib import Path
import sys

import numpy as np

from scripts.amhf_p12 import native_bank as bank
from scripts.amhf_p12.expand_native_bank import load_predecessor
from scripts.amhf_p12.hp_extra_archive import EXTRA_ARCHIVE_GROUPS, load_extra_archive_interval


ARCHIVE_GROUPS = {
    **EXTRA_ARCHIVE_GROUPS,
    "B12": "B12_RETAINED",
    "B13": "B13_B14_RETAINED",
    "B14": "B13_B14_RETAINED",
    "B15": "B16_B17_RETAINED",
}


def _archived_factor_sets(ledger, steps, next_event, calendar):
    source = ledger.get("factors", ledger.get("factor_pins"))
    durations = {row["clock_s"] - row["parent_clock_s"] for row in steps}
    if not durations or min(durations) <= 0:
        raise ValueError("Archived interval has no positive qualified timesteps")
    if set(source) == {"FULL", "HALF"}:
        if len(durations) != 1 or next(iter(durations)) % 2:
            raise ValueError("Named full and half factors require an exact uniform archived timestep")
        dt, = durations
        source = {str(dt): source["FULL"], str(dt // 2): source["HALF"]}
    if ({int(dt) for dt in source} != durations | {dt // 2 for dt in durations}
            or any(dt % 2 for dt in durations) or len(source) < 2):
        raise ValueError("The archived factor ledger does not close on accepted full/half parent clocks")
    required = {"MATRIX.mat", "COMPLIANCE.mat", "RESTART_CHOLESKY.mat"}
    for refs in source.values():
        if refs.keys() != required:
            raise ValueError(f"{next_event} has an incomplete original tangent or factor")
        if any(not bank.checked(ref).is_relative_to(calendar) for ref in refs.values()):
            raise ValueError("An archived predictor factor is outside the trained research calendar")
    return source


def _context_for(module, calendar, family, end, fields, ledger):
    recipe = ledger[f"post_{family}_operator"]
    bank.checked(recipe)
    if family in {"B12", "B13"}:
        host, base, _, _, _, _, restored_recipe, *_ = module.details(family, calendar)
        if restored_recipe != recipe:
            raise ValueError("Reconstructed rock recipe differs from the accepted interval")
        context = dict(K=host["K"], S=host["S"], D=host["D"], active=host["active"],
                       F_total=host["F"], mesh=base["mesh"], installed_cohort_bindings={})
    else:
        loader = module.load_b14_host if family == "B14" else module.load_b15_host
        context = loader(calendar, fields, end)
        bindings = ledger[f"{family}_host_bindings"]
        if context["bindings"] != bindings or bindings[f"post_{family}_operator"] != recipe:
            raise ValueError("The archived fill, active supports, or rock recipe changed")
        context.update(Madd_total=context["Madd"], installed_cohort_bindings=bindings)
    np.testing.assert_array_equal(context["D"], fields["D"])
    np.testing.assert_array_equal(context["active"], np.flatnonzero(fields["active_global"]))
    return dict(context, post_cut_operator=recipe)


def load_archive_interval(v3_manifest, family):
    """Reuse the accepted historical program; never advance the archive state.

    The return shape is shared with native_bank.admitted_interval. Downstream
    native_bank.admitted_predictors independently binds the FP64 tangent and
    replays only the original rock predictor equation with archived causal U/Q.
    """
    if family not in ARCHIVE_GROUPS:
        raise ValueError("Unregistered archive family or protected control")
    if family in EXTRA_ARCHIVE_GROUPS:
        return load_extra_archive_interval(v3_manifest, family)
    source = load_predecessor(v3_manifest, family)
    source = dict(source, split="train", group=ARCHIVE_GROUPS[family],
                  physical_lineage="research_calendar_01")
    pin = source["state_receipt"]
    state_receipt = bank.checked(pin)
    calendar = state_receipt.parent
    if calendar.name != source["physical_lineage"]:
        raise ValueError("The archive carrier is outside the pinned research lineage")
    pre = bank.read(state_receipt)
    cursor = int(family[1:])
    if (pre["status"] != "READY_AT_PRE" or pre["research_cursor"] != cursor
            or pre["historical_cursor"] != 0 or pre["clock_s"] >= bank.CUTOFF):
        raise ValueError("The archive does not bind an accepted pre-origin boundary")
    end_ref = dict(path=str(calendar / (pre["checkpoint"]["sha256"] + ".json")),
                   sha256=pre["checkpoint"]["sha256"])
    end = bank.read(bank.checked(end_ref))
    if (end["stage"] != "PRE" or end["lineage"] != "research" or end["historical_cursor"] != 0
            or end["research_cursor"] != cursor or end["clock_s"] != pre["clock_s"]
            or end["state"]["sha256"] != source["state"]["sha256"]):
        raise ValueError("The immutable archive descriptor does not match the retained PRE receipt")

    ledger_ref = pre["interval_ledger"]
    ledger_path = bank.checked(ledger_ref)
    next_event = f"B{cursor + 1:02d}"
    if ledger_path != calendar / f"{next_event}_INTERVAL_LEDGER.json":
        raise ValueError("The linked interval ledger is not the expected accepted archive")
    ledger = bank.read(ledger_path)
    interval = bank.read(bank.checked(ledger["program"]))
    dependencies = [bank.checked(ref) for ref in interval["dependencies"]]
    entry = bank.checked(pre["program"])
    if entry not in dependencies or entry.parent != calendar.parent:
        raise ValueError("The archive reconstruction entrypoint is outside the interval program binding")
    rate_ref, = [ref for ref in interval["dependencies"] if Path(ref["path"]).name == "RESUME.json"]
    rate = float(bank.read(bank.checked(rate_ref))["rate_per_s"])
    if not np.isfinite(rate) or rate <= 0 or not np.isclose(rate * interval["tau_s"], 1., atol=0., rtol=1e-12):
        raise ValueError("The archive Maxwell rate differs from the admitted interval")

    steps = ledger["steps"]
    if (not steps or steps[-1]["clock_s"] != end["clock_s"]
            or any(row["status"] != "PASS" for row in steps)
            or any(a["clock_s"] != b["parent_clock_s"] for a, b in zip(steps, steps[1:]))
            or steps[0]["parent_clock_s"] < 0):
        raise ValueError("The archived steps do not form one accepted pre-corrector interval")
    ledger["factors"] = _archived_factor_sets(ledger, steps, next_event, calendar)
    with np.load(bank.checked(source["state"]), allow_pickle=False) as arrays:
        fields = {name[6:]: arrays[name] for name in arrays.files if name.startswith("field_")}
    original = sys.path.copy()
    try:
        sys.path.insert(0, str(entry.parent))
        module = importlib.import_module(entry.stem)
        if Path(module.__file__).resolve() != entry:
            raise ValueError("The original archive program did not resolve to its pinned file")
        context = _context_for(module, calendar, family, end, fields, ledger)
    finally:
        sys.path[:] = original
    interval.update(ledger_source=ledger_ref, archive_entry=pre["program"], calendar_lineage=source["physical_lineage"])
    ledger["rock_operator"] = context["post_cut_operator"]
    return source, (calendar, end_ref, end, ledger, rate, dict(context, interval_program=interval))


def _materialize_family(output, source, prepared, geometry, known_operators, dt_s):
    from dataclasses import asdict

    from scipy import sparse
    from scripts.amhf_p12.expand_native_bank import load_tangent
    from scripts.amhf_p12.native_material_context import build_material_context
    from scripts.amhf_p12.teacher_qualification import TeacherQualifier
    from vkm_world.representations.world0.solver_capability import CholeskyBinding, matrix_fingerprint

    family = source["family"]
    stem = f"{family}_{dt_s}"
    factors = prepared[3]["factors"][str(dt_s)]
    context = prepared[-1]
    matrix, goals, interface = load_tangent(factors)
    operator_digest = bank.native_operator_digest(matrix)
    matrix_ref = known_operators.get(operator_digest)
    if matrix_ref is None:
        matrix_file = output / f"A_{operator_digest}.npz"
        partial = matrix_file.with_name(matrix_file.name + ".tmp")
        with partial.open("wb") as stream:
            sparse.save_npz(stream, matrix, compressed=False)
        partial.replace(matrix_file)
        matrix_ref = dict(bank.pin(matrix_file), shape=list(matrix.shape), nnz=matrix.nnz,
                          matrix_digest=operator_digest)
        known_operators[operator_digest] = matrix_ref
    else:
        bank.checked(matrix_ref)
    operator = dict(matrix=matrix_ref, source=factors)
    row = dict(source, matrix=matrix_ref, dt_s=dt_s, seed=861_001 + int(family[1:]) + dt_s, original_tasks=0)
    raw = context["active"]
    scale = context["D"][raw]
    material, material_proof = build_material_context(
        row, operator, family, matrix, raw, scale, dt_s, retained_context=context, geometry=geometry)
    trace, coordinates, _ = context["mesh"][0]["T"], context["mesh"][0]["X"], context["D"]
    coords, known = bank.carrier_xyz(trace, raw, coordinates, matrix)
    kinematics = bank.NativeKinematics.bind(trace, raw, scale, len(coordinates))
    kinematic_map = output / f"{stem}_kinematics.npz"
    partial = kinematic_map.with_name(kinematic_map.name + ".tmp")
    with partial.open("wb") as stream:
        sparse.save_npz(stream, kinematics.lift, compressed=True)
    partial.replace(kinematic_map)
    duality = kinematics.work_witness(row["seed"])
    loads, u, q, provenance, _ = bank.admitted_predictors(
        row, operator, matrix, raw, scale, dt_s, prepared_interval=prepared, sample_limit=None)
    factor, pivot, defects = bank.factor_witness(matrix, operator)
    qualifier = TeacherQualifier(matrix, factor)
    teachers = np.empty_like(loads)
    certificates = []
    for offset in range(0, len(loads), 12):
        batch = slice(offset, offset + 12)
        teachers[batch], checks = qualifier.qualify(loads[batch], physics_valid=True)
        certificates.extend(checks)
    accepted = np.array([item.status == "STRICT_TEACHER" for item in certificates])
    all_candidates = [dict(provenance[i], certificate=asdict(check), source_index=i)
                      for i, check in enumerate(certificates)]
    strict_count = int(np.sum(accepted))
    receipt = output / f"{stem}_EVIDENCE.json"
    temporary = receipt.with_suffix(".json.tmp")
    proof = dict(historical_factor=factors, matrix=matrix_ref, factor_action_error=max(defects),
                 factor_min_scaled_pivot=pivot, original_rhs_residual_limit=1e-10,
                 predictor_equation="F_total + S Q_n/(D(1+rate*dt)) - A U_n/D (before interface corrector)",
                 predictor_rows=[value for value, use in zip(all_candidates, accepted, strict=True) if use],
                 rejected_predictors=[value for value, use in zip(all_candidates, accepted, strict=True) if not use],
                 material=material_proof, force_rows=[],
                 physical_nodal_kinematics=dict(map=bank.pin(kinematic_map), virtual_work_scaled_defect=duality,
                                                source=geometry),
                 archive_interval=context["interval_program"]["ledger_source"])
    if temporary.exists():
        temporary.unlink()
    bank.put(temporary, proof)
    temporary.replace(receipt)
    if not strict_count:
        return None

    base_rows = np.unique(interface[[0, -1]])
    protected = np.zeros((len(raw), len(base_rows)))
    protected[base_rows, np.arange(len(base_rows))] = 1.
    payload = output / f"{stem}.npz"
    temporary = payload.with_suffix(".npz.tmp")
    with np.load(bank.checked(row["state"]), allow_pickle=False) as fields, temporary.open("wb") as stream:
        np.savez(stream, xyz=coords, exact_xyz=known, raw=raw, U=fields["field_U"][raw], Q=fields["field_Q"][raw],
                 D=scale, goals=goals, protected=protected, rhs=np.empty((0, len(raw))),
                 reference=np.empty((0, len(raw))), trace_axis=kinematics.axis, trace_kind=kinematics.kind,
                 **material)
    temporary.replace(payload)
    values = dict(additional_rhs=loads[accepted], additional_solution=teachers[accepted],
                  predictor_u=u[accepted], predictor_q=q[accepted])
    arrays = {}
    for key, array in values.items():
        path = output / f"{stem}_{key}.npy"
        temporary = path.with_suffix(".npy.tmp")
        with temporary.open("wb") as stream:
            np.save(stream, np.ascontiguousarray(array, dtype=np.float64), allow_pickle=False)
        temporary.replace(path)
        arrays[key] = dict(name=path.name, sha256=bank.sha(path), shape=list(array.shape))
    binding = CholeskyBinding(matrix_fingerprint(matrix), factors["RESTART_CHOLESKY.mat"]["sha256"],
                              row["state_receipt"]["sha256"], bank.sha(receipt), dt_s, matrix.shape,
                              pivot, max(defects), 1e-11)
    row.update(parent_tasks=strict_count, tasks=strict_count * (1 + len(bank.SOLVER_STAGES)),
               solver_stages=bank.SOLVER_STAGES, spectral_tasks=0, cholesky=asdict(binding),
               payload=dict(name=payload.name, sha256=bank.sha(payload)), array_shards=arrays,
               evidence=dict(name=receipt.name, sha256=bank.sha(receipt)),
               predictor_state_sha256=sorted({item["native_state"]["sha256"] for item in proof["predictor_rows"]}),
               teacher_summary=dict(compatible=0, accepted_predictor=strict_count, prescribed_force=0,
                                    spectral_motion=0, rejected_force=0,
                                    rejected_predictor=len(certificates)-strict_count,
                                    max_original_rhs_relative=max(check.original_relative_residual
                                                                  for check in certificates if check.status == "STRICT_TEACHER")))
    return row


def build_archive_source(v3, output, families, *, resume=False):
    """Emit immutable predictor-only P12 rows for the existing R1 shard writer."""
    v3, output = Path(v3).resolve(), Path(output).resolve()
    selected = tuple(families)
    if not selected or len(set(selected)) != len(selected) or set(selected) - ARCHIVE_GROUPS.keys():
        raise ValueError("Select distinct registered pre-origin archive families")
    source = bank.read(v3)
    source_pin = bank.pin(v3)
    bank.validate_split(source)
    program = bank.read(bank.checked(source["source_program"]))
    geometry = program["geometry"]
    output.mkdir(parents=True, exist_ok=resume)
    binding = dict(source=source_pin, families=list(selected), source_code=bank.pin(__file__), cutoff_s=bank.CUTOFF,
                   mode="archived original FP64 pre-corrector predictor", worker_threads_per_factor=1,
                   recipe_stages=list(bank.SOLVER_STAGES), strict_original_rhs_relative=1e-10)
    path = output / "ARCHIVE_PROGRAM.json"
    if path.exists():
        if not resume or bank.read(path) != binding:
            raise ValueError("Archive source resume changed the source, selection or implementation")
    else:
        bank.put(path, binding)
    matrices = {row["matrix"]["matrix_digest"]: row["matrix"]
                for row in source["families"] if row["split"] == "train"}
    receipts = []
    for family in selected:
        row, prepared = load_archive_interval(source, family)
        for dt in sorted(prepared[3]["factors"], key=int):
            dt_s = int(dt)
            receipt = output / f"{family}_{dt}_SOURCE_ROW.json"
            if receipt.exists():
                result = bank.read(receipt)["row"]
                if result is not None:
                    bank.checked(result["matrix"])
                    materials = [result["payload"], result["evidence"], *result["array_shards"].values()]
                    for item in materials:
                        bank.checked(dict(path=output / item["name"], sha256=item["sha256"]))
                    matrices[result["matrix"]["matrix_digest"]] = result["matrix"]
            else:
                result = _materialize_family(output, row, prepared, geometry, matrices, dt_s)
                bank.put(receipt, dict(row=result))
            if result is not None:
                receipts.append(result)
            print(family, dt_s, None if result is None else result["teacher_summary"], flush=True)
    manifest = dict(schema=bank.TYPED_SCHEMA, status="SCOPED_PASS", cutoff_s=bank.CUTOFF,
                    policy=source["policy"], previous_bank=source_pin, families=receipts,
                    source_program=source["source_program"], builder=bank.pin(__file__),
                    native_bank=bank.pin(bank.__file__), archive_program=bank.pin(path),
                    operator_variants=len({row["matrix"]["matrix_digest"] for row in receipts}),
                    unique_physical_parent_states=len({state for row in receipts for state in row["predictor_state_sha256"]}),
                    total_train_tasks=sum(row["tasks"] for row in receipts),
                    parent_tasks=sum(row["parent_tasks"] for row in receipts), no_field_targets=True,
                    physical_lineages=["research_calendar_01"], no_protected_generation=True,
                    storage="FP64 original native predictor / immutable P12 mmap arrays")
    if not receipts:
        raise ValueError("No distinct archive predictor rows passed original-CSR admission")
    result = output / "BANK.json"
    if result.exists():
        prior = bank.read(result)
        if prior["archive_program"] != manifest["archive_program"]:
            raise ValueError("Archive source receipt changed on resume")
    else:
        temporary = result.with_suffix(".json.tmp")
        bank.put(temporary, manifest)
        temporary.replace(result)
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("v3", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--family", choices=ARCHIVE_GROUPS.keys(), nargs="+", default=list(ARCHIVE_GROUPS))
    parser.add_argument("--extra-site", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.extra_site is not None:
        sys.path.append(str(args.extra_site.resolve(strict=True)))
    print(build_archive_source(args.v3, args.output, args.family, resume=args.resume))
