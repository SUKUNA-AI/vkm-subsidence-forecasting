"""Bind the R1 source evidence, qualify native directions, and publish the same streaming bank."""

from __future__ import annotations

import csv
from dataclasses import asdict, replace
from hashlib import sha256
from itertools import chain, islice
import json
from pathlib import Path
from shutil import disk_usage
import sys
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.io import loadmat

from scripts.amhf_p12 import native_bank as bank


REVISION = "amhf-hp-data-r1/1"
STRICT_LIMIT = 1e-10
MIN_FREE_BYTES = 16 * 1024**3
NO_GENERATION = {"B08", "B20", "B23"}


def _receipt_file(path, ref):
    return bank.checked({"path": path.parent / ref["name"], "sha256": ref["sha256"]})


def _operator_key(row):
    return row["family"], int(row["dt_s"])


def _absolute_path(value):
    return str(Path(value).resolve()) if value is not None else None


def _physical_origin(kind):
    if kind in {"local_nodal", "dipole", "balanced_dipole"}:
        return "local_dipole"
    if kind.startswith("interface"):
        return "interface"
    return "distributed"


def _archived_parents(family, strict, evidence, readback, admission_sha):
    from scripts.amhf_p12.hp_storage import ParentCandidate

    record = family.record
    predictors = evidence["predictor_rows"]
    accepted_forces = [row for row in evidence["force_rows"] if row["accepted"]]
    if len(strict) != len(set(strict)) or strict != sorted(strict):
        raise ValueError("The strict V3 indices must be unique and ordered")
    for index in strict:
        old = readback[index]
        if old["strict_eligible"].lower() != "true" or not float(old["rhs_relative"]) < STRICT_LIMIT:
            raise ValueError("The V3 audit disagrees with the immutable admission list")
        metadata = dict(status="STRICT_TEACHER", seed=record["seed"], generator_revision="V3",
                        archive_parent_index=index, coordinate_space="original_constrained_solver",
                        rhs_units="native_work_dual", state_sha256=old["state_sha256"],
                        clock_s=int(old["state_clock_s"]), state_receipt_sha256=old["state_receipt_sha256"],
                        certificate=dict(original_relative_residual=float(old["rhs_relative"]),
                                         rhs_norm=float(old["rhs_l2"]),
                                         response_amplification=float(old["response_amplification"]),
                                         cancellation_amplification=float(old["cancellation_amplification"]),
                                         frozen_readback_sha256=admission_sha))
        category = old["sample_class"]
        if category == "accepted_predictor":
            source = predictors[index]
            metadata.update(origin="accepted_predictor", direction="causal_predictor", family=source["family"],
                            v3_parent_index=index, state_locator=source["native_state"],
                            predictor_descriptor=source["descriptor"])
        elif category == "spectral_motion":
            metadata.update(origin="spectral", direction="v3_ritz", ritz_value=float(old["ritz_value"]))
        else:
            source = accepted_forces[index - len(predictors)]
            metadata.update(origin=_physical_origin(source["kind"]), direction=source["kind"],
                            physical_axis=source["physical_axis"], nominal_force_l2_N=source["nominal_force_l2_N"])
        rhs, teacher = family.sample(index)
        yield ParentCandidate(rhs, teacher, metadata)


def _recovered_parents(family, root, *, supplemental=False):
    from scripts.amhf_p12.hp_storage import ParentCandidate

    record = family.record
    name, dt_s = _operator_key(record)
    path = root / f"{name}_{dt_s}" / "receipt.json"
    if supplemental and not path.exists():
        return
    recovery = bank.read(path)
    if (recovery["split"] != "train" or _operator_key(recovery) != (name, dt_s)
            or recovery["operator_digest"] != record["matrix"]["matrix_digest"]
            or recovery["state"] != record["state"] or recovery["threshold"] != STRICT_LIMIT
            or recovery.get("comparison", "strictly_less_than" if supplemental else None) != "strictly_less_than"):
        raise ValueError("V3 recovery does not match the pinned operator and strict threshold")
    arrays = {key: np.load(_receipt_file(path, ref), mmap_mode="r", allow_pickle=False)
              for key, ref in recovery["shards"].items()}
    pin = bank.pin(path)
    for row in recovery["rows"]:
        index = row["strict_index"]
        certificate = row["certificate"]
        metadata = dict(archive_parent_index=row["v3_parent_index"], proposal_index=row["proposal_index"],
                        origin=_physical_origin(row["origin"]), direction=row["origin"],
                        state_sha256=row["state_sha256"], clock_s=record["clock_s"],
                        status=certificate["status"], certificate=certificate, recovery_receipt=pin,
                        seed=record["seed"], generator_revision="V3 recovery",
                        coordinate_space="original_constrained_solver", rhs_units="native_work_dual",
                        layer="EXTENDED", arithmetic_robustness="DIAGNOSTIC_PENDING")
        if index is None:
            yield ParentCandidate(None, None, metadata)
        else:
            yield ParentCandidate(arrays["strict_rhs"][index], arrays["strict_solution"][index], metadata)


def _geometry(family, evidence):
    record = evidence["physical_nodal_kinematics"]
    archived = sparse.load_npz(bank.checked(record["map"])).tocsr()
    trace, xyz, _ = bank.native_mesh(record["source"])
    kinematics = bank.NativeKinematics.bind(trace, family.raw_addresses, family.coordinate_scale, len(xyz))
    if kinematics.lift.shape != archived.shape or (kinematics.lift != archived).nnz:
        raise ValueError("Signed physical work map differs from the original admitted map")
    tangent = evidence["historical_factor"]["MATRIX.mat"]
    data = loadmat(bank.checked(tangent), variable_names=("ix", "goals"))
    np.testing.assert_array_equal(data["goals"].T, family.goals)
    interface = np.isin(np.arange(family.matrix.shape[0]), data["ix"].ravel() - 1)
    has_port = np.diff(archived[:, interface].indptr) > 0
    pure_port = has_port & (np.diff(archived[:, ~interface].indptr) == 0)
    interface_nodes = np.flatnonzero(pure_port.reshape(-1, 3).all(axis=1))
    return kinematics, xyz, interface, interface_nodes


def _bound_goals(family, evidence, goal_origin):
    reference = bank.pin(goal_origin)
    goal_data = loadmat(bank.checked(reference), variable_names=("active", "goals"))
    addresses = goal_data["active"].ravel() - 1
    all_targets = np.zeros((max(addresses.max(), family.raw_addresses.max()) + 1, len(family.goals)))
    all_targets[addresses] = goal_data["goals"]
    np.testing.assert_array_equal(all_targets[family.raw_addresses].T, family.goals)
    return [dict(source_id=f"support_goal_{i}", unit="m", observation_mapping=dict(
        origin=reference, tangent=evidence["historical_factor"]["MATRIX.mat"],
        matrix_variable="goals", column_zero_based=i, equation="J = g^T d_native"))
        for i in range(len(family.goals))]


def _new_directions(family, factor, evidence, *, variants, seed, goal_origin, rejections):
    from scripts.amhf_p12 import hp_directions as hp
    from scripts.amhf_p12.hp_krylov import KrylovStart, diagonal_smoother_start, krylov_directions

    kinematics, xyz, interface, interface_nodes = _geometry(family, evidence)
    physical = hp.physical_directions(kinematics, xyz, interface_nodes, seed, variants=variants,
                                      rejections=rejections)
    initial = list(islice(physical, 12))
    matrix, scale = family.matrix, family.diagonal_scale
    spectrum = hp.spectral_directions(matrix, scale, seed + 1, factor=factor, capability=family.capability,
                                      trial_loads=(row.rhs for row in initial), interface_mask=interface,
                                      depth=4, rejections=rejections)
    manufactured = hp.manufactured_directions(matrix, scale, seed + 2, capability=family.capability)
    starts = [KrylovStart(item.rhs, item.metadata["kind"], sha256(item.rhs.tobytes()).hexdigest())
              for item in initial if np.linalg.norm(item.rhs) > 0][:6]
    krylov, _ = krylov_directions(matrix, starts + [diagonal_smoother_start(matrix, start) for start in starts],
                                 seed=seed + 3, interface_mask=interface, solve_original=factor.solve, inverse_steps=8)
    goals = ()
    if goal_origin is not None and len(family.goals):
        try:
            goal_sources = _bound_goals(family, evidence, goal_origin)
        except (ValueError, AssertionError, KeyError) as error:
            rejections.append(dict(kind="adjoint", reason="observation_mapping_not_verified",
                                   error_type=type(error).__name__))
        else:
            goals = hp.goal_directions(matrix, factor, family.goals, goal_sources, seed + 4,
                                       capability=family.capability, diagonal_scale=scale, rejections=rejections)
            goal_probes = hp.goal_response_probes(matrix, family.goals, goal_sources, kinematics, xyz, seed + 5,
                capability=family.capability, excluded_native_mask=np.diff(family.protected.indptr) > 0,
                rejections=rejections)
            goals = chain(goals, goal_probes)
    return chain(initial, spectrum, krylov, manufactured, goals, physical)


def _qualified_directions(family, factor, candidates, batch_size):
    from scripts.amhf_p12.hp_storage import ParentCandidate
    from scripts.amhf_p12.teacher_qualification import TeacherQualifier

    qualifier = TeacherQualifier(family.matrix, factor)
    while batch := list(islice(candidates, batch_size)):
        # A manufactured motion is already a candidate solution. Give it its own readback,
        # since an inverse solve can be less accurate in original coordinates.
        for manufactured in (False, True):
            items = [row for row in batch if (row.prescribed_motion is not None) == manufactured]
            if not items:
                continue
            rhs = np.stack([row.rhs for row in items])
            initial = np.stack([row.prescribed_motion for row in items]) if manufactured else None
            solutions, certificates = qualifier.qualify(rhs, initial=initial, physics_valid=True)
            for item, load, solution, certificate in zip(items, rhs, solutions, certificates, strict=True):
                cutoffs = (1., 1e3, 1e6)
                norm_class = ("unresolved" if certificate.rhs_norm is None else
                              ("small_rhs", "moderate_rhs", "large_rhs", "very_large_rhs")[
                                  sum(certificate.rhs_norm >= cutoff for cutoff in cutoffs)])
                metadata = dict(item.metadata, status=certificate.status, certificate=asdict(certificate),
                                direction=item.metadata["kind"], complexity=norm_class,
                                generator_revision=item.metadata.get("generator_revision", item.metadata.get("generator")),
                                coordinate_space="original_constrained_solver", rhs_units="native_work_dual")
                yield ParentCandidate(load, solution if certificate.status == "STRICT_TEACHER" else None, metadata)


def _check_space(output, n, proposal_limit, stage_caches):
    existing = sum(path.stat().st_size for path in output.glob("*.npy"))
    estimate = n * 8 * proposal_limit * (2 + stage_caches)
    volume = next(path for path in (output, *output.parents) if path.exists())
    free = disk_usage(volume).free
    if free - max(0, estimate - existing) < MIN_FREE_BYTES:
        raise OSError(f"Estimated FP64 shards need {estimate} bytes and would consume the disk reserve")


def _qualify_stages(family, candidates, frozen, plan, *, stride):
    import torch

    from scripts.amhf_p12.hp_storage import classical_stage_trajectory
    from scripts.amhf_p12.sparse_train import NATIVE_CURRICULUM, NativeSparseBatch, ResidentCache

    cache = ResidentCache(1_500_000_000)
    batch = NativeSparseBatch(family, frozen.model, torch.device("cpu"), plan, cache,
                              partition_size=frozen.run_config["partition_size"], goal_floor_m=1e-4,
                              native_curriculum=NATIVE_CURRICULUM)
    admitted = 0
    try:
        for candidate in candidates:
            if candidate.metadata["status"] == "STRICT_TEACHER":
                if admitted % stride == 0:
                    stages = classical_stage_trajectory(batch, candidate.rhs)
                    candidate = replace(candidate, stages={name: (value, {"materialize": name == 48})
                                                           for name, value in stages.items()})
                admitted += 1
            yield candidate
    finally:
        cache.clear()


def _stage_runtime(stage_plan, checkpoint):
    import torch

    from scripts.amhf_p12.hp_residuals import load_frozen_model

    p11 = str(Path(__file__).resolve().parents[1] / "amhf_p11")
    if p11 not in sys.path:
        sys.path.insert(0, p11)
    torch.set_num_threads(1)
    return load_frozen_model(checkpoint, stage_plan, torch.device("cpu")), bank.read(stage_plan)


def _causal_parents(family, evidence):
    from scripts.amhf_p12.hp_storage import ParentCandidate

    for index, row in enumerate(evidence["predictor_rows"]):
        if (row["dt_s"] != family.dt_s or row["family"] != family.record["family"]
                or row["certificate"]["status"] != "STRICT_TEACHER"):
            raise ValueError("An archived causal predictor is outside its qualified time step or teacher subset")
        rhs, teacher = family.sample(index)
        u, q = family.sample_state(index)
        metadata = dict(origin="accepted_predictor", direction="causal_predictor", layer="EXTENDED",
                        family=row["family"], dt_s=row["dt_s"], state_sha256=row["native_state"]["sha256"],
                        state_locator=row["native_state"], clock_s=row["parent_clock_s"],
                        predictor_descriptor=row["descriptor"], status=row["certificate"]["status"],
                        certificate=row["certificate"], coordinate_space="original_constrained_solver",
                        rhs_units="native_work_dual", generator_revision="archive_predictor/1",
                        seed=family.record["seed"], archive_source_index=row["source_index"])
        yield ParentCandidate(rhs, teacher, metadata, state_u=u, state_q=q)


def _adaptive_archive_directions(family, factor, evidence, *, ceiling, seed, goal_origin, report):
    from scripts.amhf_p12.hp_krylov import DirectionalCoverage

    coverage = DirectionalCoverage(family.matrix.shape[0], seed=seed, width=96)
    scale = family.diagonal_scale
    origins = {}
    proposed = 0
    for offset in range(0, ceiling, 4):
        directions = _new_directions(family, factor, evidence, variants=min(4, ceiling - offset),
                                     seed=seed + 1009 * offset, goal_origin=goal_origin,
                                     rejections=report["geometry_exclusions"])
        rank_before = coverage.report()["load"]["effective_rank"]
        counts = dict(proposed=0, strict=0, selected=0)
        for candidate in _qualified_directions(family, factor, directions, 8):
            proposed += 1
            counts["proposed"] += 1
            proven = candidate.metadata["status"] == "STRICT_TEACHER"
            metadata = dict(candidate.metadata, layer="EXTENDED")
            if proven:
                counts["strict"] += 1
                origin = metadata["origin"]
                novelty = coverage.novelty(candidate.rhs, scale, response=candidate.teacher)
                metadata.update(directional_novelty=novelty)
                selected = (origins.get(origin, 0) < 12 or
                            max((value for value in novelty.values() if value is not None), default=0.) >= 0.60)
                if selected:
                    origins[origin] = origins.get(origin, 0) + 1
                    coverage.add(candidate.rhs, scale, response=candidate.teacher)
                    counts["selected"] += 1
                else:
                    report["sketch_diversity_exclusions"] += 1
                    continue
            yield replace(candidate, metadata=metadata)
        rank_after = coverage.report()["load"]["effective_rank"]
        report["windows"].append(dict(counts, rank_before=rank_before, rank_after=rank_after))
        if (len(report["windows"]) >= 3 and all(window["selected"] < 6 for window in report["windows"][-2:])
                and rank_before is not None and rank_after - rank_before < 0.25):
            report["stop_reason"] = "measured_directional_saturation"
            break
    report.update(proposed=proposed, coverage=coverage.report(), selected_by_origin=origins)


def _append_archive(writer, archive, configuration, *, expansion=0, operators=None):
    stage_plan = configuration["stage_plan"]
    if stage_plan:
        frozen, plan = _stage_runtime(bank.checked(stage_plan), bank.checked(configuration["stage_checkpoint"]))
    for family in bank.load_family(archive, "train", operator_keys=operators):
        row = family.record
        if writer.committed_family(row) is not None:
            continue
        evidence = bank.read(_receipt_file(archive, row["evidence"]))
        candidates = _causal_parents(family, evidence)
        if expansion:
            factor, _, _ = bank.factor_witness(family.matrix, {"source": evidence["historical_factor"]})
            goal_origin = configuration.get("goal_origin")
            adaptive = dict(windows=[], geometry_exclusions=[], sketch_diversity_exclusions=0,
                            stop_reason="bounded_operator_proposal_budget")
            directions = _adaptive_archive_directions(family, factor, evidence, ceiling=expansion,
                seed=configuration["seed"] + int(row["family"][1:]) + row["dt_s"],
                goal_origin=bank.checked(goal_origin) if goal_origin else None, report=adaptive)
            candidates = chain(candidates, directions)
        if stage_plan:
            candidates = _qualify_stages(family, candidates, frozen, plan, stride=12 if expansion else 1)
        receipt = writer.commit_family(row, candidates, source_bank=archive)
        name, dt_s = _operator_key(row)
        if expansion:
            bank.put(writer.root / f"ADAPTIVE_{name}_{dt_s}.json", adaptive)
        print(json.dumps({"archive_operator": (name, dt_s), "source_predictors": row["parent_tasks"],
                          "strict_unique": receipt["row"]["parent_tasks"]}), flush=True)
    if stage_plan:
        frozen.verify()


def archive_worker(baseline, output, worker_binding, archive, *, expansion=0, operators=None):
    """Qualify causal recipes while independent parent-generation workers run."""
    from scripts.amhf_p12.hp_storage import HPBankWriter

    configuration = bank.read(worker_binding / "HP_BINDING.json")["configuration"]
    available = {_operator_key(row) for row in bank.read(archive)["families"] if row["split"] == "train"}
    selected = available if operators is None else set(operators)
    if not selected or selected - available:
        raise ValueError("An archived worker must use explicit admitted TRAIN operator bindings")
    n = max(row["matrix"]["shape"][0] for row in bank.read(archive)["families"] if _operator_key(row) in selected)
    _check_space(output, n, len(selected) * (80 + expansion * 60), int(bool(configuration["stage_plan"])))
    with HPBankWriter(output, baseline, configuration=configuration) as writer:
        scope_path = writer.root / "ARCHIVE_SCOPE.json"
        scope = dict(archive=bank.pin(archive), adaptive_variants=expansion, operators=[list(key) for key in sorted(selected)])
        if scope_path.exists():
            if bank.read(scope_path) != scope:
                raise ValueError("An archived worker restart must use its original archive and proposal limit")
        else:
            bank.put(scope_path, scope)
        _append_archive(writer, archive, configuration, expansion=expansion, operators=selected)
        return writer.finish()


def _append_classical(writer, snapshot, configuration, *, complete, operators=None, cache_pcg48=True):
    import torch

    from scripts.amhf_p12.hp_storage import _id, classical_stage_trajectory
    from scripts.amhf_p12.sparse_train import NATIVE_CURRICULUM, NativeSparseBatch, ResidentCache

    frozen, plan = _stage_runtime(bank.checked(configuration["stage_plan"]),
                                  bank.checked(configuration["stage_checkpoint"]))
    for family in bank.load_family(snapshot, "train", operator_keys=operators):
        started = perf_counter()
        cache = ResidentCache(1_500_000_000)
        batch = NativeSparseBatch(family, frozen.model, torch.device("cpu"), plan, cache,
                                  partition_size=frozen.run_config["partition_size"], goal_floor_m=1e-4,
                                  native_curriculum=NATIVE_CURRICULUM)
        targets = bank.SOLVER_STAGES if complete == "all" else ("protected",)

        def append_items():
            mechanics = batch._host_workset()[2][0].mechanics if complete == "protected" else None
            data = family.hp_data
            for index in range(family.record["parent_tasks"]):
                parent = family.sample_metadata(index)["parent_id"]
                missing = [stage for stage in targets if _id(parent, stage) not in data.stage_ids]
                if missing:
                    rhs, _ = family.sample(index)
                    stages = (classical_stage_trajectory(batch, rhs) if complete == "all" else
                              {"protected": mechanics.complement_rhs(rhs)[0]})
                    yield parent, {name: (stages[name], {"materialize": cache_pcg48 and name == 48})
                                   for name in missing}

        writer.append_stages(family.record, append_items(), append_id=f"offline-{complete}")
        cache.clear()
        print(json.dumps({"classical_completion": complete, "operator": _operator_key(family.record),
                          "elapsed_s": perf_counter() - started}), flush=True)
    frozen.verify()


def classical_worker(baseline, output, snapshot, *, complete, operators=None, cache_pcg48=True):
    """Complete classical recipes for disjoint operator scopes and publish append receipts."""
    from scripts.amhf_p12.hp_storage import HPBankWriter

    document = bank.read(snapshot)
    original_rows = {_operator_key(row): row for row in document["families"]}
    selected = set(original_rows) if operators is None else set(operators)
    if not selected or selected - original_rows.keys() or not document["configuration"]["stage_plan"]:
        raise ValueError("Classical workers need admitted TRAIN operators and a frozen carrier binding")
    arithmetic = document.get("arithmetic_holdback")
    diagnostic_ref = arithmetic.get("source") if isinstance(arithmetic, dict) else None
    configuration = document["configuration"]
    if complete == "all" and cache_pcg48:
        n = max(original_rows[key]["matrix"]["shape"][0] for key in selected)
        parents = sum(original_rows[key]["parent_tasks"] for key in selected)
        _check_space(output, n, parents, 1)
    with HPBankWriter(output, baseline, configuration=configuration) as writer:
        scope_path = writer.root / "CLASSICAL_SCOPE.json"
        scope = dict(snapshot=bank.pin(snapshot), complete=complete, cache_pcg48=cache_pcg48,
                     operators=[list(key) for key in sorted(selected)])
        if scope_path.exists():
            if bank.read(scope_path) != scope:
                raise ValueError("Classical completion restart has different bound inputs")
        else:
            bank.put(scope_path, scope)
        for key in sorted(selected):
            row = original_rows[key]
            writer.import_operator(snapshot.parent, row, stage_refs=row["hp_stage_appends"])
        _append_classical(writer, snapshot, configuration, complete=complete, operators=selected,
                          cache_pcg48=cache_pcg48)
        return writer.finish(arithmetic_diagnostics=diagnostic_ref)


def assemble_r1(baseline, output, worker_outputs, *, archives=(), arithmetic=None, classical=None,
                hard_jobs=(), stage_workers=(), finish=False, live_workers=False):
    """Publish immutable views over operator shards and extend them with admitted archive states."""
    from scripts.amhf_p12.hp_storage import HPBankWriter, _operator_id

    baseline, output = baseline.resolve(), output.resolve()
    configuration = bank.read(worker_outputs[0] / "HP_BINDING.json")["configuration"]
    arithmetic_ref = bank.pin(arithmetic) if arithmetic is not None else None
    allowed = {_operator_key(row): row for row in bank.read(baseline)["families"] if row["split"] == "train"}
    for archive in archives:
        for row in bank.read(archive)["families"]:
            key = _operator_key(row)
            if row["split"] != "train" or key in allowed:
                raise ValueError("The causal archive must introduce separate operator/state bindings")
            allowed[key] = row
    imported = set()
    if finish and live_workers:
        raise ValueError("An early view cannot finalize an ongoing campaign")
    with HPBankWriter(output, baseline, configuration=configuration) as writer:
        for directory in worker_outputs:
            manifest = directory / "BANK.json"
            if live_workers and not manifest.exists():
                path = directory / "GENERATION_SCOPE.json"
                if not path.exists():
                    path = directory / "ARCHIVE_SCOPE.json"
                scope = bank.read(path)["operators"]
                keys = [tuple(key) for key in scope]
                if set(keys) - allowed.keys():
                    raise ValueError("An active R1 worker has an unauthorized operator scope")
                keys = [key for key in keys if
                        (directory / f"HP_OPERATOR-{_operator_id(allowed[key])}.json").exists()]
            else:
                keys = [_operator_key(row) for row in bank.read(manifest)["families"]]
            for key in keys:
                if key not in allowed or key in imported:
                    raise ValueError("The R1 workers contain overlapping or unauthorized operator scopes")
                writer.import_operator(directory, allowed[key])
                imported.add(key)
        for directory in stage_workers:
            scope = bank.read(directory / "CLASSICAL_SCOPE.json")
            bank.checked(scope["snapshot"])
            for key in map(tuple, scope["operators"]):
                if key not in imported:
                    raise ValueError("An offline stage worker has no matching parent operator in the campaign")
                writer.import_operator(directory, allowed[key])
        core = writer.snapshot(layers=("CORE",), arithmetic_diagnostics=arithmetic_ref)
        print(json.dumps({"core_sampled_stages": str(core), "operators": len(imported)}), flush=True)
        extended = writer.snapshot(layers=("CORE", "EXTENDED"), arithmetic_diagnostics=arithmetic_ref)
        if classical is not None:
            if not configuration["stage_plan"]:
                raise ValueError("Classical completion requires the bound frozen carrier")
            _append_classical(writer, extended, configuration, complete=classical)
            core = writer.snapshot(layers=("CORE",), arithmetic_diagnostics=arithmetic_ref)
            extended = writer.snapshot(layers=("CORE", "EXTENDED"), arithmetic_diagnostics=arithmetic_ref)
        print(json.dumps({"core": str(core)}), flush=True)
        print(json.dumps({"extended": str(extended), "operators": len(imported)}), flush=True)
        if hard_jobs:
            from scripts.amhf_p12.hp_hard_bank import append_hard_stages

            for snapshot, hard_output in hard_jobs:
                for receipt in append_hard_stages(writer, snapshot, hard_output):
                    print(json.dumps({"hard_operator": receipt["operator_id"],
                                      "append_id": receipt["append_id"]}), flush=True)
            hard = writer.snapshot(layers=("HARD",), arithmetic_diagnostics=arithmetic_ref)
            combined = writer.snapshot(layers=("CORE", "EXTENDED", "HARD"), arithmetic_diagnostics=arithmetic_ref)
            print(json.dumps({"hard": str(hard), "combined": str(combined)}), flush=True)
        return (core, extended, writer.finish(arithmetic_diagnostics=arithmetic_ref) if finish else None)


def build_r1(baseline, output, *, admission, readback, recovery=None, operators=None, variants=24,
             batch_size=8, seed=28160, stage_plan=None, stage_checkpoint=None, stage_stride=1, goal_origin=None):
    """Publish immutable R1 shards from frozen V3 receipts plus new native force/motion directions."""
    from scripts.amhf_p12.hp_storage import HPBankWriter

    began = perf_counter()
    baseline, output = Path(baseline).resolve(), Path(output).resolve()
    manifest = bank.read(baseline)
    admission_doc = bank.read(admission)
    if (manifest["schema"] != bank.TYPED_SCHEMA or bank.checked(admission_doc["bank"]) != baseline
            or admission_doc["threshold"] != STRICT_LIMIT or admission_doc["comparison"] != "strictly_less_than"):
        raise ValueError("R1 requires the original V3 bank and immutable strict admission")
    allowed = {_operator_key(row): row for row in manifest["families"] if row["split"] == "train"}
    selected = set(allowed) if operators is None else set(operators)
    if not selected or selected - allowed.keys() or any(name in NO_GENERATION for name, _ in selected):
        raise ValueError("Select only exact TRAIN operator/dt bindings")
    indices = {_operator_key(row): row for row in admission_doc["results"]}
    proof_by_operator = {key: {} for key in selected}
    with readback.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if _operator_key(row) in selected:
                index = int(row["parent_index"])
                proofs = proof_by_operator[_operator_key(row)]
                if index in proofs:
                    raise ValueError("Duplicate original parent index in the V3 audit")
                proofs[index] = row
    if not 1 <= batch_size <= 16 or not 1 <= variants <= 512 or stage_stride < 1:
        raise ValueError("Use a bounded positive RHS batch and per-operator physical proposal count")
    if (stage_plan is None) != (stage_checkpoint is None):
        raise ValueError("The stage carrier requires the plan and the exact frozen checkpoint")
    stage_enabled = stage_plan is not None
    configuration = dict(revision=REVISION, seed=seed, admission=bank.pin(admission), readback=bank.pin(readback),
                         recovery_root=_absolute_path(recovery),
                         variants=variants, batch_size=batch_size, stage_stride=stage_stride,
                         goal_origin=bank.pin(goal_origin) if goal_origin is not None else None,
                         stage_plan=bank.pin(stage_plan) if stage_enabled else None,
                         stage_checkpoint=bank.pin(stage_checkpoint) if stage_enabled else None)
    largest = max(allowed[key]["matrix"]["shape"][0] for key in selected)
    proposed = sum(allowed[key]["parent_tasks"] + 24 * variants + 170 for key in selected)
    _check_space(output, largest, proposed, int(stage_enabled))
    if stage_enabled:
        frozen, plan = _stage_runtime(stage_plan, stage_checkpoint)
    with HPBankWriter(output, baseline, configuration=configuration) as writer:
        scope_path = output / "GENERATION_SCOPE.json"
        scope = dict(operators=[list(key) for key in sorted(selected)])
        if scope_path.exists():
            if bank.read(scope_path) != scope:
                raise ValueError("An R1 worker restart must use its original TRAIN operator scope")
        else:
            bank.put(scope_path, scope)
        for family in bank.load_family(baseline, "train", operator_keys=selected):
            family_began = perf_counter()
            row = family.record
            key = _operator_key(row)
            if key not in selected or writer.committed_family(row) is not None:
                continue
            index = indices[key]
            if index["matrix_digest"] != row["matrix"]["matrix_digest"]:
                raise ValueError("V3 strict admission index refers to a different operator")
            evidence = bank.read(_receipt_file(baseline, row["evidence"]))
            factor, _, _ = bank.factor_witness(family.matrix, {"source": evidence["historical_factor"]})
            archived = _archived_parents(family, index["strict_parent_indices"], evidence,
                                         proof_by_operator[key], configuration["admission"]["sha256"])
            recovered = (chain(_recovered_parents(family, recovery), _recovered_parents(
                family, recovery / "archived_probe_addendum", supplemental=True)) if recovery else ())
            rejections = []
            directions = _new_directions(family, factor, evidence, variants=variants,
                                         seed=seed + row["dt_s"] + int(row["family"][1:]),
                                         goal_origin=goal_origin, rejections=rejections)
            new = _qualified_directions(family, factor, directions, batch_size)
            candidates = chain(archived, recovered, new)
            if stage_enabled:
                candidates = _qualify_stages(family, candidates, frozen, plan, stride=stage_stride)
            result = writer.commit_family(row, candidates)
            summary = dict(family=key[0], dt_s=key[1], proposed=result["candidates"],
                           strict_unique=result["row"]["parent_tasks"],
                           generation_exclusions=rejections, elapsed_s=perf_counter() - family_began)
            bank.put(output / f"GENERATION_{key[0]}_{key[1]}.json", summary)
            print(json.dumps({key: value for key, value in summary.items() if key != "generation_exclusions"}),
                  flush=True)
        result = writer.finish()
    if stage_enabled:
        frozen.verify()
    print(json.dumps(dict(output=str(output), elapsed_s=perf_counter() - began)), flush=True)
    return result
