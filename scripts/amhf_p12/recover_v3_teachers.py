"""Resume train-only FP64 recovery of rejected parents in the immutable V3 bank."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from uuid import uuid4

import numpy as np
from scipy import sparse, __version__ as scipy_version

from scripts.amhf_p12 import native_bank as bank
from scripts.amhf_p12.expand_native_bank import MAX_RHS_BATCH, typed_force_patterns
from scripts.amhf_p12.teacher_qualification import (
    NumericalCertificate, NUMERICALLY_UNRESOLVED, STRICT_TEACHER, STRICT_THRESHOLD, TeacherQualifier,
)


SCHEMA = "vkm.amhf.p12.teacher-recovery/1"
BANNED = {"B08", "B20", "B23"}


def _reference(path, reference):
    return bank.checked({"path": path.parent / reference["name"], "sha256": reference["sha256"]})


def _identity(row):
    return f"{row['family']}_{row['dt_s']}"


def _write_atomic(path, data):
    temporary = path.with_name(f".{path.name}.{uuid4().hex}")
    bank.put(temporary, data)
    temporary.replace(path)


def _signed_map(family, proof, geometry):
    trace, coordinates, _ = geometry
    mapping = bank.NativeKinematics.bind(trace, family.raw_addresses, family.coordinate_scale, len(coordinates))
    frozen = sparse.load_npz(bank.checked(proof["physical_nodal_kinematics"]["map"])).tocsr()
    if frozen.shape != mapping.lift.shape or (frozen != mapping.lift).nnz:
        raise ValueError("Frozen signed kinematics do not match the retained geometry and DOF scale")
    return mapping, mapping.work_witness(family.record["seed"])


def _replay_early(family, mapping, xyz, nodes, force_rows):
    """Match all generator metadata and its accepted RHS before using rejected proposals."""
    variants, remainder = divmod(len(force_rows), 18)
    if remainder or not variants:
        raise ValueError("The V3 force manifest does not describe complete generator variants")
    stream = typed_force_patterns(mapping, xyz, nodes, family.record["seed"] + 607, variants=variants)
    old_index = len(family.predictor_u)
    rebuilt = {}
    max_replay_error = 0.
    for index, ((vector, generated), frozen) in enumerate(zip(stream, force_rows, strict=True)):
        if any(frozen[key] != value for key, value in generated.items()):
            raise ValueError("V3 force-generator metadata changed")
        if frozen["accepted"]:
            archived = family.additional_rhs[old_index]
            reference_max = float(np.max(np.abs(archived)))
            if reference_max <= 0. or not np.isfinite(reference_max):
                raise ValueError("Stored typed force has an invalid RHS")
            relative = float(np.max(np.abs(vector - archived)) / reference_max)
            max_replay_error = max(relative, max_replay_error)
            if relative > 64. * np.finfo(np.float64).eps:
                raise ValueError("V3 force-generator replay disagrees with a preserved RHS")
            old_index += 1
        else:
            rebuilt[index] = vector
    if old_index + family.record["spectral_tasks"] != family.record["parent_tasks"]:
        raise ValueError("V3 replay does not account for the original parent axis")
    return rebuilt, max_replay_error


def _candidates(row, proof, strict):
    if (row["matrix"]["matrix_digest"] != strict["matrix_digest"]
            or row["parent_tasks"] != strict["total_parents"]):
        raise ValueError("Strict V3 index does not bind to the original operator")
    admitted = strict["strict_parent_indices"]
    if len(set(admitted)) != len(admitted) or any(
            type(index) is not int or not 0 <= index < row["parent_tasks"] for index in admitted):
        raise ValueError("Invalid V3 strict index")
    accepted_index = frozenset(admitted)
    force_index = len(proof["predictor_rows"])
    candidates = []
    for proposal_index, force in enumerate(proof["force_rows"]):
        parent = force_index if force["accepted"] else None
        force_index += int(parent is not None)
        if parent in accepted_index:
            continue
        candidates.append(dict(v3_parent_index=parent, proposal_index=proposal_index,
                               origin=force["kind"], source_space=force["source_space"],
                               source_status="V3_STRICT_EXCLUDED" if parent is not None else "V3_PREBANK_REJECTED",
                               source_relative_residual=force["original_rhs_relative"],
                               variant=force["variant"], physical_axis=force.get("physical_axis"),
                               nominal_force_l2_N=force["nominal_force_l2_N"]))
    if (force_index + row["spectral_tasks"] != row["parent_tasks"]
            or sum(entry["v3_parent_index"] is not None for entry in candidates)
            != row["parent_tasks"] - len(accepted_index)):
        raise ValueError("The archived V3 exceptions do not match the typed force axis")
    return candidates


def _shard(path, rows):
    np.save(path, np.stack(rows), allow_pickle=False)
    return dict(name=path.name, sha256=bank.sha(path), shape=[len(rows), len(rows[0])],
                dtype="float64")


def _batch(qualifier, candidates, vectors, initial, strict_rhs, strict_solution):
    selected, receipts = qualifier.qualify(vectors, initial, physics_valid=True)
    for i, (row, certificate) in enumerate(zip(candidates, receipts, strict=True)):
        row["certificate"] = asdict(certificate)
        row["rhs_sha256"] = sha256(vectors[i].astype("<f8", copy=False).tobytes()).hexdigest()
        if certificate.status == STRICT_TEACHER:
            row["strict_index"] = len(strict_rhs)
            strict_rhs.append(vectors[i])
            strict_solution.append(selected[i])


def _commit_family(args, stage, family, frozen, geometry, mesh_cache, program_sha):
    began = perf_counter()
    row = family.record
    proof_path = _reference(args.bank, row["evidence"])
    proof = bank.read(proof_path)
    candidates = _candidates(row, proof, frozen)
    signed, virtual_work = _signed_map(family, proof, geometry)
    early = {}
    replay_error = None
    blocked_replay = None
    if any(entry["v3_parent_index"] is None for entry in candidates):
        try:
            if row["family"] not in mesh_cache:
                retained = bank.admitted_interval(row)[5]
                np.testing.assert_array_equal(retained["active"], family.raw_addresses)
                np.testing.assert_array_equal(retained["D"][retained["active"]], family.coordinate_scale)
                mesh_cache[row["family"]] = retained["mesh"][4].copy()
            early, replay_error = _replay_early(family, signed, geometry[1], mesh_cache[row["family"]],
                                               proof["force_rows"])
        except (OSError, ImportError, ValueError, AssertionError, ArithmeticError) as error:
            blocked_replay = str(error)
    measured = perf_counter()
    strict_rhs, strict_solution = [], []
    factor_ref = proof["historical_factor"]["RESTART_CHOLESKY.mat"]
    factor, pivot, defects = None, None, None
    blocked_factor = None
    try:
        witness = row["cholesky"]
        if witness["factor_sha256"] != factor_ref["sha256"]:
            raise ValueError("Cholesky receipt refers to a different factor")
        factor, pivot, defects = bank.factor_witness(family.matrix, {"source": proof["historical_factor"]})
    except (OSError, ValueError, ArithmeticError) as error:
        blocked_factor = str(error)
    factor_ready = perf_counter()
    if factor is not None:
        qualifier = TeacherQualifier(family.matrix, factor, max_iterations=args.iterations)
    for candidate in candidates:
        candidate.update(strict_index=None, state_sha256=row["state"]["sha256"])
    for early_mode in (False, True):
        group = [entry for entry in candidates if (entry["v3_parent_index"] is None) == early_mode]
        if blocked_factor or (early_mode and blocked_replay):
            reason = "FACTOR_UNAVAILABLE" if blocked_factor else "V3_PREBANK_REPLAY_UNVERIFIED"
            for entry in group:
                entry["certificate"] = asdict(NumericalCertificate(
                    NUMERICALLY_UNRESOLVED, reason, None if early_mode and blocked_replay else True))
            continue
        for offset in range(0, len(group), args.batch):
            records = group[offset:offset + args.batch]
            if early_mode:
                vectors = np.stack([early[entry["proposal_index"]] for entry in records])
                initial = None
            else:
                indices = [entry["v3_parent_index"] for entry in records]
                vectors, initial = family.sample_batch(indices)
            _batch(qualifier, records, vectors, initial, strict_rhs, strict_solution)
    result = dict(schema=SCHEMA, program_sha256=program_sha, family=row["family"], dt_s=row["dt_s"],
                  operator_digest=row["matrix"]["matrix_digest"], matrix_sha256=row["matrix"]["sha256"],
                  lineage=row["group"], split="train", state=row["state"], signed_map=proof["physical_nodal_kinematics"]["map"],
                  coordinate_frame="original constrained solver coordinates",
                  scale="Jacobi s=diag(A)^(-1/2); scaled residual s*r; factor uses archived diagonal/permutation",
                  threshold=STRICT_THRESHOLD, comparison="strictly_less_than",
                  v3_evidence=bank.pin(proof_path), teacher_factor=factor_ref,
                  factor_congruence_relative=defects, minimum_factor_pivot=pivot,
                  signed_work_defect=virtual_work, replay_original_force_relative_linf_max=replay_error,
                  blocked_early_replay=blocked_replay, blocked_factor=blocked_factor,
                  counts=dict(Counter(entry["certificate"]["status"] for entry in candidates)),
                  elapsed_s=perf_counter() - began,
                  replay_and_mapping_s=measured - began, factor_load_and_witness_s=factor_ready - measured,
                  rows=candidates, shards={})
    if strict_rhs:
        result["shards"] = {
            "strict_rhs": _shard(stage / "strict_rhs.npy", strict_rhs),
            "strict_solution": _shard(stage / "strict_solution.npy", strict_solution),
        }
    bank.put(stage / "receipt.json", result)
    return result


def _verified_receipt(path, program_sha):
    result = bank.read(path)
    if result["schema"] != SCHEMA or result["program_sha256"] != program_sha:
        raise ValueError("The recovery receipt belongs to a different program")
    for reference in result["shards"].values():
        array = np.load(_reference(path, reference), allow_pickle=False, mmap_mode="r")
        if list(array.shape) != reference["shape"] or array.dtype != np.float64:
            raise ValueError("Recovered shard layout changed")
    return result


def _register(path, results):
    with path.open("x", encoding="utf-8", newline="") as stream:
        certificates = NumericalCertificate.__dataclass_fields__
        columns = ["family", "dt_s", "lineage", "operator_digest", "state_sha256", "v3_parent_index",
                   "proposal_index", "origin", "source_space", "source_status", "source_relative_residual", "variant",
                   "physical_axis", "nominal_force_l2_N", "strict_index", "rhs_sha256", *certificates]
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for result in results:
            keys = {key: result[key] for key in ("family", "dt_s", "lineage", "operator_digest")}
            for row in result["rows"]:
                entry = dict(row)
                certificate = entry.pop("certificate")
                writer.writerow(dict(keys, **entry, **certificate))


def recover(args):
    bank_doc = bank.read(args.bank)
    strict = bank.read(args.strict)
    if (strict["threshold"] != STRICT_THRESHOLD or strict["comparison"] != "strictly_less_than"
            or strict["bank"]["sha256"] != bank.sha(args.bank) or bank_doc["schema"] != bank.TYPED_SCHEMA):
        raise ValueError("Recovery requires the preserved strict V3 index and exact fingerprinted bank")
    train = {_identity(row): row for row in bank_doc["families"] if row["split"] == "train" }
    if any(row["family"] in BANNED for row in train.values()):
        raise ValueError("Protected cases cannot be used for teacher recovery")
    frozen = {_identity(row): row for row in strict["results"]}
    if set(train) != set(frozen):
        raise ValueError("Strict index and V3 train operator sets differ")
    if args.only and not set(args.only) <= train.keys():
        raise ValueError("Unknown train-only operator selector")
    args.output.mkdir(parents=True, exist_ok=True)
    program_path = args.output / "PROGRAM.json"
    program = dict(schema=SCHEMA, question="Strict FP64 recovery of V3 teacher exceptions",
                   bank=bank.pin(args.bank), strict=bank.pin(args.strict),
                   implementation=[bank.pin(Path(__file__)), bank.pin(Path(bank.__file__)),
                                   bank.pin(Path(__file__).with_name("teacher_qualification.py")),
                                   bank.pin(Path(__file__).with_name("expand_native_bank.py"))],
                   runtime=dict(python=sys.executable, version=sys.version, numpy=np.__version__, scipy=scipy_version,
                                thread_limits={key: os.getenv(key) for key in ("OMP_NUM_THREADS",
                                               "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}),
                   batch=args.batch, iterations=args.iterations, threshold=STRICT_THRESHOLD,
                   stop="strict original FP64; max_iterations; three successive iterations below 1% progress",
                   checkpoint="verify per-operator receipt and hashed strict shards; no overwrite",
                   norms="L2 residual/scaled/amplification; infinity normwise and componentwise backward error",
                   cases=sorted(train))
    if program_path.exists():
        if bank.read(program_path) != program:
            raise ValueError("Recovery program changed; use a different run path")
    else:
        bank.put(program_path, program)
    program_sha = bank.sha(program_path)
    reproduce = ["-m", "scripts.amhf_p12.recover_v3_teachers", str(args.bank), str(args.strict), str(args.output),
                 "--batch", str(args.batch), "--iterations", str(args.iterations)]
    results = {}
    qualified_paths = {
        identity: args.output / identity / "receipt.json" for identity in train
    }
    for identity, path in qualified_paths.items():
        if path.exists():
            results[identity] = _verified_receipt(path, program_sha)
    requested = set(args.only or train)
    missing = requested - results.keys()
    resume = args.output / "RESUME.json"
    _write_atomic(resume, dict(run_id=args.output.name, status="RUNNING", event="CHECKPOINTS_VERIFIED",
                              program=bank.pin(program_path), checkpoint=sorted(results),
                              inputs=program["bank"], reproduce=reproduce, next_action=reproduce))
    if missing:
        source = bank.read(bank.checked(bank_doc["source_program"]))
        geometry = bank.native_mesh(source["geometry"])
        mesh_cache = {}
        # The existing loader streams train operators in order. Never open a protected payload.
        for family in bank.load_family(args.bank, "train"):
            identity = _identity(family.record)
            if identity not in missing:
                continue
            stage = args.output / f".{identity}.{uuid4().hex}"
            stage.mkdir()
            result = _commit_family(args, stage, family, frozen[identity], geometry, mesh_cache, program_sha)
            final = qualified_paths[identity].parent
            stage.rename(final)
            results[identity] = _verified_receipt(qualified_paths[identity], program_sha)
            _write_atomic(resume, dict(run_id=args.output.name, status="RUNNING", event="OPERATOR_COMMITTED",
                                      program=bank.pin(program_path), checkpoint=sorted(results),
                                      inputs=program["bank"], reproduce=reproduce, next_action=reproduce))
            print(identity, result["counts"], f"{result['elapsed_s']:.2f} s", flush=True)
            if requested <= results.keys():
                break
    if set(results) != set(train):
        _write_atomic(resume, dict(run_id=args.output.name, status="PARTIAL", event="REQUESTED_SUBSET_COMMITTED",
                                  program=bank.pin(program_path), checkpoint=sorted(results),
                                  inputs=program["bank"], reproduce=reproduce, next_action=reproduce))
        return
    register = args.output / "RECOVERY_REGISTER.csv"
    manifest = args.output / "RECOVERY_MANIFEST.json"
    in_order = [results[identity] for identity in train]
    if not register.exists():
        temporary = register.with_name(f".{register.name}.{uuid4().hex}")
        _register(temporary, in_order)
        temporary.rename(register)
    summary = dict(schema=SCHEMA, program=bank.pin(program_path), split="train", operators=len(in_order),
                   source_counts=dict(Counter(row["source_status"] for item in in_order for row in item["rows"])),
                   statuses=dict(Counter(row["certificate"]["status"] for item in in_order for row in item["rows"])),
                   register=bank.pin(register), receipts=[bank.pin(qualified_paths[identity]) for identity in train])
    if manifest.exists():
        if bank.read(manifest) != summary:
            raise ValueError("Recovery manifest changed")
    else:
        bank.put(manifest, summary)
    _write_atomic(resume, dict(run_id=args.output.name, status="COMPLETE", event="RECOVERY_REGISTER_COMMITTED",
                              program=bank.pin(program_path), checkpoint=bank.pin(manifest),
                              inputs=program["bank"], reproduce=reproduce, next_action=None))
    print(json.dumps({key: summary[key] for key in ("source_counts", "statuses")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("strict", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch", type=int, default=MAX_RHS_BATCH)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--only", action="append", default=[])
    args = parser.parse_args()
    if not 1 <= args.batch <= MAX_RHS_BATCH or not 1 <= args.iterations <= 32:
        parser.error("Use a bounded 1–12 RHS batch and 1–32 iterations")
    recover(args)


if __name__ == "__main__":
    main()
