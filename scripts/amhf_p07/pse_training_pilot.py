"""Verify prepared manufactured teachers or execute one authorized PSE pilot."""

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
from time import perf_counter, time

import numpy as np
import torch

from pse_manufactured import case_state, signed_chain
from vkm_world.representations.world0.global_mechanics import GlobalAction
from vkm_world.representations.world0.pse_training import OriginalMechanicalObjective
from vkm_world.representations.world0.solver_capability import classify
from vkm_world.representations.world0.structured_pse import PhysicsStructuredEncoder


def pin(path):
    with Path(path).open("rb") as stream:
        return dict(path=str(Path(path).resolve()), sha256=file_digest(stream, "sha256").hexdigest())


def read(reference):
    actual = pin(reference["path"])
    if actual["sha256"] != reference["sha256"]:
        raise ValueError(f"{Path(reference['path']).name} changed after qualification")
    return json.loads(Path(reference["path"]).read_bytes())


def put(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def case_resources(source, device):
    binding, specs, features = signed_chain(source["nodes"], source["operator_seed"], source["family"],
                                          carrier_id=source["carrier"], depth=2)
    matrix = binding.decoder.matrix
    if matrix.shape[0] > 256:
        raise ValueError("Manufactured full-system small SPD teacher required")
    spectrum, vectors = np.linalg.eigh(matrix.toarray())
    if spectrum[0] <= 0.:
        raise ValueError("Manufactured full-system small SPD teacher required")
    capability = classify(matrix)
    global_action = GlobalAction(matrix, capability, vectors[:, :4])
    d = matrix.shape[0]
    goals = np.zeros((2, d))
    goals[0, 0] = 1.
    goals[1, -1] = 1.
    objective = OriginalMechanicalObjective(binding.decoder, goals, device=device, residual_floor=1e-12,
                                           energy_floor=1e-12, goal_scale=0.1)
    return binding, specs, features, global_action, objective


def verify_split(plan):
    if plan["source_scope"] != "MANUFACTURED_ONLY" or set(plan["splits"]) != {"train", "dev"}:
        raise ValueError("This pilot can read only frozen manufactured train and development sources")
    all_seeds, all_carriers, all_families = set(), set(), set()
    for role in ("train", "dev"):
        rows = plan["splits"][role]
        families = {row["family"] for row in rows}
        if all_families & families:
            raise ValueError("Development must use separate declared spring families")
        all_families |= families
        length = 0
        for row in rows:
            if row["carrier"] in all_carriers or not row["carrier"].startswith(f"manufactured:{role}:"):
                raise ValueError("Synthetic operator and physical address namespaces must be disjoint")
            all_carriers.add(row["carrier"])
            seeds = [row["operator_seed"], *row["case_seeds"]]
            if all_seeds.intersection(seeds) or len(seeds) != len(set(seeds)):
                raise ValueError("The manufactured operator and RHS seeds are not disjoint")
            all_seeds.update(seeds)
            length += len(row["case_seeds"])
        if length != plan["counts"][role]:
            raise ValueError("Data volume differs from the frozen training scope")


def prepare(plan, plan_ref, output):
    verify_split(plan)
    verified = {}
    seen = set()
    output.mkdir(parents=True, exist_ok=False)
    for role, sources in plan["splits"].items():
        report = []
        for source in sources:
            bound, _, features, _, _ = case_resources(source, "cpu")
            decoder = bound.decoder
            rhs, teacher = [], []
            for seed in source["case_seeds"]:
                _, r, x = case_state(bound, features, seed)
                defect = np.linalg.norm(r - decoder.matrix @ x)
                if defect > 1e-12:
                    raise ValueError("Manufactured source failed original operator compatibility")
                rhs.append(r)
                teacher.append(x)
            if decoder.operator_sha256 in seen:
                raise ValueError("Synthetic operators are numerically identical across selected sources")
            seen.add(decoder.operator_sha256)
            path = output / f"{role}_{source['operator_seed']}.npz"
            np.savez(path, residual=np.stack(rhs), teacher=np.stack(teacher))
            report.append(dict(operator=decoder.operator_sha256, owner=source["carrier"], family=source["family"],
                               case_count=len(rhs), operator_seed=source["operator_seed"], exact_cases=pin(path)))
        verified[role] = report
    put(output / "DATA_MANIFEST.json", dict(
        status="SCOPED_PASS", plan=plan_ref, sources=verified, operator_count=len(seen), counts=plan["counts"],
        state_fields="manufactured only", prior_history_authority="analytically prescribed affine memory",
        no_field_or_native_payload_opened=True, training=False,
    ))


def train(plan, plan_ref, dataset, admission, output):
    verify_split(plan)
    if len(admission["prerequisites"]) != 7 or set(admission["prerequisites"]) != {
        "OWNER", "B01", "B02", "C01", "D03", "D04", "E04",
    }:
        raise ValueError("Main fit requires the complete B/C/D/E admission evidence")
    if (admission["status"] != "AUTHORIZED_SINGLE_PSE_PILOT" or admission["plan"] != plan_ref
            or not admission["native_identity_and_useful_global_verified"]
            or not admission["independent_and_holdout_not_opened"]):
        raise ValueError("Main PSE training has no formal admission")
    for item in admission["prerequisites"].values():
        read(item)
    if not os.environ.get("P05_JOB_DEADLINE_UNIX_S") or not torch.cuda.is_available():
        raise ValueError("Main pilot requires the sole authorized GPU lease")
    if dataset["plan"] != plan_ref or dataset["status"] != "SCOPED_PASS":
        raise ValueError("Prepared teachers are not pinned to this training run")
    deadline = float(os.environ["P05_JOB_DEADLINE_UNIX_S"])
    opts = plan["training"]
    if not 8 <= opts["epochs"] <= 20 or not 1 <= opts["accumulate"] <= 64:
        raise ValueError("Pilot optimizer budget is outside the authorized design")
    free, total = torch.cuda.mem_get_info()
    if free < opts["device_cap_bytes"] + 2**30:
        raise ValueError("Insufficient live GPU budget for the registered window")
    torch.cuda.set_per_process_memory_fraction(opts["device_cap_bytes"] / total)
    torch.cuda.reset_peak_memory_stats()
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(opts["model_seed"])
    bank = {}
    for role, sources in plan["splits"].items():
        bank[role] = []
        records = {row["owner"]: row for row in dataset["sources"][role]}
        for source in sources:
            binding, specs, binder, global_action, objective = case_resources(source, "cuda")
            current = records[source["carrier"]]
            if current["operator"] != binding.decoder.operator_sha256:
                raise ValueError("Generated original operator changed from the prepared teacher")
            case_ref = current["exact_cases"]
            if pin(case_ref["path"]) != case_ref:
                raise ValueError("Prepared teacher bytes changed")
            with np.load(case_ref["path"], allow_pickle=False) as cases:
                for sample, r, x in zip(source["case_seeds"], cases["residual"], cases["teacher"], strict=True):
                    frame, reproduced, target = case_state(binding, binder, sample)
                    if not np.array_equal(reproduced, r) or not np.array_equal(target, x):
                        raise ValueError("Rebuilt state/RHS differs from the frozen manufactured teacher")
                    global_seed = global_action(r, operator_sha256=binding.decoder.operator_sha256)
                    bank[role].append((binding, objective, frame, r, x, global_seed))
    model = PhysicsStructuredEncoder(specs, edge_kind_names=("shared_physical_port",), width=16,
                                     coarse_levels=2, processor_size=1).to("cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=opts["learning_rate"])

    def loss(item):
        binding, objective, frame, residual, target, global_seed = item
        coeff = model(binding, frame, residual, global_seed=global_seed)
        return objective(coeff, residual, target, global_seed=global_seed)

    def development():
        model.eval()
        with torch.no_grad():
            return float(torch.stack([loss(item).total for item in bank["dev"]]).mean())

    before = development()
    print(f"Frozen development before training: {before:.8g}", flush=True)
    best = before
    selection = 0
    trace = []
    elapsed_start = perf_counter()
    for epoch in range(opts["epochs"]):
        model.train()
        order = np.random.default_rng(opts["order_seed"] + epoch).permutation(len(bank["train"]))
        for start in range(0, len(order), opts["accumulate"]):
            if time() >= deadline:
                put(output / "STOPPED.json", dict(status="TIME_LIMIT", complete_epochs=len(trace),
                                                   device_peak_reserved=torch.cuda.max_memory_reserved()))
                return
            batch = order[start:start + opts["accumulate"]]
            optimizer.zero_grad(set_to_none=True)
            for index in batch:
                measured = loss(bank["train"][index])
                (measured.total / len(batch)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
        score = development()
        if not np.isfinite(score):
            raise RuntimeError("Independent manufactured development objective is nonfinite")
        trace.append(dict(epoch=epoch + 1, dev=score, wall_s=perf_counter() - elapsed_start))
        print(f"Epoch {epoch + 1}: frozen development {score:.8g}", flush=True)
        if score < best:
            best, selection = score, epoch + 1
            torch.save(dict(model=model.state_dict(), epoch=selection, plan=plan_ref), output / "SELECTED.pt.tmp")
            (output / "SELECTED.pt.tmp").replace(output / "SELECTED.pt")
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch + 1,
                        torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                        plan=plan_ref), output / "RESUMABLE.pt.tmp")
        (output / "RESUMABLE.pt.tmp").replace(output / "RESUMABLE.pt")
        put(output / "TRACE.json", trace)
    put(output / "FROZEN_PILOT.json", dict(
        status="SCOPED_PASS", source_scope="manufactured independent topology and RHS", completed_epochs=len(trace),
        plan=plan_ref, dev_before=before, dev_best=best, selected_epoch=selection,
        weights=pin(output / "SELECTED.pt") if selection else None, numerical_evaluation_opened=False,
        native_learned_admission=False, gpu_peak_reserved=torch.cuda.max_memory_reserved(),
    ))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--plan-sha", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path)
    p.add_argument("--admission", type=Path)
    p.add_argument("--admission-sha")
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    plan_ref = dict(path=str(args.plan.resolve()), sha256=args.plan_sha)
    plan = read(plan_ref)
    if not args.admission:
        prepare(plan, plan_ref, args.out)
        return
    if args.data is None or args.admission_sha is None:
        p.error("A SHA-bound admission and prepared data are required for an optimizer run")
    gate = read(dict(path=str(args.admission), sha256=args.admission_sha))
    if gate["dataset"] != pin(args.data):
        raise ValueError("No approval for the supplied data")
    train(plan, plan_ref, read(gate["dataset"]), gate, args.out)


if __name__ == "__main__":
    main()
