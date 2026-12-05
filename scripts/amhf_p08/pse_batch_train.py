"""One batched structured PSE optimization lineage on independent tetrahedral teachers."""

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
from time import perf_counter, time

import numpy as np
from scipy.linalg import cho_solve
import torch

from pse_elastic_fixture import FAMILIES, make_elastic_case
from vkm_world.representations.world0.global_mechanics import GlobalAction
from vkm_world.representations.world0.pse_schema import load_schema_checkpoint
from vkm_world.representations.world0.solver_capability import classify
from vkm_world.representations.world0.structured_pse import ResidentPSECarrier, UnifiedPhysicsPSE


def sha(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path, digest):
    if sha(path) != digest:
        raise ValueError(f"Pinned input changed: {Path(path).name}")
    return json.loads(Path(path).read_bytes())


def put(path, content):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def validate_split(plan, evaluation=False):
    roles = ("independent",) if evaluation else ("train", "dev")
    if plan["scope"] != "MANUFACTURED_TETRA_ELASTIC_MAXWELL_ONLY" or set(plan["sources"]) != set(roles):
        raise ValueError("Training may only open the registered manufactured train and development sources")
    families, carriers, seeds = set(), set(), set()
    for role in roles:
        group = plan["sources"][role]
        kinds = {row["family"] for row in group}
        if not kinds <= set(FAMILIES) or kinds & families:
            raise ValueError("Overlapping or unregistered carrier families")
        families.update(kinds)
        for row in group:
            cases = [row["seed"], *row["samples"]]
            if (not row["carrier"].startswith(f"p08:{role}:") or row["carrier"] in carriers
                    or seeds.intersection(cases) or len(set(cases)) != len(cases)):
                raise ValueError("Overlapping geometry carriers or seeds in numerical split")
            if any(not 2 <= x <= 8 for x in row["shape"]) or not 1. <= row["contrast"] <= 1e6:
                raise ValueError("Source outside registered physical contrast or geometry sizes")
            carriers.add(row["carrier"])
            seeds.update(cases)
        if plan["counts"][role] != sum(len(row["samples"]) for row in group):
            raise ValueError("Registered source totals changed")
    return families, carriers, seeds


def operator_fixture(source):
    fixture = make_elastic_case(source)
    a = fixture.binding.decoder.matrix
    if a.shape[0] > 512:
        raise ValueError("Dense low mode fixture is bounded to small independent operators")
    dense = a.toarray()
    spectrum, basis = np.linalg.eigh(dense)
    if not spectrum[0] > 0. or spectrum[-1] / spectrum[0] > 1e12:
        raise ValueError("Original manufactured SPD oracle needs a qualified spectrum")
    global_action = GlobalAction(a, classify(a), basis[:, :4])
    return fixture, dense, global_action, spectrum


def materialize_group(source):
    fixture, dense, global_action, spectrum = operator_fixture(source)
    frames, rhs, target, seeds = [], [], [], []
    for seed in source["samples"]:
        frame, r, value = fixture.sample(seed)
        if np.linalg.norm(dense @ value - r) > 5e-14 * np.linalg.norm(r):
            raise ValueError("Manufactured exact teacher differs from source operator")
        frames.append(frame)
        rhs.append(r)
        target.append(value)
        seeds.append(global_action(r, operator_sha256=fixture.binding.decoder.operator_sha256))
    return fixture, dense, spectrum, tuple(frames), np.stack(rhs), np.stack(target), np.stack(seeds)


def bank_prepare(plan, out, digest):
    validate_split(plan)
    out.mkdir(parents=True, exist_ok=False)
    output = dict(status="RUNNING", plan_sha256=digest, counts=plan["counts"], no_field_or_native_data=True,
                  split={"train": [], "dev": []})
    operator_ids = set()
    for role, cases in plan["sources"].items():
        for source in cases:
            fixture, _, spectrum, _, rhs, goals, global_seed = materialize_group(source)
            decoder = fixture.binding.decoder
            if decoder.operator_sha256 in operator_ids:
                raise ValueError("Exact operator is duplicated in the training/development plan")
            operator_ids.add(decoder.operator_sha256)
            path = out / f"{role}-{source['seed']}.npz"
            np.savez_compressed(path, rhs=rhs, target=goals, global_initial=global_seed)
            output["split"][role].append(dict(carrier=source["carrier"], operator_sha256=decoder.operator_sha256,
                                               family=source["family"], exact_data=path.name, data_sha256=sha(path),
                                               tetrahedra=len(fixture.tetra), original_dofs=len(fixture.free),
                                               block_nnz=fixture.mechanics.matrix.nnz, case_count=len(rhs),
                                               condition=float(spectrum[-1] / spectrum[0])))
    output.update(status="SCOPED_PASS", operator_count=len(operator_ids))
    put(out / "DATA_MANIFEST.json", output)


class CompatibleBatch:
    """Batched immutable graph, original FP64 energy and lift on one device."""

    def __init__(self, resources, device, model):
        fixture, a, spectrum, frames, r, target, seed = resources
        decoder = fixture.binding.decoder
        self.carrier = ResidentPSECarrier(model.schema, fixture.binding, fixture.mechanics, device=device)
        AZ = a @ decoder.protected.toarray()
        V = decoder.lift.toarray()
        Z = decoder.protected.toarray()
        Vp = V - Z @ cho_solve((decoder.lower, True), AZ.T @ V, check_finite=False)
        # Direct calculation is tied to A in the original coordinates, not graph stiffness.
        base = seed + (Z @ cho_solve((decoder.lower, True), Z.T @ (r - seed @ a.T).T, check_finite=False)).T
        remaining = r - base @ a.T
        self.prepared = self.carrier.pack(frames, remaining)
        tensor = lambda value: torch.tensor(value, dtype=torch.float64, device=device)
        self.a, self.vp, self.av = tensor(a), tensor(Vp), tensor(a @ Vp)
        self.r, self.target, self.remaining, self.base = map(tensor, (r, target, remaining, base))
        self.inv_diag = tensor(1. / np.sqrt(a.diagonal()))
        self.goals = torch.tensor([0, (len(a) - 1) // 2, len(a) - 1], device=device)
        self.spectral_condition = float(spectrum[-1] / spectrum[0])
        self.n = len(r)

    def compute(self, model, ids):
        w = model(self.carrier, self.prepared.select(ids)).to(torch.float64)
        target = self.target.index_select(0, ids)
        residual = self.r.index_select(0, ids)
        value = self.base.index_select(0, ids) + w @ self.vp.T
        residual_after = self.remaining.index_select(0, ids) - w @ self.av.T
        error = value - target
        floor = 1e-18
        normalized = lambda a, b: (a.square().sum(dim=1) / b.square().sum(dim=1).clamp_min(floor))
        working = normalized(residual_after * self.inv_diag, residual * self.inv_diag)
        original = normalized(residual_after, residual)
        energy = ((error @ self.a * error).sum(dim=1).clamp_min(0.)
                  / (target @ self.a * target).sum(dim=1).clamp_min(floor))
        goal = (error[:, self.goals] / 0.01).square().mean(dim=1)
        return dict(total=(0.45 * working + 0.45 * original + 0.10 * energy + 0.05 * goal).mean(),
                    original=original.mean(), working=working.mean(), energy=energy.mean(), goal=goal.mean(), value=value)


def verify_materialized(source, manifest, directory):
    record = next(row for row in manifest if row["carrier"] == source["carrier"])
    fixture, dense, _, spectrum = operator_fixture(source)
    path = directory / record["exact_data"]
    if (fixture.binding.decoder.operator_sha256 != record["operator_sha256"] or sha(path) != record["data_sha256"]):
        raise ValueError("Recreated numerical operator or exact teacher did not match preparation receipt")
    frames, rhs, target = zip(*(fixture.sample(seed) for seed in source["samples"]), strict=True)
    rhs, target = np.stack(rhs), np.stack(target)
    with np.load(path, allow_pickle=False) as expected:
        for key, actual in (("rhs", rhs), ("target", target)):
            if not np.allclose(expected[key], actual, rtol=2e-13, atol=1e-13):
                raise ValueError("Rebuilt independent fixture differs from frozen teacher")
        initial = expected["global_initial"]
    if initial.shape != rhs.shape or not np.isfinite(initial).all():
        raise ValueError("Frozen deterministic baseline direction is invalid")
    # The qualified spectral projection is an immutable data product. Do not
    # replace it with a new eigensolver/BLAS realization between stages.
    return fixture, dense, spectrum, tuple(frames), rhs, target, initial


def synchronized(device):
    if device == "cuda":
        torch.cuda.synchronize()


def checkpoint(path, model, lineage, epoch, optimizer=None, extra=()):
    data = dict(schema=model.schema.manifest(), signature=model.signature, model=model.state_dict(),
                lineage=lineage, epoch=epoch, **dict(extra))
    if optimizer is not None:
        data.update(optimizer=optimizer.state_dict(), cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all())
    temporary = path.with_suffix(".tmp")
    torch.save(data, temporary)
    temporary.replace(path)


def qualify(args, model):
    args.out.mkdir(parents=True, exist_ok=False)
    source = dict(carrier="p08:qualification:c04", family="skew", shape=(2, 2, 2), contrast=11., seed=200812,
                  samples=list(range(200813, 200829)))
    resources = materialize_group(source)
    batch = CompatibleBatch(resources, args.device, model)
    ids = torch.arange(batch.n, device=args.device)
    times = []
    with torch.autograd.profiler.record_function("p08_warm_resident_fwd_bwd"):
        for step in range(7):
            model.zero_grad(set_to_none=True)
            synchronized(args.device)
            start = perf_counter()
            result = batch.compute(model, ids)
            result["total"].backward()
            synchronized(args.device)
            if step >= 2:
                times.append(perf_counter() - start)
    gradient = torch.cat([x.grad.flatten() for x in model.parameters() if x.grad is not None]).cpu().numpy()
    if not np.isfinite(gradient).all() or np.linalg.norm(gradient) == 0.:
        raise ValueError("Resident backpropagation did not return meaningful finite gradients")
    value = result["value"].detach().cpu().numpy()
    source_case, a, *_ = resources
    source_decoder = source_case.binding.decoder
    original_r = batch.r.detach().cpu().numpy()
    defect = np.linalg.norm((original_r - value @ a.T) @ source_decoder.protected.toarray(), axis=1)
    scale = np.linalg.norm(original_r, axis=1)
    if np.max(defect / scale) > 2e-12:
        raise ValueError("Batched value changed the protected original work")
    dest = args.out / "ORDERED_VALUE_AND_GRADIENT.npz"
    np.savez(dest, gradient=gradient, value=value)
    put(args.out / "C04_RESIDENT_RECEIPT.json", dict(status="SCOPED_PASS", device=args.device, batch_size=batch.n,
        schema=model.signature, original_dofs=a.shape[0], condition=batch.spectral_condition,
        original_protected_work_defect=float(np.max(defect / scale)), warm_forward_backward_s=times,
        total_loss=float(result["total"].detach().cpu()), witness_sha256=sha(dest), parameter_updates=0))


def train(args, model, plan, starting):
    if args.device != "cuda" or not os.environ.get("P05_JOB_DEADLINE_UNIX_S"):
        raise ValueError("Calibration of the sole P08 candidate requires the authorized GPU executor")
    validate_split(plan)
    admission = read(args.admission, args.admission_sha)
    if admission["status"] != "AUTHORIZED_ONE_P08_PILOT" or admission["plan_sha256"] != args.plan_sha:
        raise ValueError("The prepared P08 data and pilot lack admission")
    for path, digest in admission["dependencies"].items():
        read(path, digest)
    settings = plan["settings"]
    manifest = read(args.data, args.data_sha)
    if manifest["status"] != "SCOPED_PASS" or manifest["plan_sha256"] != args.plan_sha:
        raise ValueError("Prepared teacher bank is not bound to the exact split")
    step_limit = float(os.environ["P05_JOB_DEADLINE_UNIX_S"])
    args.out.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    bank = {role: [CompatibleBatch(verify_materialized(s, manifest["split"][role], args.data.parent), args.device, model)
                   for s in sources] for role, sources in plan["sources"].items()}
    synchronized(args.device)
    setup_s = perf_counter() - started
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"])
    width = settings["batch"]

    def develop():
        model.eval()
        with torch.no_grad():
            scores = {key: [] for key in ("total", "working", "original", "energy", "goal")}
            for block in bank["dev"]:
                for indices in torch.arange(block.n, device=args.device).split(width):
                    measure = block.compute(model, indices)
                    for key in scores:
                        scores[key].append(measure[key] * len(indices))
            return {key: float(torch.stack(values).sum().cpu()) / plan["counts"]["dev"] for key, values in scores.items()}

    before = develop()
    best = before["total"]
    print(f"Initial development: {best:.8g}", flush=True)
    steps = selected = 0
    trace = []
    stagnant = 0
    lineage = starting["lineage"]
    for epoch in range(1, settings["epochs"] + 1):
        model.train()
        rng = np.random.default_rng(settings["order_seed"] + epoch)
        epoch_started = perf_counter()
        for i in rng.permutation(len(bank["train"])):
            if time() >= step_limit:
                put(args.out / "STOPPED.json", dict(status="TIMEOUT", last_complete_epoch=len(trace), steps=steps))
                return
            block = bank["train"][i]
            order = torch.tensor(rng.permutation(block.n), device=args.device)
            for indices in order.split(width):
                optimizer.zero_grad(set_to_none=True)
                block.compute(model, indices)["total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5., error_if_nonfinite=True)
                optimizer.step()
                steps += 1
        synchronized(args.device)
        optimize_s = perf_counter() - epoch_started
        dev_start = perf_counter()
        scores = develop()
        trace.append(dict(epoch=epoch, scores=scores, optimizer_steps=steps, optimizer_and_fwd_bwd_s=optimize_s,
                          dev_s=perf_counter() - dev_start))
        extra = dict(plan_sha256=args.plan_sha, initial_checkpoint_sha256=args.checkpoint_sha, optimizer_steps=steps)
        if scores["total"] < best:
            best, selected, stagnant = scores["total"], epoch, 0
            checkpoint(args.out / "SELECTED.pt", model, lineage, epoch, extra=extra)
        else:
            stagnant += 1
        checkpoint(args.out / "RESUMABLE.pt", model, lineage, epoch, optimizer=optimizer, extra=extra)
        put(args.out / "TRACE.json", trace)
        print(f"Epoch {epoch}: development {scores['total']:.8g}; optimizer steps {steps}", flush=True)
        if epoch >= settings["minimum_epochs"] and stagnant >= settings["patience"]:
            break
    weight = args.out / "SELECTED.pt"
    put(args.out / "FROZEN_P08_PILOT.json", dict(status="SCOPED_PASS" if selected else "HOLD", lineage=lineage,
        counts=plan["counts"], plan_sha256=args.plan_sha, data_sha256=args.data_sha, selected_epoch=selected,
        selected_weight_sha256=sha(weight) if selected else None, dev_initial=before, dev_best=best,
        trained_epochs=len(trace), optimizer_steps=steps, setup_graph_data_transfer_s=setup_s,
        elapsed_s=perf_counter() - started, device_reserved=torch.cuda.max_memory_reserved(),
        independent_evaluation_opened=False, native_trained_or_used=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", required=True, choices=("prepare", "qualify", "train"))
    p.add_argument("--device", required=True, choices=("cpu", "cuda"))
    p.add_argument("--out", required=True, type=Path)
    for name in ("plan", "data", "admission", "checkpoint"):
        p.add_argument(f"--{name}", type=Path)
        p.add_argument(f"--{name}-sha")
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if args.stage in {"prepare", "train"}:
        plan = read(args.plan, args.plan_sha)
        if args.stage == "prepare":
            bank_prepare(plan, args.out, args.plan_sha)
            return
    if sha(args.checkpoint) != args.checkpoint_sha:
        raise ValueError("Initial weight artifact changed")
    starting = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = UnifiedPhysicsPSE().to(args.device)
    load_schema_checkpoint(model, starting)
    if args.stage == "qualify":
        qualify(args, model)
    else:
        train(args, model, plan, starting)


if __name__ == "__main__":
    main()
