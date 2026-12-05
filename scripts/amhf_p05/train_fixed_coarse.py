"""Train or materialize one pinned PhysicsNeMo coarse-basis candidate."""

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy import sparse
import torch

from learned_coarse import (FixedCoarseBasis, algebraic_supports, assemble_fixed_basis,
                            checked_gram, classical_directions, energy_capture, manufactured_slow_modes)
from vkm_world.representations.world0.p03_neural import SparseOperatorGraph
from vkm_world.representations.world0.solver_capability import matrix_fingerprint


def sha(path):
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def ref(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def checked(item):
    path = Path(item["path"])
    if sha(path) != item["sha256"]:
        raise ValueError(f"Pinned input changed: {path.name}")
    return path


def save_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, allow_nan=False, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def save_torch(path, value):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def norm_inf(matrix):
    return float(np.asarray(abs(matrix).sum(axis=1)).max())


def load_operator(item):
    native = sparse.load_npz(checked(item["matrix"])).tocsr()
    matrix_pin = item["matrix"]
    if (native.shape != tuple(matrix_pin["shape"]) or native.nnz != matrix_pin["nnz"]
            or matrix_fingerprint(native) != matrix_pin["matrix_digest"]):
        raise ValueError("Exact native operator does not match the pre-frozen input")
    symmetric = ((native + native.T) * 0.5).tocsr()
    defect = norm_inf(native - symmetric) / norm_inf(native)
    if defect > 32 * np.finfo(np.float64).eps:
        raise ValueError("Native asymmetry exceeds the symmetry-witness tolerance")
    d = symmetric.diagonal()
    if not np.isfinite(d).all() or np.any(d <= 0):
        raise ValueError("Cannot equilibrate a non-positive diagonal")
    scale = sparse.diags(1.0 / np.sqrt(d), format="csr")
    equilibrated = (scale @ symmetric @ scale).tocsr()
    if norm_inf(equilibrated - equilibrated.T) > 32 * np.finfo(np.float64).eps * norm_inf(equilibrated):
        raise ValueError("Congruence induced unexpected FP64 asymmetry")
    working = ((equilibrated + equilibrated.T) * 0.5).tocsr()
    working.eliminate_zeros()
    return working, defect


@dataclass
class Support:
    matrix: sparse.csr_matrix
    rows: np.ndarray
    positions: np.ndarray
    direction: np.ndarray
    _graph: object = None

    def tensors(self, device):
        if self._graph is None:
            view = SparseOperatorGraph(self.matrix, self.positions, native_dofs=self.rows)
            self._graph = view.tensors(device, torch.float32)
        return self._graph, torch.as_tensor(self.direction, dtype=torch.float32, device=device)


class NativeBank:
    def __init__(self, recipe, device):
        self.recipe = recipe
        self.device = device
        self.matrices = {}
        self.defects = {}
        self.supports = {}
        self.partitions = {}
        self.operator_carrier = {}
        self.carriers = recipe.get("carrier_partitions")
        if self.carriers is None:
            self.carriers = {"native": {
                "operators": list(recipe["operators"]), "partition_reference": recipe["partition_reference"],
                "partition_sha256": recipe["partition_sha256"], "groups": recipe["groups"],
            }}
        for carrier, partition in self.carriers.items():
            reference = partition["partition_reference"]
            rows = algebraic_supports(self.operator(reference), recipe["target_block_rows"])
            groups = [entry for group in partition["groups"].values() for entry in group]
            if sorted(groups) != list(range(len(rows))):
                raise ValueError("Frozen groups are not a disjoint partition")
            digest = hashlib.sha256(b"".join(block.astype("<i8").tobytes() for block in rows)).hexdigest()
            if digest != partition["partition_sha256"]:
                raise ValueError("Frozen support addresses changed")
            self.partitions[carrier] = rows
            for identity in partition["operators"]:
                if identity in self.operator_carrier:
                    raise ValueError("An operator has more than one canonical data partition")
                self.operator_carrier[identity] = carrier

    def rows(self, identity):
        return self.partitions[self.operator_carrier[identity]]

    def operator(self, identity):
        if identity not in self.matrices:
            operator, defect = load_operator(self.recipe["operators"][identity])
            self.matrices[identity] = operator
            self.defects[identity] = defect
        return self.matrices[identity]

    def support(self, identity, group):
        key = identity, group
        if key not in self.supports:
            rows = self.rows(identity)[group]
            matrix = self.operator(identity)[rows][:, rows]
            # Physical positions have no qualified full ALGB map. Keep neutral channels.
            self.supports[key] = Support(matrix, rows, np.zeros((len(rows), 3)),
                                         classical_directions(matrix, self.recipe["rank"]))
        return self.supports[key]

    def samples(self, split, tier):
        sample_count = self.recipe["tier_counts"][tier][split]
        split_spec = self.recipe["split"][split]
        instances = [
            (identity, group) for identity in split_spec["operators"]
            for group in self.carriers[self.operator_carrier[identity]]["groups"][
                split_spec.get("support_role", split)]
        ]
        per_instance, remainder = divmod(sample_count, len(instances))
        if per_instance < 1:
            raise ValueError("Every operator and support needs at least one sample")
        collection = []
        for index, (identity, group) in enumerate(instances):
            support = self.support(identity, group)
            process_families = split_spec["families"]
            count_for_support = per_instance + (index < remainder)
            count_for_family, family_remainder = divmod(count_for_support, len(process_families))
            counts = [count_for_family + (mode < family_remainder) for mode in range(len(process_families))]
            cases = [manufactured_slow_modes(support.matrix, count, split_spec["seed"] + index * 64 + mode,
                                             family=family)
                     for mode, (family, count) in enumerate(zip(process_families, counts, strict=True)) if count > 0]
            block = torch.as_tensor(np.concatenate(cases, axis=1), dtype=torch.float32, device=self.device)
            collection.append((support, block))
        if sum(block.shape[1] for _support, block in collection) != sample_count:
            raise AssertionError("Realized sample split differs from the frozen count")
        return collection


class SpectralSupportBank:
    """Stage already frozen operator-only training and development tasks."""

    def __init__(self, recipe, device):
        self.recipe = recipe
        self.device = device
        self.manifest = json.loads(checked(recipe["spectral_dataset"]).read_bytes())
        if (set(self.manifest["splits"]) != {"train", "dev"}
                or self.manifest["rank"] != recipe["rank"]
                or self.manifest["origin_clock_s"] != recipe["origin_clock_s"]):
            raise ValueError("Spectral bank must bind training and development only")
        rows = [item for split in self.manifest["splits"].values() for item in split]
        identities = [item["operator"] + ":" + item["support_hash"] for item in rows]
        if len(identities) != len(set(identities)):
            raise ValueError("Prepared spectral supports overlap across splits")
        if (self.manifest.get("field_observation_payloads_opened") is not False
                or self.manifest.get("native_state_payloads_opened") is not False):
            raise ValueError("Spectral bank allows operator-only and manufactured inputs")
        sample_ids = [identifier for item in rows for identifier in item["sample_ids"]]
        if len(sample_ids) != len(set(sample_ids)) or len(sample_ids) != sum(item["count"] for item in rows):
            raise ValueError("Spectral sample IDs must be disjoint across the frozen splits")
        operator_lineage = {}
        for item in rows:
            kind = item.get("source_kind")
            epoch = item.get("available_from_s")
            lineage = item.get("lineage")
            carrier = (kind, lineage)
            if (not isinstance(lineage, str) or not lineage
                    or operator_lineage.setdefault(item["operator"], carrier) != carrier):
                raise ValueError("Spectral operators must have one declared carrier lineage")
            if kind == "native":
                if (type(epoch) is not int or epoch >= recipe["origin_clock_s"]
                        or item["operator"].startswith("B24_")):
                    raise ValueError("Prepared native training operator is outside the pre-origin scope")
            elif kind != "manufactured" or epoch is not None:
                raise ValueError("Spectral source provenance is not declared")
        self.support_by_split = {}

    def samples(self, split, tier):
        results = []
        total = 0
        support_rows = {}
        for item in self.manifest["splits"][split]:
            with np.load(checked(item["payload"]), allow_pickle=False) as data:
                indices, indptr, values = (data[key] for key in ("indices", "indptr", "matrix_data"))
                rows, direction, errors = (data[key] for key in ("native_rows", "directions", "errors"))
            n = len(rows)
            if (n < 2 or rows.shape != (n,) or rows.dtype.kind not in "iu" or len(np.unique(rows)) != n
                    or np.any(rows < 0) or direction.shape != (n, self.recipe["rank"])
                    or errors.shape != (n, item["count"]) or not item["count"]
                    or not np.isfinite(direction).all() or not np.isfinite(errors).all()
                    or not np.isfinite(values).all()):
                raise ValueError("Prepared spectral support has malformed operators or mode arrays")
            digest = hashlib.sha256(rows.astype("<i8", copy=False).tobytes()).hexdigest()
            if digest != item["support_hash"]:
                raise ValueError("Prepared spectral support differs from its address manifest")
            carrier = (item["source_kind"], item["lineage"])
            support_rows.setdefault(carrier, set()).update(rows.tolist())
            matrix = sparse.csr_matrix((values, indices, indptr), shape=(n, n))
            matrix.check_format(full_check=True)
            support = Support(matrix, rows, np.zeros((n, 3)), direction)
            results.append((support, torch.as_tensor(errors, dtype=torch.float32, device=self.device)))
            total += item["count"]
        if total != self.recipe["tier_counts"][tier][split]:
            raise ValueError("Spectral split counts differ from the frozen recipe")
        # train() materializes both splits before the first optimizer update.
        # Compare actual addresses across durations, not just whole-support hashes.
        other = self.support_by_split.get("dev" if split == "train" else "train", {})
        if any(rows & other[carrier] for carrier, rows in support_rows.items() if carrier in other):
            raise ValueError("Spectral row addresses overlap between train and development on one carrier")
        self.support_by_split[split] = support_rows
        return results


def model_for(recipe, device):
    return FixedCoarseBasis(rank=recipe["rank"], width=recipe["width"],
                            processor_size=recipe["processors"],
                            protected_prefix=recipe.get("protected_prefix", 0)).to(device)


def stop_reason(started, local_seconds):
    stop_file = os.environ.get("P05_STOP_FILE")
    deadline = os.environ.get("P05_JOB_DEADLINE_UNIX_S")
    if stop_file and Path(stop_file).exists():
        return "LEASE_STOP_REQUESTED"
    if deadline and time.time() >= float(deadline):
        return "LEASE_DEADLINE_REACHED"
    if time.perf_counter() - started >= local_seconds:
        return "LOCAL_WALL_TIME_LIMIT"
    return None


def snapshot(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


@torch.no_grad()
def development(model, records, device):
    model.eval()
    total = torch.zeros((), dtype=torch.float32, device=device)
    comparison = total.clone()
    for support, modes in records:
        graph, anchors = support.tensors(device)
        total += energy_capture(graph, model(graph, anchors), modes)
        comparison += energy_capture(graph, anchors, modes)
    return float(total / len(records)), float(comparison / len(records))


def train(args, recipe, bank, wall_start):
    bounds = recipe["training"]
    if not bounds["technical_min_epochs"] <= args.epochs <= bounds["max_epochs"]:
        raise ValueError("Epoch count outside the pre-frozen execution ladder")
    torch.manual_seed(bounds["model_seed"])
    model = model_for(recipe, args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=bounds["learning_rate"],
                                  weight_decay=bounds["weight_decay"])
    start_epoch = 0
    best = None
    best_epoch = 0
    best_loss = float("inf")
    trace = []
    prior_stage = None
    checkpoint = args.output / "RESUMABLE.pt"
    recipe_sha = sha(args.recipe)
    if args.resume:
        prior = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if prior["recipe_sha256"] != recipe_sha or prior["tier"] != args.tier:
            raise ValueError("Checkpoint does not bind this frozen recipe and sample tier")
        model.load_state_dict(prior["state"])
        optimizer.load_state_dict(prior["optimizer"])
        torch.set_rng_state(prior["torch_rng"])
        if args.device.startswith("cuda"):
            torch.cuda.set_rng_state_all(prior["cuda_rng"])
        start_epoch = prior["epoch"]
        best = prior["best"]
        best_epoch = prior["best_epoch"]
        best_loss = prior["best_loss"]
        trace = prior["trace"]
        prior_stage = prior.get("prior_stage")
    elif "tier_transition" in recipe:
        transition = recipe["tier_transition"]
        prior_path = checked(transition["checkpoint"])
        prior = torch.load(prior_path, map_location="cpu", weights_only=True)
        if (prior["recipe_sha256"] != transition["recipe"]["sha256"]
                or prior["tier"] != transition["source_tier"]
                or args.tier != transition["destination_tier"]):
            raise ValueError("Checkpoint does not bind the exact interim model trained before this scale")
        model.load_state_dict(prior["state"])
        optimizer.load_state_dict(prior["optimizer"])
        torch.set_rng_state(prior["torch_rng"])
        if args.device.startswith("cuda"):
            torch.cuda.set_rng_state_all(prior["cuda_rng"])
        start_epoch = prior["epoch"]
        prior_stage = dict(checkpoint=transition["checkpoint"], recipe=transition["recipe"],
                           previous_epoch=start_epoch, previous_best_epoch=prior["best_epoch"],
                           same_architecture=True, optimizer_and_rng_continued=True)
        if "spectral_dataset" in recipe:
            prior_stage["empirical_recipe_changed"] = True

    train_cases = bank.samples("train", args.tier)
    dev_cases = bank.samples("dev", args.tier)
    if not args.resume and prior_stage is not None:
        best_loss, initial_control = development(model, dev_cases, args.device)
        if not np.isfinite([best_loss, initial_control]).all():
            raise ValueError("Initial continued model failed the expanded development gate")
        best_epoch = start_epoch
        best = snapshot(model)
        prior_stage["opening_dev_loss"] = best_loss
        prior_stage["opening_classical_dev_loss"] = initial_control
    stop = "EPOCH_LIMIT"
    for epoch in range(start_epoch, args.epochs):
        reason = stop_reason(wall_start, args.seconds)
        if reason:
            stop = reason
            break
        model.train()
        order = np.random.default_rng(bounds["sample_order_seed"] + epoch).permutation(len(train_cases))
        final_losses = []
        for index in order:
            reason = stop_reason(wall_start, args.seconds)
            if reason:
                stop = reason
                break
            support, modes = train_cases[index]
            graph, anchors = support.tensors(args.device)
            optimizer.zero_grad(set_to_none=True)
            loss = energy_capture(graph, model(graph, anchors), modes)
            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), bounds["clip"], error_if_nonfinite=True)
            optimizer.step()
            final_losses.append(loss.detach())
        if len(final_losses) < len(order):
            break
        dev_loss, dev_control = development(model, dev_cases, args.device)
        if not np.isfinite([dev_loss, dev_control]).all():
            raise ValueError("Nonfinite development result")
        if dev_loss < best_loss - bounds["min_dev_improvement"]:
            best_loss, best_epoch, best = dev_loss, epoch + 1, snapshot(model)
        record = dict(epoch=epoch + 1, train_loss=float(torch.stack(final_losses).mean()),
                      dev_loss=dev_loss, dev_equal_rank_classical_loss=dev_control,
                      last_gradient_norm=float(gradient), elapsed_s=time.perf_counter() - wall_start)
        trace.append(record)
        print(json.dumps(record), flush=True)
        save_torch(checkpoint, dict(recipe_sha256=recipe_sha, tier=args.tier, epoch=epoch + 1,
                                    state=snapshot(model), optimizer=optimizer.state_dict(),
                                    torch_rng=torch.get_rng_state(),
                                    cuda_rng=torch.cuda.get_rng_state_all() if args.device.startswith("cuda") else [],
                                    best=best, best_epoch=best_epoch, best_loss=best_loss, trace=trace,
                                    prior_stage=prior_stage))
        if epoch + 1 >= bounds["min_early_stop_epoch"] and epoch + 1 - best_epoch >= bounds["patience"]:
            stop = "PREDECLARED_DEV_PATIENCE"
            break
    if best is None or not trace:
        raise ValueError("No complete numerically valid epoch at the expanded tier")
    frozen = args.output / "FROZEN_MODEL.pt"
    save_torch(frozen, dict(recipe_sha256=recipe_sha, tier=args.tier, rank=recipe["rank"],
                            state=best, selected_epoch=best_epoch))
    payload = dict(status="SCOPED_PASS", scope="NATIVE_DERIVED_COARSE_TRAINING",
                   source=ref(Path(__file__)), recipe=ref(args.recipe), checkpoint=ref(checkpoint),
                   model=ref(frozen), stop_reason=stop, best_dev=best_loss, best_epoch=best_epoch,
                   split_counts=recipe["tier_counts"][args.tier], fresh_evaluation_opened=False,
                   field_labels_opened=False, prior_stage=prior_stage, trace=trace)
    if "spectral_dataset" in recipe:
        payload["spectral_dataset"] = recipe["spectral_dataset"]
        payload["protected_prefix"] = recipe["protected_prefix"]
        payload["new_epochs"] = [row for row in trace if prior_stage is None or row["epoch"] > prior_stage["previous_epoch"]]
    if args.device.startswith("cuda"):
        payload["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        payload["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    save_json(args.output / "TRAIN_RECEIPT.json", payload)


@torch.no_grad()
def materialize(args, recipe, bank, wall_start):
    trained = torch.load(args.model, map_location="cpu", weights_only=True)
    if trained["recipe_sha256"] != sha(args.recipe) or trained["tier"] == "technical":
        raise ValueError("Materialization needs a frozen primary-stage candidate and its exact recipe")
    model = model_for(recipe, args.device)
    model.load_state_dict(trained["state"])
    model.eval()
    matrix = bank.operator(args.identity)
    classical = []
    learned = []
    started = time.perf_counter()
    for group, rows in enumerate(bank.rows(args.identity)):
        reason = stop_reason(wall_start, args.seconds)
        if reason:
            raise TimeoutError(reason)
        support = bank.support(args.identity, group)
        graph, anchors = support.tensors(args.device)
        learned.append((rows, model(graph, anchors).double().cpu().numpy()))
        classical.append((rows, support.direction))
    graph_and_forward_s = time.perf_counter() - started
    rows = []
    for key, proposal in (("LEARNED", learned), ("CLASSICAL", classical)):
        started = time.perf_counter()
        z = assemble_fixed_basis(proposal, matrix.shape[0])
        proof = checked_gram(matrix, z)
        setup_s = time.perf_counter() - started
        basis_path = args.output / f"{key}_{args.identity}_Z.npz"
        sparse.save_npz(basis_path, z)
        evidence = {key: value for key, value in vars(proof).items() if key != "lower"}
        rows.append(dict(kind=key, basis=ref(basis_path), rank=z.shape[1], nnz=z.nnz,
                         certificate=evidence, checked_basis_setup_s=setup_s))
    result = dict(status="SCOPED_PASS", scope="FIXED_ALGEBRAIC_INVERSE_PRECONDITIONER_CANDIDATE",
                  source=ref(Path(__file__)), model=ref(args.model), recipe=ref(args.recipe),
                  operator=args.identity, matrix=recipe["operators"][args.identity]["matrix"],
                  partition_sha256=bank.carriers[bank.operator_carrier[args.identity]]["partition_sha256"],
                  symmetry_defect=bank.defects[args.identity],
                  graph_and_forward_s=graph_and_forward_s, proposals=rows,
                  immutable_basis=True, input_rhs_used=False, native_full_state_accepted=False)
    save_json(args.output / f"{args.identity}_BASIS_RECEIPT.json", result)


@torch.no_grad()
def evaluate_local(args, recipe, bank):
    trained = torch.load(args.model, map_location="cpu", weights_only=True)
    if trained["recipe_sha256"] != sha(args.recipe) or trained["tier"] == "technical":
        raise ValueError("Fresh evaluation needs a frozen primary-stage candidate and its exact recipe")
    model = model_for(recipe, args.device)
    model.load_state_dict(trained["state"])
    results = {}
    for split in ("local_eval", "local_early_eval"):
        if split not in recipe["split"]:
            continue
        modes = bank.samples(split, trained["tier"])
        learned, classical = development(model, modes, args.device)
        results[split] = dict(count=recipe["tier_counts"][trained["tier"]][split],
                              learned_relative_energy_remaining=learned,
                              classical_relative_energy_remaining=classical)
    save_json(args.output / "LOCAL_EVAL_RECEIPT.json",
              dict(status="SCOPED_PASS", scope="LOCAL_NEW_SUPPORT_AND_HALF_DT_NUMERICAL_CONTROL",
                   source=ref(Path(__file__)), model=ref(args.model), recipe=ref(args.recipe),
                   results=results, physical_admission=False, field_labels_opened=False))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "materialize", "evaluate-local"))
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--recipe-sha", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seconds", type=float, default=1800)
    parser.add_argument("--tier", choices=("technical", "base", "expanded"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--identity")
    args = parser.parse_args(argv)
    if sha(args.recipe) != args.recipe_sha:
        parser.error("Recipe SHA does not match the pre-frozen version")
    if args.mode != "train" and args.model is None:
        parser.error("Materialization and evaluation require the frozen model")
    if args.mode == "materialize" and not args.identity:
        parser.error("Materialization requires an exact operator identity")
    if not np.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("A finite positive local training budget is required")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("The requested CUDA device is unavailable")

    recipe = json.loads(args.recipe.read_bytes())
    if args.tier is None:
        args.tier = "expanded" if "tier_transition" in recipe else "base"
    if args.epochs is None:
        args.epochs = 100 if "tier_transition" in recipe else 50
    for source in recipe["sources"]:
        checked(source)
    if args.device.startswith("cuda"):
        ceiling = recipe["max_gpu_job_bytes"]
        # The host-level queue owns the lease and deducts non-Codex use separately.
        total = torch.cuda.get_device_properties(args.device).total_memory
        fraction = min(ceiling, total - recipe["windows_reserved_bytes"]) / total
        if not 0 < fraction <= 1:
            parser.error("Insufficient VRAM after the reserved desktop budget")
        torch.cuda.set_per_process_memory_fraction(fraction, args.device)
        torch.cuda.reset_peak_memory_stats(args.device)

    args.output.mkdir(parents=True, exist_ok=args.resume or args.mode != "train")
    wall_start = time.perf_counter()
    spectral = "spectral_dataset" in recipe
    if spectral and args.mode != "train":
        parser.error("Prepared spectral recipe requires separately pinned materialization or evaluation inputs")
    bank = SpectralSupportBank(recipe, args.device) if spectral else NativeBank(recipe, args.device)
    if args.mode == "train":
        train(args, recipe, bank, wall_start)
    elif args.mode == "materialize":
        materialize(args, recipe, bank, wall_start)
    else:
        evaluate_local(args, recipe, bank)


if __name__ == "__main__":
    main()
