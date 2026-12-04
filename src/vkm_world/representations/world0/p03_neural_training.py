"""Manufactured systems for the single, resumable P03 operator-correction run."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter, time

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
import torch

from .p03_neural import OperatorCorrection, SparseOperatorGraph, solve_corrected


FAMILIES = {
    "train": ("chain_variable_springs", "rectangular_spring_grid"),
    "development": ("diagonal_ladder_springs",),
    "evaluation": ("triangular_spring_grid", "anisotropic_braced_spring_grid"),
}
VERSION = "p03_manufactured_springs_v1"



@dataclass(frozen=True)
class Case:
    family: str
    operator_id: str
    rhs_id: str
    graph: SparseOperatorGraph
    rhs: np.ndarray
    reference: np.ndarray
    goal: np.ndarray


def _digest(*arrays):
    checksum = sha256()
    for array in arrays:
        value = np.ascontiguousarray(array)
        checksum.update(str(value.shape).encode())
        checksum.update(value.dtype.str.encode())
        checksum.update(value.tobytes())
    return checksum.hexdigest()


def manufactured_case(split, index, *, seed=71, min_side=4, max_side=9):
    families = FAMILIES[split]
    if min_side < 3 or max_side < min_side or index < 0:
        raise ValueError("Invalid manufactured case dimensions or index")
    family = families[index % len(families)]
    rng = np.random.default_rng(np.random.SeedSequence([seed, tuple(FAMILIES).index(split), index]))
    width = int(rng.integers(min_side, max_side + 1))
    height = 1 if family.startswith("chain") else (
        2 if family.startswith("diagonal_ladder") else int(rng.integers(min_side, max_side + 1))
    )
    x, y = np.meshgrid(np.arange(width), np.arange(height))
    positions = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size))).astype(float)
    if family == "triangular_spring_grid":
        positions[:, 0] += 0.5 * (positions[:, 1] % 2)
        positions[:, 1] *= np.sqrt(3) / 2
    if split == "evaluation":
        positions[:, :2] += rng.uniform(-0.15, 0.15, (x.size, 2))

    grid = np.arange(x.size).reshape(height, width)
    pairs = [np.column_stack((grid[:, :-1].ravel(), grid[:, 1:].ravel()))]
    directions = [1.0]
    if height > 1:
        pairs.append(np.column_stack((grid[:-1, :].ravel(), grid[1:, :].ravel())))
        directions.append(0.1 if family.startswith("anisotropic") else 1.0)
    if family.startswith(("diagonal", "triangular", "anisotropic")):
        pairs.append(np.column_stack((grid[:-1, :-1].ravel(), grid[1:, 1:].ravel())))
        directions.append(0.3 if family.startswith("anisotropic") else 1.0)
    if family.startswith("anisotropic"):
        pairs.append(np.column_stack((grid[:-1, 1:].ravel(), grid[1:, :-1].ravel())))
        directions.append(0.3)

    left, right = np.concatenate(pairs).T
    scales = np.repeat(directions, [len(edges) for edges in pairs])
    springs = scales * rng.uniform(0.15, 2.0, len(left))
    anchors = rng.uniform(0.01, 0.25, len(positions))
    rows = np.concatenate((left, right, left, right, np.arange(len(positions))))
    cols = np.concatenate((left, right, right, left, np.arange(len(positions))))
    values = np.concatenate((springs, springs, -springs, -springs, anchors))
    matrix = sparse.coo_matrix((values, (rows, cols)), shape=(len(positions),) * 2).tocsr()
    graph = SparseOperatorGraph(matrix, positions)

    px, py = positions[:, 0], positions[:, 1]
    phase = rng.uniform(0.2, 1)
    if split == "train":
        reference = np.sin(px / width * np.pi * phase) + rng.normal(0, 0.25, len(px))
    elif split == "development":
        reference = np.cos(px / width * 2 * np.pi * phase) * (1 - 0.4 * py)
    else:
        radius = (px / width - phase) ** 2 + (py / height - 0.4) ** 2
        reference = np.exp(-15 * radius) - 0.2 * np.sin(px + py)
    rhs = np.asarray(matrix @ reference)
    goal = np.asarray(y.ravel() == height - 1, dtype=float)
    goal /= goal.sum()
    operator_id = _digest(matrix.data, matrix.indices, matrix.indptr, positions)
    return Case(family, operator_id, _digest(rhs), graph, rhs, reference, goal)


def case_set(split, count, seed, min_side=4, max_side=9):
    if count < len(FAMILIES[split]):
        raise ValueError(f"{split} must cover all operator families")
    return [manufactured_case(split, i, seed=seed, min_side=min_side, max_side=max_side)
            for i in range(count)]


def _records(cases):
    return [{"family": case.family, "operator_id": case.operator_id,
             "rhs_id": case.rhs_id, "dofs": len(case.rhs), "nnz": case.graph.system.nnz}
            for case in cases]


def _atomic(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        write(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _json(path, value):
    _atomic(path, lambda p: p.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n",
                                       encoding="utf-8"))


def _sha(path):
    with open(path, "rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def _prepare_device(device, max_vram_gib=None):
    if device.type == "cuda":
        if max_vram_gib is None or max_vram_gib <= 0 or max_vram_gib > 15:
            raise ValueError("CUDA requires an explicit positive --max-vram-gib up to 15")
        gib = 1024 ** 3
        total = torch.cuda.get_device_properties(device).total_memory
        cap = min(max_vram_gib * gib, total - gib)
        if cap <= 0:
            raise RuntimeError("CUDA context does not leave 1 GiB available for Windows")
        torch.cuda.set_per_process_memory_fraction(cap / total, device)


def _dataset(args, split):
    return case_set(split, getattr(args, f"{split}_cases"), args.seed, args.min_side, args.max_side)


def _runtime_fields():
    from importlib.metadata import version

    return {package: version(package) for package in
            ("torch", "torch-geometric", "nvidia-physicsnemo", "scipy", "numpy")}


def _config(args):
    return {name: getattr(args, name) for name in (
        "seed", "min_side", "max_side", "train_cases", "development_cases", "evaluation_cases",
        "width", "processor_size", "batch_size", "learning_rate")}


def training_manifest(args):
    train = _dataset(args, "train")
    development = _dataset(args, "development")
    manifest = {
        "generator": VERSION,
        "config": _config(args),
        "train": _records(train),
        "development": _records(development),
        "evaluation": {"opening": "after checkpoint freeze", "families": FAMILIES["evaluation"]},
        "provenance": "manufactured springs, zero historical and field labels",
    }
    _assert_disjoint(manifest["train"], manifest["development"])
    return manifest, train, development


def prepare_dataset(args):
    """G04 produces a single immutable train/development payload and its manifest."""
    output = args.output.resolve()
    data_path = output.parent / "TRAINING_DATA.npz"
    if output.exists() or data_path.exists():
        raise FileExistsError("Use the existing G04 dataset or a new campaign directory")
    manifest, train, development = training_manifest(args)
    payload = {}
    for split, cases in (("train", train), ("development", development)):
        for i, case in enumerate(cases):
            key = f"{split}_{i}_"
            graph = case.graph
            for name in ("data", "indices", "indptr"):
                payload[key + name] = getattr(graph.system, name)
            payload[key + "positions"] = graph.positions
            payload[key + "rhs"] = case.rhs
            payload[key + "reference"] = case.reference
            payload[key + "goal"] = case.goal

    def write(path):
        with path.open("wb") as handle:
            np.savez(handle, **payload)

    _atomic(data_path, write)
    manifest["data"] = {"name": data_path.name, "sha256": _sha(data_path)}
    _json(output, manifest)
    return manifest, train, development


def load_training_dataset(manifest_path):
    """Restore only the independently prepared train/development case inputs."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    data_info = manifest["data"]
    if data_info["name"] != "TRAINING_DATA.npz" or manifest["generator"] != VERSION:
        raise RuntimeError("Unknown manufactured training data format")
    data_path = manifest_path.parent / data_info["name"]
    if _sha(data_path) != data_info["sha256"]:
        raise RuntimeError("Manufactured training data hash mismatch")
    _assert_disjoint(manifest["train"], manifest["development"])
    groups = []
    with np.load(data_path, allow_pickle=False) as data:
        for split in ("train", "development"):
            cases = []
            for i, record in enumerate(manifest[split]):
                key = f"{split}_{i}_"
                size = record["dofs"]
                positions = data[key + "positions"]
                rhs = data[key + "rhs"]
                entries = tuple(data[key + name] for name in ("data", "indices", "indptr"))
                if _digest(*entries, positions) != record["operator_id"] or _digest(rhs) != record["rhs_id"]:
                    raise RuntimeError("Manufactured system identity mismatch")
                system = sparse.csr_matrix(entries, shape=(size, size))
                graph = SparseOperatorGraph(system, positions)
                cases.append(Case(record["family"], record["operator_id"], record["rhs_id"],
                                  graph, rhs, data[key + "reference"], data[key + "goal"]))
            groups.append(cases)
    return manifest, *groups


def _assert_disjoint(*record_groups):
    for key in ("family", "operator_id", "rhs_id"):
        seen = set()
        for group in record_groups:
            local = {record[key] for record in group}
            if seen & local:
                raise RuntimeError(f"Data split overlap on {key}")
            seen.update(local)


def _tensor_case(case, device):
    graph = case.graph.tensors(device)
    rhs = torch.as_tensor(case.rhs, device=device, dtype=torch.float32)
    return graph, rhs


def _loss(model, graph, rhs):
    correction = model(graph, rhs)
    residual = rhs - torch.sparse.mm(graph.system, correction[:, None]).flatten()
    return residual.square().sum() / rhs.square().sum().clamp_min(torch.finfo(rhs.dtype).tiny)


def _save_checkpoint(path, model, optimizer, generator, epoch, best, manifest_sha, config,
                     device, metrics, runtime):
    value = {"generator": VERSION, "epoch": epoch, "manifest_sha256": manifest_sha,
             "config": config, "best_development": best, "model": model.state_dict(),
             "optimizer": optimizer.state_dict(), "numpy_rng": generator.bit_generator.state,
             "torch_rng": torch.get_rng_state(), "metrics": metrics,
             "runtime": runtime,
             "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}
    _atomic(path, lambda p: torch.save(value, p))


def _stop_reason():
    stop_file = os.environ.get("P03_STOP_FILE")
    deadline = os.environ.get("P03_JOB_DEADLINE_UNIX_S")
    if stop_file and Path(stop_file).is_file():
        return "stop requested by P03 queue"
    if deadline and time() >= float(deadline) - 5.0:
        return "P03 queue deadline"
    return None


def train(args):
    device = torch.device(args.device)
    _prepare_device(device, args.max_vram_gib)
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        raise ValueError("Positive epochs, batch size and learning rate required")
    root = args.output.resolve()
    manifest_path = root / "TRAINING_MANIFEST.json"
    if (root / "EVALUATION_METRICS.json").exists():
        raise FileExistsError("Independent evaluation is complete for this frozen campaign")
    if (root / "FROZEN_MODEL.json").exists():
        raise FileExistsError("The campaign has already frozen its trained model")
    manifest, train_cases, development = load_training_dataset(manifest_path)
    manifest_sha = _sha(manifest_path)
    config = _config(args)
    if config != manifest["config"]:
        raise RuntimeError("Training must reuse the prepared G04 configuration")
    if not args.resume and (root / "LAST.pt").exists():
        raise FileExistsError("Use --resume only with the original training configuration")
    runtime = _runtime_fields()

    torch.manual_seed(args.seed)
    model = OperatorCorrection(args.width, args.processor_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    generator = np.random.default_rng(args.seed)
    best = float("inf")
    first = 0
    metrics = []
    if args.resume:
        receipt = torch.load(root / "LAST.pt", map_location="cpu", weights_only=True)
        if (receipt["generator"] != VERSION or receipt["manifest_sha256"] != manifest_sha
                or receipt["config"] != config or receipt["runtime"] != runtime):
            raise RuntimeError("Cannot resume a different operator, runtime or model configuration")
        if (receipt["cuda_rng"] is None) != (device.type != "cuda"):
            raise RuntimeError("Cannot resume on a different device type")
        model.load_state_dict(receipt["model"])
        optimizer.load_state_dict(receipt["optimizer"])
        generator.bit_generator.state = receipt["numpy_rng"]
        torch.set_rng_state(receipt["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(receipt["cuda_rng"], device)
        first = receipt["epoch"]
        best = receipt["best_development"]
        metrics = receipt["metrics"]
    if first >= args.epochs:
        raise ValueError("Target epoch must be later than the checkpoint")

    def stop_if_requested(last_epoch):
        reason = _stop_reason()
        if reason is None:
            return False
        _json(root / "TRAINING_STOP.json", {"reason": reason, "last_complete_epoch": last_epoch,
                                          "requested_epoch": args.epochs})
        print(reason, flush=True)
        return True

    for epoch in range(first + 1, args.epochs + 1):
        started = perf_counter()
        model.train()
        order = generator.permutation(len(train_cases))
        train_losses = []
        for offset in range(0, len(order), args.batch_size):
            if stop_if_requested(epoch - 1):
                return
            batch = order[offset:offset + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            for index in batch:
                loss = _loss(model, *_tensor_case(train_cases[index], device))
                (loss / len(batch)).backward()
                train_losses.append(loss.detach())
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0, error_if_nonfinite=True)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            development_loss = float(torch.stack([
                _loss(model, *_tensor_case(case, device)) for case in development
            ]).mean())
            train_loss = float(torch.stack(train_losses).mean())
        if not np.isfinite([train_loss, development_loss]).all():
            raise RuntimeError("Nonfinite training/development loss")
        metrics.append({"epoch": epoch, "train_loss": train_loss,
                        "development_loss": development_loss, "elapsed_s": perf_counter() - started,
                        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None})
        if development_loss < best:
            best = development_loss
            _save_checkpoint(root / "BEST.pt", model, optimizer, generator, epoch, best,
                             manifest_sha, config, device, metrics, runtime)
        _save_checkpoint(root / "LAST.pt", model, optimizer, generator, epoch, best,
                         manifest_sha, config, device, metrics, runtime)
        _json(root / "TRAINING_METRICS.json", metrics)
        print(json.dumps(metrics[-1]), flush=True)
    (root / "TRAINING_STOP.json").unlink(missing_ok=True)
    _json(root / "FROZEN_MODEL.json", {
        "checkpoint": "BEST.pt", "sha256": _sha(root / "BEST.pt"),
        "training_manifest_sha256": manifest_sha, "status": "frozen using development only",
        "last_epoch": args.epochs, "runtime": runtime, "device": str(device)
    })


def _relative_metrics(case, solution):
    error = solution - case.reference
    system = case.graph.system
    energy_reference = case.reference @ (system @ case.reference)
    return {
        "relative_residual": float(np.linalg.norm(case.rhs - system @ solution) / np.linalg.norm(case.rhs)),
        "relative_solution_error": float(np.linalg.norm(error) / np.linalg.norm(case.reference)),
        "relative_energy_error": float(np.sqrt(max(error @ (system @ error), 0.0) / energy_reference)),
        "goal_error": float(abs(case.goal @ error)),
    }


def evaluate(args):
    device = torch.device(args.device)
    _prepare_device(device, args.max_vram_gib)
    root = args.output.resolve()
    if (root / "EVALUATION_METRICS.json").exists():
        raise FileExistsError("Independent evaluation is already complete")
    freeze_path = root / "FROZEN_MODEL.json"
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    checkpoint_path = root / "BEST.pt"
    manifest_path = root / "TRAINING_MANIFEST.json"
    if (_sha(checkpoint_path) != freeze["sha256"]
            or _sha(manifest_path) != freeze["training_manifest_sha256"]):
        raise RuntimeError("Frozen weights or training manifest have changed")
    receipt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if receipt["generator"] != VERSION or receipt["manifest_sha256"] != _sha(manifest_path):
        raise RuntimeError("Frozen weights do not bind the manufactured training inputs")
    config = receipt["config"]
    evaluation = case_set("evaluation", config["evaluation_cases"], config["seed"],
                          config["min_side"], config["max_side"])
    _assert_disjoint(manifest["train"], manifest["development"], _records(evaluation))
    model = OperatorCorrection(config["width"], config["processor_size"]).to(device)
    model.load_state_dict(receipt["model"])
    model.eval()
    rows = []
    for case in evaluation:
        graph = case.graph
        started = perf_counter()
        direct = splu(graph.system.tocsc())
        factor_s = perf_counter() - started
        started = perf_counter()
        solution = direct.solve(case.rhs)
        direct_s = perf_counter() - started
        rows.append({"operator_id": case.operator_id, "rhs_id": case.rhs_id, "route": "direct",
                     "family": case.family, "elapsed_s": factor_s + direct_s,
                     "factor_s": factor_s, "factor_reuse_s": direct_s,
                     "iterations": 0, "fallback": False, **_relative_metrics(case, solution)})
        for route in ("classical", "coarse", "hybrid", "hybrid_global_ablation"):
            model.global_action = route != "hybrid_global_ablation"
            if route == "classical":
                propose = None
            elif route == "coarse":
                support = graph.tensors(device)
                def propose(residual):
                    residual = torch.as_tensor(residual, device=device, dtype=torch.float32)
                    return support.global_action(residual[:, None]).flatten().cpu().double().numpy()
            else:
                def propose(residual):
                    return model.propose(graph, residual)
            corrected = solve_corrected(graph, case.rhs, propose=propose)
            rows.append({"operator_id": case.operator_id, "rhs_id": case.rhs_id,
                         "family": case.family, "route": route,
                         "elapsed_s": corrected.elapsed_s, "iterations": corrected.iterations,
                         "fallback": corrected.fallback, "warm_start_before": corrected.warm_start.before,
                         "warm_start_after": corrected.warm_start.after,
                         "warm_start_reason": corrected.warm_start.reason,
                         **_relative_metrics(case, corrected.value)})
    if max(row["relative_residual"] for row in rows) > 1e-10:
        raise RuntimeError("Routes must meet the same original-system acceptance tolerance")
    destination = root / "EVALUATION_METRICS.json"
    _json(destination, {"model_sha256": freeze["sha256"], "evaluation": _records(evaluation),
                        "runtime": _runtime_fields(), "device": str(device),
                        "rows": rows,
                        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None})
    print(destination, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("manifest", "train", "evaluate"):
        subparser = subparsers.add_parser(command)
        subparser.add_argument("--output", type=Path, required=True)
        if command in ("manifest", "train"):
            subparser.add_argument("--seed", type=int, default=71)
            subparser.add_argument("--min-side", type=int, default=4)
            subparser.add_argument("--max-side", type=int, default=9)
            subparser.add_argument("--train-cases", type=int, default=96)
            subparser.add_argument("--development-cases", type=int, default=24)
            subparser.add_argument("--evaluation-cases", type=int, default=24)
            subparser.add_argument("--width", type=int, default=32)
            subparser.add_argument("--processor-size", type=int, default=2)
            subparser.add_argument("--batch-size", type=int, default=8)
            subparser.add_argument("--learning-rate", type=float, default=0.001)
        if command != "manifest":
            subparser.add_argument("--device", default="cpu")
            subparser.add_argument("--max-vram-gib", type=float)
        if command == "train":
            subparser.add_argument("--epochs", type=int, default=12)
            subparser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "train":
        train(args)
    elif args.command == "evaluate":
        evaluate(args)
    else:
        prepare_dataset(args)


if __name__ == "__main__":
    main()
