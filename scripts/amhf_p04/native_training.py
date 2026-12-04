"""P04 BiStride correction on disjoint principal supports of the actual B23 operator."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy import sparse
from scipy.linalg import norm
from scipy.sparse.csgraph import reverse_cuthill_mckee


ORIGIN_2004 = 2240589600
FAMILIES = {
    "train": ("localized_taper", "rough_signed", "jacobi_blended"),
    "development": ("smooth_fourier", "alternating_patches"),
    "evaluation": ("held_low_band", "separated_poles", "long_and_rough"),
}
ARCH = {"width": 16, "processor_size": 1}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ref(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha(path)}


def checked(reference):
    path = Path(reference["path"])
    if sha(path) != reference["sha256"]:
        raise ValueError(f"{path.name} hash changed from manifest")
    return path


def array_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(value, out, indent=2, allow_nan=False)
        out.write("\n")


def operator(dataset):
    a = sparse.load_npz(checked(dataset["operator"])).tocsr()
    if (
        list(a.shape) != dataset["shape"] or a.nnz != dataset["nnz"] or a.dtype != np.float64
        or np.any(a.diagonal() <= 0) or not np.isfinite(a.data).all()
    ):
        raise ValueError("Native matrix no longer matches the admitted CSR")
    return a


def read_dataset(path):
    package = json.loads(path.read_bytes())
    if (
        package.get("schema") != "amhf.p04.native-numerical/1" or package.get("clock_s") != ORIGIN_2004
        or package.get("physical_activity") != "manufactured_algebraic_only"
        or package.get("source_program", {}).get("sha256") != sha(__file__)
    ):
        raise ValueError("A frozen P04 native numerical dataset is required")
    with np.load(checked(package["supports"]), allow_pickle=False) as arrays:
        ordering, offsets = arrays["ordering"], arrays["offsets"]
    sizes = [len(package["groups"][role]) for role in FAMILIES]
    all_groups = sorted(group for groups in package["groups"].values() for group in groups)
    if (
        ordering.shape != (package["shape"][0],) or len(np.unique(ordering)) != len(ordering)
        or ordering.min() != 0 or ordering.max() != len(ordering) - 1
        or offsets[0] != 0 or offsets[-1] != len(ordering) or min(sizes) < 1
        or all_groups != list(range(len(offsets) - 1))
    ):
        raise ValueError("Disjoint principal-support binding failed")
    seen = set()
    for role, cases in package["cases"].items():
        for case in cases:
            if (
                case["seed"] in seen or case["group"] not in package["groups"][role]
                or case["family"] not in FAMILIES[role]
            ):
                raise ValueError("Training, development and evaluation domains overlap")
            seen.add(case["seed"])
    return package, ordering, offsets


def manufactured(matrix, family, seed):
    """Construct an algebraically admissible error e and exact rhs=Ae."""
    rng = np.random.default_rng(seed)
    n = matrix.shape[0]
    coordinates = np.arange(n, dtype=np.float64) / (n - 1)
    rough = rng.standard_normal(n)
    diagonal = matrix.diagonal()
    angle = rng.uniform(0, 2 * np.pi)
    wave = np.sin(2 * np.pi * rng.integers(1, 5) * coordinates + angle)
    center = rng.uniform(0.15, 0.85)
    local = np.exp(-((coordinates - center) / rng.uniform(0.02, 0.12)) ** 2)
    if family == "localized_taper":
        direction, sweeps = local * (wave + 0.2 * rough), 0
    elif family == "rough_signed":
        direction, sweeps = np.sign(rough) * (1.0 + local), 0
    elif family == "jacobi_blended":
        direction, sweeps = wave + 0.5 * rough, 3
    elif family == "smooth_fourier":
        direction, sweeps = local * np.cos(4 * np.pi * coordinates + angle), 5
    elif family == "alternating_patches":
        direction, sweeps = np.sign(wave) * np.abs(rough), 2
    elif family == "held_low_band":
        direction, sweeps = np.cos(np.pi * coordinates + angle) + 0.1 * rough, 12
    elif family == "separated_poles":
        direction, sweeps = local - np.roll(local, n // 2), 8
    elif family == "long_and_rough":
        direction, sweeps = wave + 0.12 * np.sign(rough) * (1.0 - local), 6
    else:
        raise ValueError(f"Unknown numerical family {family}")
    solution = direction / np.sqrt(diagonal)
    if sweeps:
        row_bound = np.max(np.asarray(abs(matrix).sum(axis=1)).ravel() / diagonal)
        for _ in range(sweeps):
            solution -= (0.8 / row_bound) * (matrix @ solution) / diagonal
    scaled_norm = norm(solution) / np.sqrt(n)
    if not scaled_norm > 0 or not np.isfinite(scaled_norm):
        raise ValueError("Degenerate generated numerical reference")
    solution *= rng.uniform(0.5, 2.0) / scaled_norm
    return matrix @ solution, solution


def prepare(args):
    if min(args.group_rows, args.train_cases, args.dev_cases, args.eval_cases, args.full_cases) < 1:
        raise ValueError("Positive bounded case counts and support width required")
    binding = json.loads(args.binding.read_bytes())
    if (
        binding.get("task") != "D01" or binding.get("status") != "SCOPED_PASS"
        or binding.get("clock_s") != ORIGIN_2004
        or binding.get("classification") != "SPD_QUALIFIED_ADOPTED_CHOLESKY_SCOPE"
        or not binding.get("no_post_origin_archive_fields_loaded")
        or binding.get("train_actual_origin_rhs_or_successor") is not False
    ):
        raise ValueError("Training accepts only the qualified pre-origin B23 support")
    descriptor = binding["outputs"]["A_NATIVE_CSR"]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    matrix = operator({"operator": descriptor, "shape": descriptor["shape"], "nnz": descriptor["nnz"]})
    ordering = reverse_cuthill_mckee(matrix, symmetric_mode=True).astype(np.int64)
    groups_n = min(len(ordering) // 2, max(5, int(np.ceil(len(ordering) / args.group_rows))))
    if groups_n < 5:
        raise ValueError("Operator too small for disjoint support and family groups")
    offsets = np.linspace(0, len(ordering), groups_n + 1, dtype=np.int64)
    partitions = np.random.default_rng(args.seed).permutation(groups_n)
    count_val = max(1, groups_n // 6)
    groups = {"train": partitions[2 * count_val:].tolist(),
              "development": partitions[:count_val].tolist(),
              "evaluation": partitions[count_val:2 * count_val].tolist()}
    cases = {}
    counts = {"train": args.train_cases, "development": args.dev_cases, "evaluation": args.eval_cases}
    for axis, (role, families) in enumerate(FAMILIES.items()):
        group_ids = groups[role]
        cases[role] = [
            {"group": group_ids[i % len(group_ids)], "family": families[(i + i // len(group_ids)) % len(families)],
             "seed": args.seed + 10_000 * (axis + 1) + i}
            for i in range(counts[role])
        ]
    x = cases["train"][0]
    ix = ordering[offsets[x["group"]]:offsets[x["group"] + 1]]
    sample = matrix[ix][:, ix]
    rhs, exact = manufactured(sample, x["family"], x["seed"])
    np.savez(output / "SUPPORTS.npz", ordering=ordering, offsets=offsets)
    dataset = {
        "schema": "amhf.p04.native-numerical/1", "task": "G44", "status": "SCOPED_PASS",
        "scope": "same native operator, disjoint principal supports and generator families",
        "source_program": ref(__file__), "D01": ref(args.binding),
        "operator": ref(descriptor["path"]), "matrix_digest_d01": descriptor["matrix_digest"],
        "clock_s": ORIGIN_2004, "dt_s": binding["dt_s"], "shape": list(matrix.shape), "nnz": matrix.nnz,
        "supports": ref(output / "SUPPORTS.npz"), "groups": groups, "cases": cases,
        "scope_inference_full_native_algebraic": True, "physical_activity": "manufactured_algebraic_only",
        "evidence_train_probe": {"dofs": len(ix), "known_e_sha256": array_sha(exact),
                                 "rhs_sha256": array_sha(rhs), "finite": bool(np.isfinite(rhs).all())},
        "full_eval_seeds": [args.seed + 100_000 + i for i in range(args.full_cases)],
        "evaluation_outputs_opened": False, "actual_case_rhs_or_reference_opened": False,
        "post_origin_data_read": False, "field_labels": False, "normalization": "fixed built-in per sample",
        "system_numeric_scope": "actual B23 single-operator numerical generalization",
        "native_widths": np.diff(offsets).tolist(),
    }
    if not dataset["evidence_train_probe"]["finite"]:
        raise ValueError("Nonfinite numerical dataset probe")
    write_json(output / "DATASET.json", dataset)
    return {"task": "G44", "dataset": ref(output / "DATASET.json"), "cases": counts,
            "supports": len(offsets) - 1, "full_size": matrix.shape[0]}


def imports():
    import torch
    from vkm_world.representations.world0 import p03_neural
    return torch, p03_neural


class Banks:
    """Lazily bind and cache fixed native principal graphs in numerical row order."""
    def __init__(self, dataset_path, device):
        self.dataset, self.ordering, self.offsets = read_dataset(dataset_path)
        self.matrix = operator(self.dataset)
        self.device = device
        self.torch, self.module = imports()
        self.cache = {}
        self.samples = {}

    def indices(self, group):
        return self.ordering[self.offsets[group]:self.offsets[group + 1]]

    def support(self, group):
        if group not in self.cache:
            rows = self.indices(group)
            local = self.matrix[rows][:, rows]
            # Missing physical positions are left as neutral graph channels.
            graph = self.module.SparseOperatorGraph(local, np.zeros((len(rows), 3)),
                                                   native_dofs=rows, native_size=self.matrix.shape[0])
            self.cache[group] = (local, graph.tensors(self.device, self.torch.float32))
        return self.cache[group]

    def materialize(self, case):
        if case["seed"] in self.samples:
            return self.samples[case["seed"]]
        matrix, graph = self.support(case["group"])
        rhs, expected = manufactured(matrix, case["family"], case["seed"])
        rhs = self.torch.as_tensor(rhs, dtype=self.torch.float32, device=self.device)
        expected = self.torch.as_tensor(expected, dtype=self.torch.float32, device=self.device)
        self.samples[case["seed"]] = graph, rhs, expected
        return self.samples[case["seed"]]


def objective(model, graph, rhs, expected, torch):
    estimate = model(graph, rhs)
    error = (estimate - expected).reshape(-1, 1)
    a_error = torch.sparse.mm(graph.system, error)
    normalized_residual = a_error.square().sum() / rhs.square().sum().clamp_min(1e-20)
    normalized_energy = (error * a_error).sum() / (expected * rhs).sum().clamp_min(1e-20)
    normalized_state = error.square().sum() / expected.square().sum().clamp_min(1e-20)
    return 0.3 * normalized_residual + normalized_energy + 0.2 * normalized_state


def sync(torch, device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def stop():
    marker = os.environ.get("P04_STOP_FILE")
    deadline = os.environ.get("P04_JOB_DEADLINE_UNIX_S")
    return ((marker is not None and Path(marker).exists())
            or (deadline is not None and time.time() >= float(deadline)))


def atomic_save(path, document, torch):
    temporary = path.with_suffix(".temporary")
    torch.save(document, temporary)
    temporary.replace(path)


def graph_smoke(args):
    started = time.perf_counter()
    torch, module = imports()
    device = torch.device(args.device)
    torch.manual_seed(20261204)
    bank = Banks(args.dataset, device)
    model = module.OperatorCorrection(**ARCH).to(device)
    case = bank.dataset["cases"]["train"][0]
    graph, rhs, exact = bank.materialize(case)
    loss = objective(model, graph, rhs, exact, torch)
    loss.backward()
    if not torch.isfinite(loss) or not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
        raise RuntimeError("PhysicsNeMo graph forward/backward is nonfinite")
    sync(torch, device)
    result = {
        "task": "G45", "status": "SCOPED_PASS",
        "scope": "actual B23 principal-block graph and full-space disjoint embedding",
        "device": str(device), "torch": torch.__version__, "physicsnemo": package_version("nvidia-physicsnemo"),
        "full_shape": list(bank.matrix.shape), "full_nnz": bank.matrix.nnz,
        "sample_support_dofs": len(rhs), "sample_support_edges": graph.edges.shape[1],
        "sample_loss": float(loss.detach().item()), "graph_scope": "algebraic, no physical labels",
        "fit_updates": 0, "dataset": ref(args.dataset), "graph_source": ref(module.__file__),
        "architecture": ARCH, "elapsed_s": time.perf_counter() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    return result


def package_version(name):
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version(name)
    except PackageNotFoundError:
        return "UNKNOWN"


def train(args):
    if args.epochs < 1:
        raise ValueError("At least one complete bounded training epoch required")
    begin = time.perf_counter()
    output = args.output.resolve()
    torch, module = imports()
    device = torch.device(args.device)
    bank = Banks(args.dataset, device)
    train_cases = bank.dataset["cases"]["train"]
    dev_cases = bank.dataset["cases"]["development"]
    data_ref = ref(args.dataset)
    source = ref(__file__)
    output.mkdir(parents=True, exist_ok=args.resume)
    torch.manual_seed(77404)
    random = np.random.default_rng(77404)
    model = module.OperatorCorrection(**ARCH).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
    last_path = output / "LAST.pt"
    best_path = output / "BEST.pt"
    frozen_path = output / "MODEL_FROZEN.json"
    if frozen_path.exists():
        raise FileExistsError("One registered model candidate is already frozen")
    best_loss, best_epoch, first, history = float("inf"), 0, 1, []
    if args.resume:
        previous = torch.load(last_path, map_location="cpu", weights_only=True)
        if (previous["dataset_sha256"] != data_ref["sha256"] or previous["script_sha256"] != source["sha256"]
            or previous["architecture"] != ARCH):
            raise ValueError("Resume requires the exact pinned program and dataset")
        model.load_state_dict(previous["model"])
        optimizer.load_state_dict(previous["optimizer"])
        torch.random.set_rng_state(previous["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(previous["gpu_rng"], device)
        random.bit_generator.state = previous["numpy_rng"]
        history = previous["history"]
        best_loss, best_epoch, first = previous["best_loss"], previous["best_epoch"], previous["epoch"] + 1

    for epoch in range(first, args.epochs + 1):
        start = time.perf_counter()
        model.train()
        spent = []
        for index in random.permutation(len(train_cases)):
            if stop():
                break
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model, *bank.materialize(train_cases[index]), torch)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()
            spent.append(loss.detach())
        if len(spent) != len(train_cases):
            break
        model.eval()
        with torch.no_grad():
            development = torch.stack([objective(model, *bank.materialize(case), torch) for case in dev_cases])
        dev_loss = float(development.mean().item())
        if not np.isfinite(dev_loss):
            raise RuntimeError("Nonfinite development score")
        improved = dev_loss < best_loss
        if improved:
            best_loss, best_epoch = dev_loss, epoch
        sync(torch, device)
        history.append({"epoch": epoch, "train_loss": float(torch.stack(spent).mean().item()),
                        "development_loss": dev_loss, "elapsed_s": time.perf_counter() - start})
        checkpoint = {
            "epoch": epoch, "architecture": ARCH, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "cpu_rng": torch.random.get_rng_state(), "gpu_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            "numpy_rng": random.bit_generator.state, "dataset_sha256": data_ref["sha256"],
            "script_sha256": source["sha256"], "best_loss": best_loss, "best_epoch": best_epoch, "history": history,
        }
        atomic_save(last_path, checkpoint, torch)
        if improved:
            atomic_save(best_path, checkpoint, torch)
        print(json.dumps(history[-1]), flush=True)
        if epoch - best_epoch >= 3:
            break
    if not best_path.exists():
        raise RuntimeError("No complete epoch available for frozen checkpoint")
    checkpoint = torch.load(best_path, map_location="cpu", weights_only=True)
    if checkpoint["epoch"] != best_epoch or checkpoint["dataset_sha256"] != data_ref["sha256"]:
        raise ValueError("Best checkpoint readback failed")
    result = {"task": "G46", "status": "SCOPED_PASS", "scope": "pre-origin exact B23 numerical supports only",
              "dataset": data_ref, "source": source, "graph_source": ref(module.__file__),
              "architecture": ARCH, "best_checkpoint": ref(best_path), "resume_checkpoint": ref(last_path),
              "epochs": history, "best_epoch": best_epoch, "best_development_loss": best_loss,
              "training_s": time.perf_counter() - begin, "train_cases": len(train_cases),
              "development_cases": len(dev_cases), "evaluation_generated_or_scored": False,
              "physical_state_altered": False, "stopped": bool(stop()), "device": str(device)}
    write_json(frozen_path, result)
    return result


def metrics(matrix, rhs, value, exact):
    error = value - exact
    norm_energy = max(0.0, float(error @ (matrix @ error))) / float(exact @ (matrix @ exact))
    return {"relative_residual": float(norm(rhs - matrix @ value) / norm(rhs)),
            "relative_energy_error": float(np.sqrt(norm_energy)),
            "relative_solution_error": float(norm(error) / norm(exact))}


def safe_warm(device_a, rhs, correction, torch):
    """Energy descent with the actual FP64 sparse action and true residual."""
    action = torch.sparse.mm(device_a, correction)
    numerator = (rhs * correction).sum()
    denominator = (correction * action).sum()
    if not (torch.isfinite(numerator) and torch.isfinite(denominator)) or min(numerator, denominator) <= 0:
        return torch.zeros_like(rhs), False
    alpha = min(1.0, float((numerator / denominator).item()))
    if torch.linalg.vector_norm(rhs - alpha * action) >= torch.linalg.vector_norm(rhs):
        return torch.zeros_like(rhs), False
    return alpha * correction, True


def evaluate(args):
    begin = time.perf_counter()
    frozen = json.loads(args.frozen.read_bytes())
    if (frozen["task"] != "G46" or frozen["status"] != "SCOPED_PASS" or frozen["evaluation_generated_or_scored"]
        or checked(frozen["source"]) != Path(__file__).resolve()):
        raise ValueError("Evaluation requires a frozen no-holdout-access model")
    destination = args.output.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    torch, module = imports()
    if checked(frozen["graph_source"]) != Path(module.__file__).resolve():
        raise ValueError("Frozen graph implementation changed")
    device = torch.device(args.device)
    bank = Banks(checked(frozen["dataset"]), device)
    checkpoint = torch.load(checked(frozen["best_checkpoint"]), map_location="cpu", weights_only=True)
    if checkpoint["dataset_sha256"] != frozen["dataset"]["sha256"]:
        raise ValueError("Checkpoint is from a different numerical dataset")
    model = module.OperatorCorrection(**ARCH).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    local_rows = []
    with torch.no_grad():
        for case in bank.dataset["cases"]["evaluation"]:
            local, graph = bank.support(case["group"])
            rhs, exact = manufactured(local, case["family"], case["seed"])
            vector = torch.as_tensor(rhs, dtype=torch.float32, device=device)
            predicted = model(graph, vector).cpu().numpy()
            deterministic = graph.global_action(vector.reshape(-1, 1)).cpu().numpy().ravel()
            local_rows.append(dict(case, dofs=len(rhs), hybrid=metrics(local, rhs, predicted, exact),
                                   deterministic=metrics(local, rhs, deterministic, exact)))
    full_rows, setup = evaluate_full(args, bank, model, device)
    receipt = {"task": "G47", "status": "SCOPED_PASS",
               "scope": "same pre-origin exact B23 operator with independently held-out numerical supports/families",
               "frozen": ref(args.frozen), "independent_local_cases": local_rows, "whole_native_cases": full_rows,
               "whole_operator_shape": list(bank.matrix.shape), "nnz": bank.matrix.nnz,
               "graph_labels": "algebraic; no physical microkernel or nonlinear trajectory admission",
               "graph_preparation_and_upload_s": setup, "elapsed_s": time.perf_counter() - begin,
               "field_labels_or_post_origin_states": False}
    write_json(destination / "G47_NUMERICAL_EVALUATION.json", receipt)
    return {"task": "G47", "numerical_eval": ref(destination / "G47_NUMERICAL_EVALUATION.json"),
            "local_cases": len(local_rows), "full_cases": len(full_rows)}


def evaluate_full(args, bank, model, device):
    """Whole native B23 numerical proposal: fixed global coarse + learned disjoint support correction."""
    if device.type != "cuda" or args.archive is None:
        raise ValueError("Native whole-operator evaluation requires the approved GPU queue and external factor root")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gpu"))
    from g43_native_solver import additive_preparation, pcg, symmetric_part
    from vector_scale_control import cuda_matrix
    from native_cpu import load_ref

    start = time.perf_counter()
    torch = bank.torch
    with torch.no_grad():
        for group in range(len(bank.offsets) - 1):
            bank.support(group)
    symmetric, defect = symmetric_part(bank.matrix)
    applied = cuda_matrix(bank.matrix, torch, torch.float64)
    iterative = cuda_matrix(symmetric, torch, torch.float64)
    precondition, preparation = additive_preparation(symmetric, torch)
    diagonal = torch.as_tensor(symmetric.diagonal(), device=device).reshape(-1, 1)
    sys.path.insert(0, str(args.archive))
    from advance_b02_pre import factor_data, take

    binding = json.loads(checked(bank.dataset["D01"]).read_bytes())
    native_mat = load_ref(binding["matrix_file"])
    factor = load_ref(binding["authoritative_factor_file"])
    factor_begin = time.perf_counter()
    interface = take(native_mat, "ix")["ix"] - 1
    _, _, direct = factor_data(factor.parent, bank.matrix, np.arange(bank.matrix.shape[0]), interface)
    direct_setup_s = time.perf_counter() - factor_begin
    native_ids = {group: torch.as_tensor(bank.indices(group), dtype=torch.long, device=device)
                  for group in range(len(bank.offsets) - 1)}
    sync(torch, device)
    setup = {"aggregate": time.perf_counter() - start, "direct_factor_reopen_s": direct_setup_s,
             "symmetric_working_action_defect": defect, "fixed_additive_setup": preparation}
    supports = [(native_ids[group], bank.support(group)[1]) for group in native_ids]
    full = []
    for i, seed in enumerate(bank.dataset["full_eval_seeds"]):
        if stop():
            break
        family = FAMILIES["evaluation"][i % len(FAMILIES["evaluation"])]
        rhs, exact = manufactured(bank.matrix, family, seed)
        start = time.perf_counter()
        authoritative = direct(rhs)
        direct_s = time.perf_counter() - start
        direct_metrics = metrics(bank.matrix, rhs, authoritative, exact)
        if direct_metrics["relative_residual"] > 1e-10 or direct_metrics["relative_energy_error"] > 1e-6:
            raise RuntimeError("Native direct factor exceeds preregistered independent accuracy")
        start = time.perf_counter()
        resident = torch.as_tensor(rhs, device=device).reshape(-1, 1)
        sync(torch, device)
        transfer_s = time.perf_counter() - start
        detail = {"seed": seed, "family": family, "direct": dict(direct_metrics, end_to_end_s=direct_s),
                  "rhs_upload_s": transfer_s, "routes": {}}
        for name in ("jacobi", "deterministic", "hybrid"):
            start = time.perf_counter()
            with torch.no_grad():
                zero = torch.zeros_like(resident)
                if name == "jacobi":
                    initial, admitted = zero, False
                    apply = lambda value: value / diagonal
                else:
                    classical = precondition(resident)
                    candidate = classical
                    if name == "hybrid":
                        residual = resident - torch.sparse.mm(applied, classical)
                        learned = torch.zeros_like(resident)
                        for rows, graph in supports:
                            source = residual.index_select(0, rows).flatten().float()
                            proposal = model(graph, source).reshape(-1, 1).double()
                            learned.index_copy_(0, rows, proposal)
                        candidate = classical + learned
                    initial, admitted = safe_warm(applied, resident, candidate, torch)
                    apply = precondition
                guessed = float((torch.linalg.vector_norm(resident - torch.sparse.mm(applied, initial))
                                 / torch.linalg.vector_norm(resident)).item())
                sync(torch, device)
                proposal_s = time.perf_counter() - start
                start = time.perf_counter()
                candidate, iterations, reason = pcg(iterative, apply, resident, initial, torch, args.maxiter, 2e-11)
                sync(torch, device)
                solve_s = time.perf_counter() - start
                start = time.perf_counter()
                raw = candidate.cpu().numpy().ravel()
                observed = metrics(bank.matrix, rhs, raw, exact) if np.isfinite(raw).all() else {}
                accepted = observed.get("relative_residual", np.inf) <= 1e-10 and observed.get("relative_energy_error", np.inf) <= 1e-6
                measured = proposal_s + solve_s + transfer_s + time.perf_counter() - start
                detail["routes"][name] = dict(observed, accepted=bool(accepted), iterations=iterations,
                                              ending=reason, warm_admitted=admitted, warm_residual=guessed,
                                              proposal_s=proposal_s, solve_s=solve_s, candidate_s=measured,
                                              authoritative_fallback=not accepted,
                                              fallback_timing_basis="independently measured exact original factor on same RHS",
                                              accepted_route_s=measured if accepted else measured + direct_s)
        full.append(detail)
    if not full:
        raise RuntimeError("No full native numerical held-out comparison executed")
    return full, setup


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    choices = parser.add_subparsers(dest="action", required=True)
    prep = choices.add_parser("prepare")
    prep.add_argument("--binding", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--group-rows", type=int, default=6144)
    prep.add_argument("--train-cases", type=int, default=256)
    prep.add_argument("--dev-cases", type=int, default=40)
    prep.add_argument("--eval-cases", type=int, default=36)
    prep.add_argument("--full-cases", type=int, default=6)
    prep.add_argument("--seed", type=int, default=7162026)
    graph = choices.add_parser("graph-smoke")
    fit = choices.add_parser("train")
    audit = choices.add_parser("evaluate")
    for sub in (graph, fit):
        sub.add_argument("--dataset", type=Path, required=True)
    for sub in (graph, fit, audit):
        sub.add_argument("--device", default="cuda:0")
        sub.add_argument("--output", type=Path, required=True)
    fit.add_argument("--epochs", type=int, default=6)
    fit.add_argument("--resume", action="store_true")
    audit.add_argument("--frozen", type=Path, required=True)
    audit.add_argument("--archive", type=Path)
    audit.add_argument("--maxiter", type=int, default=6800)
    args = parser.parse_args(argv)
    print(json.dumps({"prepare": prepare, "graph-smoke": graph_smoke, "train": train,
                      "evaluate": evaluate}[args.action](args), allow_nan=False))


if __name__ == "__main__":
    main()
