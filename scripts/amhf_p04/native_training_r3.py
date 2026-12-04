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

import native_training as original


ORIGIN_2004 = 2240589600
FAMILIES = {
    "train": ("localized_taper", "rough_signed", "jacobi_blended"),
    "development": ("smooth_fourier", "alternating_patches"),
    "evaluation": ("held_low_band", "separated_poles", "long_and_rough"),
}
ARCH = {"width": 16, "processor_size": 1}
NUMERICAL_SCALING = {
    "S": "diag(A_support)^(-1/2), reconstructed in FP64 for each pinned support",
    "matrix": "B=S A_sym_support S; A_sym is the D06-qualified symmetric FP64 working operator",
    "training": "r_model=S r / alpha, e_model=S^(-1) e / alpha, alpha=max(abs(S r))",
    "inference": "e_original=alpha S e_model, with original FP64 residual and energy",
    "clipping": "compute finite norm in FP64 and reject nonfinite gradients before update",
}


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
        or package.get("source_program", {}).get("sha256") != sha(original.__file__)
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


manufactured = original.manufactured


def prepare(args):
    return original.prepare(args)


def sparse_inf(matrix):
    return float(np.max(np.asarray(abs(matrix).sum(axis=1)), initial=0.0))


def working_operator(matrix, dataset, native_class_ref):
    class_path = checked(native_class_ref)
    class_evidence = json.loads(class_path.read_bytes())
    capability = class_evidence["capability"]
    factor = class_evidence["cholesky_binding"]
    if (
        class_evidence.get("task") != "D06" or class_evidence.get("status") != "SCOPED_PASS"
        or capability.get("system_class") != "SPD" or capability.get("method") != "PCG"
        or capability.get("matrix_sha256") != dataset["matrix_digest_d01"]
        or factor.get("dt_s") != dataset["dt_s"] or factor.get("shape") != dataset["shape"]
        or factor.get("evidence_sha256") != dataset["D01"]["sha256"]
        or not class_evidence.get("original_A_used_in_acceptance")
    ):
        raise ValueError("D06 qualification does not bind this numerical graph")
    symmetric = ((matrix + matrix.T) * 0.5).tocsr()
    difference = sparse_inf(matrix - symmetric) / sparse_inf(matrix)
    if ((symmetric - symmetric.T).nnz or difference > 32 * np.finfo(np.float64).eps
        or difference != capability["symmetric_part_defect"]):
        raise ValueError("Fresh symmetric working matrix does not reproduce D06")
    return symmetric


def support_coordinates(symmetric):
    scale = 1.0 / np.sqrt(symmetric.diagonal())
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Singular fixed graph coordinates")
    equilibration = sparse.diags(scale, format="csr")
    roundoff_working = (equilibration @ symmetric @ equilibration).tocsr()
    if sparse_inf(roundoff_working - roundoff_working.T) > 32 * np.finfo(np.float64).eps * sparse_inf(roundoff_working):
        raise ValueError("Congruence induced unexpected FP64 asymmetry")
    model_matrix = ((roundoff_working + roundoff_working.T) * 0.5).tocsr()
    return model_matrix, scale, equilibration


def audit_supports(args):
    dataset, ordering, offsets = read_dataset(args.dataset)
    original_matrix = operator(dataset)
    class_ref = {"path": str(args.native_class.resolve()), "sha256": args.native_class_sha256}
    symmetric = working_operator(original_matrix, dataset, class_ref)
    records = []
    for group in range(len(offsets) - 1):
        rows = ordering[offsets[group]:offsets[group + 1]]
        local = original_matrix[rows][:, rows]
        working = symmetric[rows][:, rows]
        model, scale, equilibration = support_coordinates(working)
        inverse = sparse.diags(1.0 / scale, format="csr")
        inverse_defect = sparse_inf(inverse @ model @ inverse - working) / sparse_inf(working)
        graph_defect = sparse_inf(model - model.T)
        model_difference = sparse_inf(equilibration @ local @ equilibration - model) / sparse_inf(model)
        if (inverse_defect > 32 * np.finfo(np.float64).eps or graph_defect
            or model_difference > np.finfo(np.float32).eps):
            raise ValueError(f"Unqualified working-operator representation on support {group}")
        records.append({
            "group": group, "dofs": len(rows), "row_ids_sha256": array_sha(rows),
            "scale_sha256": array_sha(scale), "minimum_scale": float(scale.min()), "maximum_scale": float(scale.max()),
            "graph_symmetry_defect": graph_defect, "working_roundtrip_relative_inf": inverse_defect,
            "original_v_qualified_congruence_relative_inf": model_difference,
        })
    receipt = {"task": "G46_R3_PRETRAINING_AUDIT", "status": "SCOPED_PASS", "dataset": ref(args.dataset),
               "native_class": class_ref, "source": ref(__file__), "generator_source": ref(original.__file__),
               "support_count": len(records), "supports": records, "numerical_scaling": NUMERICAL_SCALING,
               "fields_or_heldout_targets_opened": False, "numerical_modes_generated": False,
               "actual_fp64_admission_uses_original_operator": True}
    write_json(args.output, receipt)
    return ref(args.output)


def imports():
    import torch
    from vkm_world.representations.world0 import p03_neural
    return torch, p03_neural


class Banks:
    """Lazily bind and cache fixed native principal graphs in numerical row order."""
    def __init__(self, dataset_path, device, audit_ref):
        self.dataset, self.ordering, self.offsets = read_dataset(dataset_path)
        self.matrix = operator(self.dataset)
        self.audit_ref = audit_ref
        self.audit = json.loads(checked(audit_ref).read_bytes())
        if (self.audit["status"] != "SCOPED_PASS" or self.audit["dataset"]["sha256"] != sha(dataset_path)
            or self.audit["source"]["sha256"] != sha(__file__)
            or self.audit["support_count"] != len(self.offsets) - 1
            or self.audit["fields_or_heldout_targets_opened"] is not False
            or self.audit["numerical_modes_generated"] is not False):
            raise ValueError("All-support, no-target capability proof missing or inapplicable")
        self.working = working_operator(self.matrix, self.dataset, self.audit["native_class"])
        self.device = device
        self.torch, self.module = imports()
        self.cache = {}
        self.samples = {}
        self.scales = {}

    def indices(self, group):
        return self.ordering[self.offsets[group]:self.offsets[group + 1]]

    def support(self, group):
        if group not in self.cache:
            rows = self.indices(group)
            local = self.matrix[rows][:, rows]
            working = self.working[rows][:, rows]
            model_matrix, scale, _ = support_coordinates(working)
            proof = self.audit["supports"][group]
            if proof["group"] != group or proof["row_ids_sha256"] != array_sha(rows) or proof["scale_sha256"] != array_sha(scale):
                raise ValueError("Rebuilt support and graph coordinates differ from the audited view")
            self.scales[group] = self.torch.as_tensor(scale, dtype=self.torch.float64, device=self.device)
            # Missing physical positions are left as neutral graph channels.
            graph = self.module.SparseOperatorGraph(model_matrix, np.zeros((len(rows), 3)),
                                                   native_dofs=rows, native_size=self.matrix.shape[0])
            self.cache[group] = (local, graph.tensors(self.device, self.torch.float32))
        return self.cache[group]

    def materialize(self, case):
        if case["seed"] in self.samples:
            return self.samples[case["seed"]]
        matrix, graph = self.support(case["group"])
        rhs, expected = manufactured(matrix, case["family"], case["seed"])
        rhs, amplitude = self.model_rhs(case["group"], rhs)
        expected = self.torch.as_tensor(expected, dtype=self.torch.float64, device=self.device)
        expected = (expected / self.scales[case["group"]] / amplitude).float()
        self.samples[case["seed"]] = graph, rhs, expected
        return self.samples[case["seed"]]

    def model_rhs(self, group, rhs):
        source = self.torch.as_tensor(rhs, dtype=self.torch.float64, device=self.device).reshape(-1)
        equilibrated = self.scales[group] * source
        amplitude = equilibrated.abs().max().clamp_min(self.torch.finfo(self.torch.float64).tiny)
        return (equilibrated / amplitude).float(), amplitude

    def native_solution(self, group, value, amplitude):
        return self.scales[group] * value.flatten().double() * amplitude


def safe_clip(parameters, torch, max_norm=1.0):
    gradients = [p.grad for p in parameters if p.grad is not None]
    norm_fp64 = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g.double()) for g in gradients]))
    if not torch.isfinite(norm_fp64):
        raise RuntimeError("Training gradient has nonfinite entries")
    factor = (max_norm / norm_fp64.clamp_min(torch.finfo(torch.float64).tiny)).clamp_max(1)
    for gradient in gradients:
        gradient.mul_(factor.to(gradient.dtype))
    return norm_fp64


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
    bank = Banks(args.dataset, device, {"path": str(args.support_audit.resolve()), "sha256": args.support_audit_sha256})
    model = module.OperatorCorrection(**ARCH).to(device)
    case = bank.dataset["cases"]["train"][0]
    graph, rhs, exact = bank.materialize(case)
    loss = objective(model, graph, rhs, exact, torch)
    loss.backward()
    gradient_norm = safe_clip(model.parameters(), torch)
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
        "unclipped_gradient_fp64_norm": float(gradient_norm.item()), "numerical_scaling": NUMERICAL_SCALING,
        "generator_source": ref(original.__file__), "support_audit": bank.audit_ref,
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
    bank = Banks(args.dataset, device, {"path": str(args.support_audit.resolve()), "sha256": args.support_audit_sha256})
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
            safe_clip(model.parameters(), torch)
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
              "physical_state_altered": False, "stopped": bool(stop()), "device": str(device),
              "numerical_scaling": NUMERICAL_SCALING, "generator_source": ref(original.__file__),
              "support_audit": bank.audit_ref}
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
    bank = Banks(checked(frozen["dataset"]), device, frozen["support_audit"])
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
            vector, amplitude = bank.model_rhs(case["group"], rhs)
            predicted = bank.native_solution(case["group"], model(graph, vector), amplitude).cpu().numpy()
            deterministic = bank.native_solution(case["group"],
                                                  graph.global_action(vector.reshape(-1, 1)), amplitude).cpu().numpy()
            local_rows.append(dict(case, dofs=len(rhs), hybrid=metrics(local, rhs, predicted, exact),
                                   deterministic=metrics(local, rhs, deterministic, exact)))
    full_rows, setup = evaluate_full(args, bank, model, device, destination)
    complete = sum(row.get("status") == "SCOPED_PASS" for row in full_rows)
    predeclared = len(bank.dataset["full_eval_seeds"])
    receipt = {"task": "G47", "status": "SCOPED_PASS" if complete == predeclared else "PARTIAL" if complete else "HOLD",
               "scope": "same pre-origin exact B23 operator with independently held-out numerical supports/families",
               "frozen": ref(args.frozen), "independent_local_cases": local_rows, "whole_native_cases": full_rows,
               "whole_operator_shape": list(bank.matrix.shape), "nnz": bank.matrix.nnz,
               "whole_operator_coverage": {"predeclared": predeclared, "attempted": len(full_rows), "complete": complete},
               "graph_labels": "algebraic; no physical microkernel or nonlinear trajectory admission",
               "graph_preparation_and_upload_s": setup, "elapsed_s": time.perf_counter() - begin,
               "field_labels_or_post_origin_states": False, "numerical_scaling": NUMERICAL_SCALING}
    write_json(destination / "G47_NUMERICAL_EVALUATION.json", receipt)
    return {"task": "G47", "numerical_eval": ref(destination / "G47_NUMERICAL_EVALUATION.json"),
            "local_cases": len(local_rows), "full_cases": len(full_rows)}


def evaluate_full(args, bank, model, device, destination):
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
    supports = [(group, native_ids[group], bank.support(group)[1]) for group in native_ids]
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
            detail = {"seed": seed, "family": family, "status": "FAILED_DIRECT_ACCEPTANCE",
                      "direct": dict(direct_metrics, end_to_end_s=direct_s), "routes": {}}
            write_json(destination / f"FULL_{i:03d}.json", detail)
            full.append(detail)
            continue
        start = time.perf_counter()
        resident = torch.as_tensor(rhs, device=device).reshape(-1, 1)
        sync(torch, device)
        transfer_s = time.perf_counter() - start
        detail = {"seed": seed, "family": family, "direct": dict(direct_metrics, end_to_end_s=direct_s),
                  "rhs_upload_s": transfer_s, "routes": {}}
        for name in ("jacobi", "deterministic", "hybrid"):
            if stop():
                break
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
                        for group, rows, graph in supports:
                            source, amplitude = bank.model_rhs(group, residual.index_select(0, rows))
                            proposal = bank.native_solution(group, model(graph, source), amplitude).reshape(-1, 1)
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
        detail["status"] = "SCOPED_PASS" if len(detail["routes"]) == 3 else "PARTIAL"
        write_json(destination / f"FULL_{i:03d}.json", detail)
        full.append(detail)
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
    support_check = choices.add_parser("audit-supports")
    support_check.add_argument("--dataset", type=Path, required=True)
    support_check.add_argument("--native-class", type=Path, required=True)
    support_check.add_argument("--native-class-sha256", required=True)
    support_check.add_argument("--output", type=Path, required=True)
    for sub in (graph, fit):
        sub.add_argument("--dataset", type=Path, required=True)
        sub.add_argument("--support-audit", type=Path, required=True)
        sub.add_argument("--support-audit-sha256", required=True)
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
                      "evaluate": evaluate, "audit-supports": audit_supports}[args.action](args), allow_nan=False))


if __name__ == "__main__":
    main()
