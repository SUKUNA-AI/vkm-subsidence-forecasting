"""Compare parameter-only contraction routes on the two frozen CPU TRAIN recipes."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import torch

from scripts.amhf_p12.hp_gradient_preflight import (
    BANK_SHA256,
    MODAL_LIMIT,
    PARAMETER_LIMIT,
    PROBE_OPERATOR,
    PROBE_STAGES,
    SPLIT,
    TERM_IDENTITY_LIMIT,
    _sha,
    audit_vjp,
)
from scripts.amhf_p12.hp_parameter_vjp import (
    DEFAULT_BLOCK_ROWS,
    contraction_scratch_bytes,
    fp64_layer_norm,
    fp64_linear,
    layer_norm_eligible,
    linear_eligible,
    norm_contraction_scratch_bytes,
)


# Linear/LayerNorm FP64 parameter contractions plus the FP64 antisymmetrized head path.
FP64_HEAD_ROUTE = "linear-layernorm-fp64head"
FP64_SIGNED_ROUTE = "linear-layernorm-fp64signed"
FP64_REFERENCE_ROUTE = "fp64-full-reference"
FP64_FULL_ROUTE = "linear-layernorm-fp64full"


def _digest(rows):
    result = sha256()
    for row in rows:
        value = row.detach().cpu().contiguous()
        result.update(str((value.shape, value.dtype)).encode("ascii"))
        result.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return result.hexdigest()


def _rss():
    try:
        import psutil
    except ImportError:
        return None
    return psutil.Process().memory_info()._asdict()


def _native_layer_norm(module):
    # PhysicsNeMo's Torch provider subclasses LayerNorm to add state-dict
    # hooks. A different forward (for example a fused provider) is untested.
    return (isinstance(module, torch.nn.LayerNorm) and len(module.normalized_shape) == 1
            and type(module).forward is torch.nn.LayerNorm.forward
            and "forward" not in vars(module))


@contextmanager
def _route(model, scope, block_rows):
    fp64_head = scope == FP64_HEAD_ROUTE
    signed = {FP64_SIGNED_ROUTE: "signed", FP64_REFERENCE_ROUTE: "full", FP64_FULL_ROUTE: "full"}.get(scope)
    if fp64_head or signed:
        scope = "linear-layernorm"
    selected = {
        name: module for name, module in model.named_modules()
        if type(module) is torch.nn.Linear
        and (scope in ("all-linear", "linear-layernorm")
             or scope == "decoder" and name.startswith(("decode.", "overlap_decoder.")))
    }
    if scope == "linear-layernorm":
        normalization = {name: module for name, module in model.named_modules() if _native_layer_norm(module)}
        if not normalization:
            raise ValueError("No matching native Torch LayerNorm provider")
        selected.update(normalization)
    if scope != "native" and not selected:
        raise ValueError(f"No matching linear modules for route {scope}")
    replaced = []
    calls = {}

    def wrapper(name, module):
        linear = type(module) is torch.nn.Linear

        def forward(inputs):
            kind = "linear" if linear else "layernorm"
            entry = calls.setdefault(name, {"count": 0, "eligible": 0, "kind": kind,
                                             "max_explicit_scratch_bytes": 0})
            entry["count"] += 1
            if linear:
                eligible = linear_eligible(inputs, module.weight, module.bias)
                scratch = contraction_scratch_bytes(
                    inputs, module.weight, block_rows=block_rows, bias=module.bias is not None) if eligible else 0
                result = fp64_linear(inputs, module.weight, module.bias, enabled=True, block_rows=block_rows)
            else:
                eligible = layer_norm_eligible(inputs, module.normalized_shape, module.weight, module.bias)
                scratch = norm_contraction_scratch_bytes(inputs, block_rows=block_rows) if eligible else 0
                result = fp64_layer_norm(inputs, module.normalized_shape, module.weight, module.bias,
                                         module.eps, enabled=True, block_rows=block_rows)
            entry["eligible"] += int(eligible)
            entry["max_explicit_scratch_bytes"] = max(entry["max_explicit_scratch_bytes"], scratch)
            return result
        return forward

    try:
        for name, module in selected.items():
            replaced.append((module, "forward" in vars(module), module.forward))
            module.forward = wrapper(name, module)
        if fp64_head:
            from vkm_world.representations.world0.structured_pse import fp64_head_gradient

            with fp64_head_gradient():
                yield selected, calls
        elif signed:
            from vkm_world.representations.world0.structured_pse import fp64_signed_path

            with fp64_signed_path(full=signed == "full"):
                yield selected, calls
        else:
            yield selected, calls
    finally:
        for module, has_override, forward in replaced:
            if has_override:
                module.forward = forward
            else:
                del module.forward


def _run(bank_path, plan_path, checkpoint_path, threads, block_rows, scopes):
    from scripts.amhf_p12 import native_bank
    from scripts.amhf_p12.hp_objective import HPObjectiveConfig, _mean_nonnegative
    from scripts.amhf_p12.hp_residuals import _digest_model, load_frozen_model
    from scripts.amhf_p12.optimizer import _role
    from scripts.amhf_p12.sparse_train import NATIVE_CURRICULUM, NativeSparseBatch, ResidentCache

    if _sha(bank_path) != BANK_SHA256:
        raise ValueError("Expected the pinned DATA-R1 TRAIN manifest")
    plan_sha = _sha(plan_path)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    frozen = load_frozen_model(checkpoint_path, plan_path, "cpu")
    frozen.verify()
    model = frozen.model.requires_grad_(True)
    named = tuple(model.named_parameters())
    roles = tuple(_role(name, parameter) for name, parameter in named)
    families = list(native_bank.load_family(bank_path, SPLIT, operator_keys={PROBE_OPERATOR}))
    if len(families) != 1:
        raise ValueError("Expected the fixed TRAIN family")
    family, = families
    cache = ResidentCache(1_500_000_000)
    batch = NativeSparseBatch(
        family, model, torch.device("cpu"), native_bank.read(plan_path), cache,
        partition_size=frozen.run_config["partition_size"], goal_floor_m=1e-4,
        native_curriculum=NATIVE_CURRICULUM, execution_policy="resident-fp32-hp",
    )
    config = HPObjectiveConfig()
    modal, neural, hidden = [], [], []
    decode, coordinates = batch._decoded_modes, model._coordinates

    def capture_modal(*args, **kwargs):
        result = decode(*args, **kwargs)
        modal.extend(result)
        return result

    def capture_neural(*args, **kwargs):
        result = coordinates(*args, **kwargs)
        neural.extend(result)
        return result

    batch._decoded_modes = capture_modal
    model._coordinates = capture_neural
    hook = model.decode[2].register_forward_pre_hook(lambda module, args: hidden.append(args[0].detach()))
    receipts = {}
    try:
        for scope in ("native", *scopes):
            cases = []
            with _route(model, scope, block_rows) as (selected, calls):
                for index, stage in PROBE_STAGES:
                    if family.sample_solver_stage(index) != stage:
                        raise ValueError("The fixed TRAIN recipe no longer matches")
                    calls.clear()
                    observed = []
                    started = perf_counter()
                    loss = batch.loss(model, [index], epoch=1, hp_config=config, reuse_actions=True,
                                      hp_observer=lambda step, result: observed.append(result))
                    forward_s = perf_counter() - started
                    if len(modal) != 2 or len(neural) != 2 or len(hidden) != 1:
                        raise ValueError("The pinned FP32 topology or FP64 modal boundary changed")
                    objective, = observed
                    terms = {
                        name: _mean_nonnegative(values) * config.weights()[name]
                        for name, values in objective.terms.items()
                        if bool(objective.enabled[name].any()) and values.requires_grad
                    }
                    # FP64-head outputs carry exact FP32 values; compare those bits.
                    signature = _digest((*modal, *(value.float() for value in neural), *terms.values()))
                    native = receipts["native"][len(cases)] if scope != "native" else None
                    # A higher-precision route must reproduce its own forward, not the FP32 bits.
                    higher = scope in (FP64_SIGNED_ROUTE, FP64_REFERENCE_ROUTE, FP64_FULL_ROUTE)
                    if native and not higher and signature != native["forward_sha256"]:
                        raise ValueError(f"FP32/FP64 forward bits changed in {scope}, recipe {index}")
                    started = perf_counter()
                    audit = audit_vjp(loss, terms, modal, neural, named, roles, decoder_input=hidden[0])
                    backward_s = perf_counter() - started
                    repeat_equal = None
                    if higher:
                        del loss, objective, terms
                        modal.clear(); neural.clear(); hidden.clear()
                        observed = []
                        batch.loss(model, [index], epoch=1, hp_config=config, reuse_actions=True,
                                   hp_observer=lambda step, result: observed.append(result))
                        objective, = observed
                        terms = {name: _mean_nonnegative(values) * config.weights()[name]
                                 for name, values in objective.terms.items()
                                 if bool(objective.enabled[name].any()) and values.requires_grad}
                        repeat = _digest((*modal, *(value.float() for value in neural), *terms.values()))
                        repeat_equal = repeat == signature
                        loss = None
                    certificate = family.hp_data.metadata(index)["stage_certificate"]
                    closure = certificate["original_closure_stage_relative"]
                    passed = (
                        closure <= MODAL_LIMIT
                        and audit["modal_closure"]["relative"] is not None
                        and audit["modal_closure"]["relative"] <= MODAL_LIMIT
                        and audit["parameter_closure"]["relative"] is not None
                        and audit["parameter_closure"]["relative"] <= PARAMETER_LIMIT
                        and audit["term_identity_relative"] is not None
                        and audit["term_identity_relative"] <= TERM_IDENTITY_LIMIT
                        and audit["full_graph_to_head_replay"]["exactly_equal"]
                        and audit["head_replay_repeat"]["exactly_equal"]
                        and repeat_equal is not False
                    )
                    cases.append(dict(index=index, stage=stage, accepted=passed, forward_sha256=signature,
                                      forward_repeat_equal=repeat_equal,
                                      forward_equal_native=None if native is None else signature == native["forward_sha256"],
                                      original_fp64_closure=closure, forward_s=forward_s, audit_backward_s=backward_s,
                                      selected_linear_count=sum(type(x) is torch.nn.Linear for x in selected.values()),
                                      executed_linear_count=sum(row["kind"] == "linear" and row["eligible"] > 0
                                                                for row in calls.values()),
                                      selected_layernorm_count=sum(type(x) is not torch.nn.Linear
                                                                  for x in selected.values()),
                                      executed_layernorm_count=sum(row["kind"] == "layernorm" and row["eligible"] > 0
                                                                   for row in calls.values()),
                                      native_fallback_modules=[name for name, row in calls.items()
                                                               if row["eligible"] < row["count"]],
                                      repeated_calls={name: row["count"] for name, row in calls.items()
                                                      if row["count"] > 1},
                                      maximum_explicit_layer_scratch_bytes=max(
                                          (row["max_explicit_scratch_bytes"] for row in calls.values()), default=0),
                                      memory_info=_rss(), **audit))
                    del loss, objective, terms, observed
                    modal.clear()
                    neural.clear()
                    hidden.clear()
            receipts[scope] = cases
    finally:
        hook.remove()
        batch._decoded_modes = decode
        model._coordinates = coordinates
        model.requires_grad_(False)
    frozen.verify()
    if _digest_model(model) != frozen.tensor_sha256 or _sha(bank_path) != BANK_SHA256 or _sha(plan_path) != plan_sha:
        raise ValueError("The read-only inputs changed while probing")
    accepted = [scope for scope in scopes if all(row["accepted"] for row in receipts[scope])]
    return dict(status="PASS" if accepted else "PARTIAL_NUMERICAL_GRADIENT_CLOSURE", passed_scopes=accepted,
                cpu_threads=threads, torch_version=str(torch.__version__), block_rows=block_rows,
                split=SPLIT.upper(), operator=dict(family=PROBE_OPERATOR[0], dt_s=PROBE_OPERATOR[1]), device="cpu",
                optimizer_updates=0, bank_sha256=BANK_SHA256, plan_sha256=plan_sha,
                checkpoint_sha256=frozen.checkpoint_sha256, model_tensor_sha256=frozen.tensor_sha256,
                modal_relative_tolerance=MODAL_LIMIT, parameter_relative_tolerance=PARAMETER_LIMIT,
                scopes=receipts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bank", "plan", "checkpoint", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--threads", choices=(1, 2), type=int, default=2)
    parser.add_argument("--block-rows", type=int, default=DEFAULT_BLOCK_ROWS)
    parser.add_argument("--scope", choices=("decoder", "all-linear", "linear-layernorm", FP64_HEAD_ROUTE,
                                            FP64_SIGNED_ROUTE, FP64_REFERENCE_ROUTE, FP64_FULL_ROUTE, "both"),
                        default="both")
    args = parser.parse_args(argv)
    if args.block_rows < 1:
        parser.error("--block-rows must be positive")
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root / "src"), str(root / "scripts" / "amhf_p11")]
    scopes = ("decoder", "all-linear") if args.scope == "both" else (args.scope,)
    result = _run(args.bank, args.plan, args.checkpoint, args.threads, args.block_rows, scopes)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
