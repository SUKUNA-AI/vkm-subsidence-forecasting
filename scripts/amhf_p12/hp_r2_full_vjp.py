"""Full 64-group R2 calibration gated by the exact four-group VJP qualification."""

from hashlib import sha256
import json
import os
from pathlib import Path

from scripts.amhf_p12 import hp_r2_gradient_calibration as calibration
from scripts.amhf_p12.hp_fixed_graph_action import fixed_graph_evaluation
from scripts.amhf_p12.hp_r2_four_vjp_probe import ROUTE_REV, _candidate_code


SCHEMA = "amhf.cold-r2.full-fp64-parameter-vjp-calibration/1"
ROUTE = "linear-layernorm"
WORKSPACE = ":4096:8"


def _sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def _verify_four_proof(path, pin, hashes, *, plan_sha256, group_index_sha256,
                       monitor_sha256, initialization_tensor_sha256):
    path = Path(path)
    if _sha(path) != pin:
        raise ValueError("The four-group VJP evidence SHA-256 differs")
    proof = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "schema": "amhf.cold-r2.fixed-graph-four-vjp-probe/1",
        "status": "BOUNDED_ROUTE_PASS",
        "route_revision": ROUTE_REV,
        "route_sources_sha256": hashes,
        "plan_sha256": plan_sha256,
        "group_index_sha256": group_index_sha256,
        "monitor_sha256": monitor_sha256,
        "model_before_sha256": initialization_tensor_sha256,
        "model_after_sha256": initialization_tensor_sha256,
        "optimizer_updates": 0,
        "native_repeat_stable": True,
    }
    if any(proof.get(key) != value for key, value in expected.items()):
        raise ValueError("The four-group evidence does not bind this exact route and cold inputs")
    if ROUTE not in proof.get("passed_bounded_routes", ()):
        raise ValueError("The selected full-calibration route has no four-group PASS")
    return proof


def run_full_vjp(model, batches, bound_plan, bound_monitor, optimizer, *,
                 four_proof_path, four_proof_sha256, **kwargs):
    """Run read-only full calibration with the qualified native-forward VJP route."""
    if (os.environ.get("P12_CUDA_LEASE") != "ACTIVE"
            or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != WORKSPACE):
        raise ValueError("Full VJP calibration requires the active lease and fixed cuBLAS workspace")
    if tuple(kwargs.get("term_probe_groups", ())) != tuple(range(64)):
        raise ValueError("Full VJP calibration requires term diagnostics on every group")
    with _candidate_code() as (implementation, hashes):
        four = _verify_four_proof(
            four_proof_path, four_proof_sha256, hashes,
            plan_sha256=kwargs["expected_plan_sha256"],
            group_index_sha256=kwargs["group_index_sha256"],
            monitor_sha256=bound_monitor.document.monitor_sha256,
            initialization_tensor_sha256=kwargs["initialization_tensor_sha256"],
        )
        with fixed_graph_evaluation() as action:
            if action.maximum_plans != 8:
                raise ValueError("Full VJP calibration requires the bounded eight-plan graph cache")
            with implementation._route(model, ROUTE, implementation.DEFAULT_BLOCK_ROWS) as (selected, calls):
                result = calibration.run_r2_gradient_calibration(
                    model, batches, bound_plan, bound_monitor, optimizer, **kwargs)
            cached_plans = action.summary()
    if not cached_plans and result["status"] != "PARTIAL_INTERRUPTED":
        raise ValueError("Fixed graph action was never observed in full calibration")
    passed = result["status"] == "PASS_R2_GRADIENT_CALIBRATION" and result["diagnostic_groups_completed"] == 64
    result.update(
        schema=SCHEMA,
        qualification_status="PASS_FULL_PARAMETER_VJP" if passed else "HOLD_FULL_PARAMETER_VJP",
        full_calibration=True,
        route=ROUTE,
        route_revision=ROUTE_REV,
        route_sources_sha256=hashes,
        selected_module_count=len(selected),
        routed_modules=calls,
        four_group_evidence_sha256=four_proof_sha256,
        four_group_evidence_route_status=four["status"],
        fixed_graph_cache_limit=8,
        fixed_graph_cache_final=cached_plans,
        full_wrapper_sha256=_sha(__file__),
        optimizer_updates=0,
    )
    return result
