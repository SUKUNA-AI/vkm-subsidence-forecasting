"""Read one immutable AMHF v4 R2 run contract with separate checkpoint roles."""

from __future__ import annotations

from hashlib import file_digest, sha256
import json
from math import isfinite
from pathlib import Path
import re

from scripts.amhf_p12.hp_checkpoint import matches_selected_checkpoint
from scripts.amhf_p12.hp_gradient_route import check_route_identity


SCHEMA = "vkm.amhf.hp-v4-r2-single-run/1"
RUN_KIND = "AMHF_V4_R2_FROM_SCRATCH_SINGLE_RUN"
QUALIFIED = "QUALIFIED_FOR_OWNER_GO"
# The bounded fixed row-pairwise graph tree of B08, evaluated in FP64 on the full FP64
# neural route (FP64 mechanics via deterministic cuSPARSE SpMV CSR_ALG2).
EVALUATION_SPARSE_ACTION = "FP64_FIXED_ROW_PAIRWISE_TREE"


def _sha(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def checked_file(pin, role):
    if not isinstance(pin, dict) or set(pin) != {"path", "sha256"} or not _sha(pin["sha256"]):
        raise ValueError(f"R2 {role} requires a path and exact SHA-256")
    path = Path(pin["path"]).resolve(strict=True)
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != pin["sha256"]:
            raise ValueError(f"R2 {role} SHA-256 differs")
    return path


def _read_receipt(pin, role):
    raw = checked_file(pin, role).read_bytes()
    if sha256(raw).hexdigest() != pin["sha256"]:
        raise ValueError(f"R2 {role} changed during readback")
    result = json.loads(raw)
    if not isinstance(result, dict):
        raise ValueError(f"R2 {role} must be a JSON object")
    return result


def load_run_contract(path, expected_sha256, *, data_only):
    content = Path(path).read_bytes()
    if sha256(content).hexdigest() != expected_sha256:
        raise ValueError("R2 single-run contract SHA-256 differs")
    document = json.loads(content)
    if document.get("schema") != SCHEMA or document.get("run_kind") != RUN_KIND:
        raise ValueError("Expected the exclusive AMHF v4 R2 single-run contract")
    if not data_only and document.get("status") != QUALIFIED:
        raise ValueError("The R2 launch requires separate qualification and owner GO")
    if document.get("status") not in (QUALIFIED, "DATA_ONLY_CANDIDATE"):
        raise ValueError("The R2 contract is not executable")
    producer = document.get("bank_producer_checkpoint_sha256")
    incumbent = document.get("evaluation_incumbent")
    initialization = document.get("training_initialization")
    checked_file(incumbent, "evaluation incumbent")
    checked_file(initialization, "training initialization")
    if (not matches_selected_checkpoint(producer) or not matches_selected_checkpoint(incumbent["sha256"])
            or initialization["sha256"] in (producer, incumbent["sha256"])):
        raise ValueError("R2 requires independent checkpoint roles and fresh trainable parameters")
    for role in ("numerical_monitor", "prepared_training_plan"):
        checked_file(document.get(role), role)
    for seed in (document.get("model_seed"), document.get("sampler_seed")):
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("R2 model and sampler seeds must be pinned")
    if (type(document.get("monitor_every_presentations")) is not int or document["monitor_every_presentations"] < 1
            or type(document.get("b08_every_presentations")) is not int or document["b08_every_presentations"] < 1):
        raise ValueError("R2 uses positive cadence in actual presentations")
    if not data_only:
        checkpoint_budget = document.get("max_optimizer_updates")
        wall_s = document.get("max_wall_time_s")
        if type(checkpoint_budget) is not int or checkpoint_budget < 1 or not document.get("run_directory"):
            raise ValueError("R2 requires one bound run directory and an optimizer update budget")
        if type(wall_s) is not int or not 300 <= wall_s <= 36000:
            raise ValueError("R2 requires a bounded shared-lease wall time")
        if document.get("evaluation_sparse_action") != EVALUATION_SPARSE_ACTION:
            raise ValueError("R2 requires its fixed, input-bound numerical evaluation action")
        monitor = _read_receipt(document.get("numerical_monitor_qualification"), "numerical monitor qualification")
        if (monitor.get("status") != "R2_MONITOR_REPEAT_PASS" or monitor.get("optimizer_updates") != 0
                or not monitor.get("device", "").startswith("cuda")
                or monitor.get("initialization_sha256") != initialization["sha256"]
                or monitor.get("prepared_training_plan_sha256") != document["prepared_training_plan"]["sha256"]
                or monitor.get("numerical_monitor_sha256") != document["numerical_monitor"]["sha256"]):
            raise ValueError("R2 requires a repeated, matched CUDA readback of its numerical monitor")
        # The monitor is evaluated on the same forward function as the training route.
        check_route_identity(monitor.get("gradient_route"), role="numerical monitor qualification")
        proof = _read_receipt(document.get("gradient_calibration"), "gradient calibration")
        clip = (proof.get("clip_candidate") or {}).get("q90")
        if (proof.get("status") != "PASS_R2_GRADIENT_CALIBRATION" or proof.get("optimizer_updates") != 0
                or proof.get("diagnostic_groups_completed") != 64 or proof.get("optimizer_state_empty") is not True
                or type(clip) not in (int, float) or not isfinite(clip) or clip <= 0.
                or proof.get("training_initialization_sha256") != initialization["sha256"]
                or proof.get("prepared_training_plan_sha256") != document["prepared_training_plan"]["sha256"]):
            raise ValueError("R2 requires a qualified clipping threshold from the exact 64 TRAIN groups")
        # The threshold is valid only for the gradient route that produced it, which is also the training route.
        if proof.get("qualification_status") != "PASS_FULL_PARAMETER_VJP" or proof.get("full_calibration") is not True:
            raise ValueError("R2 requires the full-route parameter VJP calibration, not a diagnostic subset")
        check_route_identity(document.get("gradient_route"), role="R2 contract gradient route")
        check_route_identity(proof.get("route_identity"), role="gradient calibration")
        if "clip_norm" in document and document["clip_norm"] != float(clip):
            raise ValueError("The R2 contract clipping threshold differs from the calibrated Q90")
        document["clip_norm"] = float(clip)
    return document
