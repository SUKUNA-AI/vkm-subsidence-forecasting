"""One-way import of a terminal R3.1 model for R3.2 diagnostics, never a resume."""
import hashlib
import json
from pathlib import Path

import torch

from scripts.amhf_p12.hp_r2_initialization import tensor_digest

R31_HEAD = "92d63bf278069a6a1ed75a0f0c963d5bf41718e6"
R31_SPEC = "cd276cd8f3edf3071178921886515644b58444bdc6c349f7549891bd53059f24"
R31_WEIGHTS = "6b579942a7d58ff1736f44e04cf18ac76920cda65359e02376da198ff6d5062c"
OBJECTIVE = "r32_energy_orientation_certified_direction_v1"
SCOPE = "R32_DIAGNOSTICS_NO_TRAINING"


def check_scope(spec):
    if (spec.get("authorization") != SCOPE or spec.get("objective") != OBJECTIVE
            or spec.get("schema") != "amhf.r32.solver/1" or spec.get("graph") != "fused"
            or spec.get("pilot_updates") != 0 or spec.get("main_seconds") != 0):
        raise PermissionError("Only frozen R3.2 diagnostics are authorized")


def _compatibility(old, current):
    if (old.get("schema") != "amhf.r31.solver/1" or old.get("head") != R31_HEAD
            or current.get("schema") != "amhf.r32.solver/1" or current.get("objective") != OBJECTIVE):
        raise ValueError("Unsupported checkpoint transition")
    for key in ("pins", "plan_sha256", "monitor_sha256", "signature", "model_hash", "batch_size",
                "accumulation", "coarse", "local", "torch", "cuda", "device"):
        if old[key] != current[key]:
            raise ValueError(f"Different R3.1 binding: {key}")
    for key in ("graph", "lower_level", "binaries"):
        if old["route"][key] != current["route"][key]:
            raise ValueError(f"Different R3.1 representation: {key}")
    changed = {"hp_r3_steps.py", "hp_r3_update.py", "hp_r3_campaign.py", "hp_r3_forecast.py",
               "hp_r3_training.py", "hp_r3_runtime.py", "hp_r3_fit.py", "r3_mechanics.py", "r3_physical_interval.py"}
    for path, digest in old["route"]["sources"].items():
        if Path(path).name not in changed and current["route"]["sources"].get(path) != digest:
            raise ValueError(f"Unexpected dependency change: {path}")


def diagnostic_session(spec_path, digest):
    from scripts.amhf_p12.hp_r3_campaign import R32_SCHEMA, git, open_session, read, sha
    from scripts.amhf_p12.hp_r3_fit import _receipt

    if digest != R31_SPEC:
        raise ValueError("Wrong pilot")
    spec = read(dict(path=str(spec_path), sha256=digest))
    pilot = Path(spec["jobs"]["pilot"])
    old = json.loads((pilot / "IDENTITY.json").read_bytes())
    proof = _receipt(pilot, "pilot", digest, old)
    if (proof["status"] != "PILOT_HOLD" or proof["pilot_passed"] is not False
            or proof["completed_steps"] != 512 or proof["last_sha256"] != R31_WEIGHTS
            or sha(pilot / "last.pt") != R31_WEIGHTS):
        raise ValueError("Missing or changed terminal pilot")
    candidate = {k: spec[k] for k in ("pins", "peak_lr", "graph", "device_cache", "host_cache",
                                      "gpu_floor_bytes")}
    candidate.update(schema=R32_SCHEMA, head=git("rev-parse", "HEAD"), authorization=SCOPE,
                     objective=OBJECTIVE, pilot_updates=0, main_seconds=0)
    session = open_session(candidate)
    _compatibility(old, session.identity)
    return session, old, R31_WEIGHTS


def restore512(model, checkpoint, expected, old_identity):
    """Import model tensors only. Historical cursor, RNG and AdamW stay untouched."""
    if expected != R31_WEIGHTS or old_identity["head"] != R31_HEAD:
        raise ValueError("Only the frozen R3.1 step-512 source is allowed")
    with Path(checkpoint).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError("Wrong step-512 checkpoint")
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=True)
    if (state["cursor"]["completed_steps"] != 512 or state["scheduler"]["updates"] != 512
            or state["run_config"]["identity"] != old_identity or state["run_config"]["spec_sha256"] != R31_SPEC
            or state["signature"] != model.signature or state["schema"] != model.schema.manifest()
            or state["report"]["pilot_passed"] is not False):
        raise ValueError("Incompatible historical state")
    weights = state["model"]
    if not all(bool(torch.isfinite(v).all()) for v in weights.values()):
        raise FloatingPointError("Nonfinite pilot parameters")
    model.load_state_dict(weights, strict=True)
    if tensor_digest(model.state_dict()) != tensor_digest(weights):
        raise ValueError("Step-512 tensor mismatch")
    return 512
