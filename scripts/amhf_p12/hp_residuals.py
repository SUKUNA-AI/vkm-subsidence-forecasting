"""Frozen AMHF residual stages on admitted train parents and the original FP64 operator."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import norm
import torch

from scripts.amhf_p12 import native_bank as bank
from scripts.amhf_p12.hp_checkpoint import CHECKPOINT_STEP, matches_selected_checkpoint
from scripts.amhf_p12.sampling import PROTECTED_TRAIN_CARRIERS
from vkm_world.representations.world0.correction_contract import _relative
from vkm_world.representations.world0.forecast_learning import best_residual_modes, measure_seed_gain
from vkm_world.representations.world0.pse_decoder import ResidentPrecisionError
from vkm_world.representations.world0.pse_schema import load_schema_checkpoint
from vkm_world.representations.world0.structured_pse import UnifiedPhysicsPSE


HORIZONS = (1, 2, 4, 8)
STRICT_TOLERANCE = 1e-10
MIN_SEED_GAIN = 1e-8


def _digest_model(model):
    digest = sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(str(value.dtype).encode("ascii") + b"\0")
        digest.update(repr(tuple(value.shape)).encode("ascii") + b"\0")
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class FrozenAMHF:
    model: UnifiedPhysicsPSE
    path: Path
    checkpoint_sha256: str
    tensor_sha256: str
    run_config: dict

    def verify(self):
        if self.model.training or any(parameter.requires_grad or parameter.grad is not None
                                      for parameter in self.model.parameters()):
            raise ValueError("The AMHF data campaign requires frozen eval-only weights")
        if (not matches_selected_checkpoint(self.checkpoint_sha256)
                or bank.sha(self.path) != self.checkpoint_sha256
                or _digest_model(self.model) != self.tensor_sha256):
            raise ValueError("The AMHF source checkpoint or loaded weights changed")


def load_frozen_model(checkpoint, plan, device):
    """Bind the exact AMHF HP selection and the exact plan stored in that checkpoint."""
    checkpoint, plan, device = Path(checkpoint), Path(plan), torch.device(device)
    if device.type == "cuda" and os.environ.get("P12_CUDA_LEASE") != "ACTIVE":
        raise ValueError("Frozen CUDA inference must run under the existing P12 lease")
    checkpoint_sha256 = bank.sha(checkpoint)
    if not matches_selected_checkpoint(checkpoint_sha256):
        raise ValueError("AMHF-HP-DATA-R1 requires the original selected.pt bytes")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["cursor"].get("completed_steps") != CHECKPOINT_STEP or saved["plan_sha256"] != bank.sha(plan):
        raise ValueError("Selected weights do not match the HP step or frozen architecture plan")
    model = UnifiedPhysicsPSE(**bank.read(plan)["model"]).to(device).eval().requires_grad_(False)
    load_schema_checkpoint(model, saved)
    return FrozenAMHF(model, checkpoint.resolve(), checkpoint_sha256, _digest_model(model), dict(saved["run_config"]))


@dataclass(frozen=True)
class RolloutStage:
    parent_index: int
    step: int
    iterate: np.ndarray | None
    residual: np.ndarray | None
    target: np.ndarray | None
    certificate: dict

    @property
    def loader_eligible(self):
        return self.certificate["status"] == "STRICT_TEACHER" and self.certificate.get("target_route") == "parent_delta"


def _number(value):
    return float(value) if value is not None and np.isfinite(value) else None


def _qualified_target(matrix, rhs, residual, teacher, iterate, solve_correction):
    delta = teacher - iterate
    closure = residual - matrix @ delta
    stage_relative = _relative(closure, residual)
    metadata = dict(
        target_route="parent_delta",
        delta_closure_stage_relative=_number(stage_relative),
        delta_closure_parent_relative=_number(_relative(closure, rhs)),
        closure_stage_relative=_number(stage_relative),
        closure_parent_relative=_number(_relative(closure, rhs)),
        closure_absolute=_number(norm(closure)),
    )
    if stage_relative < STRICT_TOLERANCE:
        return delta, metadata
    if solve_correction is not None:
        independent = np.asarray(solve_correction(residual.copy()))
        if (independent.dtype == np.float64 and independent.shape == residual.shape
                and np.isfinite(independent).all()):
            closure = residual - matrix @ independent
            stage_relative = _relative(closure, residual)
            metadata.update(target_route="independent_fp64_solve",
                            closure_stage_relative=_number(stage_relative),
                            closure_parent_relative=_number(_relative(closure, rhs)),
                            closure_absolute=_number(norm(closure)))
            if stage_relative < STRICT_TOLERANCE:
                return independent, metadata
    return None, metadata


def _action_transition(matrix, rhs, iterate, teacher, protected, fine, coarse):
    """Original-residual safeguard. Return a candidate only after resolved protected gain."""
    if any(v.shape != rhs.shape or v.dtype != np.float64 or not np.isfinite(v).all() for v in (fine, coarse)):
        return None, dict(reason="NONFINITE_OR_INVALID_MODEL_PROPOSAL")
    raw = iterate + fine + coarse
    gain_raw = _relative(rhs - matrix @ raw, rhs)
    metadata = dict(raw_relative_residual=_number(gain_raw), raw_fine_norm=_number(norm(fine)),
                    raw_coarse_norm=_number(norm(coarse)))
    update, scales = best_residual_modes(matrix, rhs, iterate, (fine, coarse))
    candidate = iterate + update
    gain = measure_seed_gain(matrix, rhs, iterate, candidate, min_gain=MIN_SEED_GAIN)
    metadata.update(mode_scales={key: _number(value) for key, value in scales.items()},
                    gain={key: _number(value) if isinstance(value, float) else value for key, value in gain.items()},
                    reason=gain["reason"])
    if not gain["accepted"]:
        return None, metadata
    residual = rhs - matrix @ candidate
    moments = _relative(protected.T @ residual, rhs) if protected.shape[1] else 0.
    metadata["protected_moment_over_parent_rhs"] = _number(moments)
    if not np.isfinite(moments) or moments >= STRICT_TOLERANCE:
        metadata["reason"] = "PROTECTED_MOMENT_LIMIT"
        return None, metadata
    target = teacher - iterate
    target_norm = norm(target)
    if target_norm:
        metadata.update(
            raw_fine_error_over_target=_number(_relative(target - fine, target)),
            raw_coarse_error_over_target=_number(_relative(target - coarse, target)),
            guarded_error_over_target=_number(_relative(target - update, target)),
        )
    return candidate, metadata


def _train_only(record):
    if (str(record.get("split", "")).lower() != "train"
            or record.get("family") in PROTECTED_TRAIN_CARRIERS
            or record.get("related_physical_state", {}).get("family") in PROTECTED_TRAIN_CARRIERS
            or type(record.get("clock_s")) is not int or record["clock_s"] >= bank.CUTOFF):
        raise ValueError("Residual generation requires an admitted pre-origin TRAIN carrier")


@torch.inference_mode()
def iter_guarded_rollout(batch, frozen, parent_indices, *, stage="protected", horizons=HORIZONS,
                         solve_correction=None, diagnostics=None):
    """Yield checkpoints at the requested horizons in one bounded two-parent trajectory.

    The default starting iterate is the existing protected stage. Stored states use the
    parent-specific causal frame at every action. The strict parent-difference target
    is the only one that the current v4 loader can recover from the iterate alone.
    """
    horizons = tuple(horizons)
    indices = tuple(parent_indices)
    if (not horizons or horizons != tuple(sorted(set(horizons))) or any(h not in HORIZONS for h in horizons)
            or not 1 <= len(indices) <= 2 or len(set(indices)) != len(indices)):
        raise ValueError("Use distinct train parents in a batch of at most two and horizons 1/2/4/8")
    family = batch.family
    _train_only(family.record)
    if any(type(index) is not int or not 0 <= index < family.record["parent_tasks"] for index in indices):
        raise ValueError("A model trajectory must bind original parent IDs")
    if stage not in batch.explicit_stages or not batch.native_curriculum:
        raise ValueError("A model trajectory requires the qualified native curriculum anchor")
    if frozen.model.training or any(p.requires_grad for p in frozen.model.parameters()):
        raise ValueError("AMHF must be frozen before generating a trajectory")

    model = frozen.model
    begin = perf_counter()
    matrix = family.matrix
    carrier, default, physics, _, domain, _ = batch.workset(model)
    if stage == "protected":
        rhs, teacher = batch.host_rows(indices)
        iterate = np.stack([domain.mechanics.complement_rhs(load)[0] for load in rhs])
    elif getattr(family, "hp_data", None) is None:
        parents = family.record["parent_tasks"]
        recipes = tuple(parents + index * len(batch.explicit_stages) + batch.explicit_stages.index(stage)
                        for index in indices)
        rhs, teacher, iterate = batch.prepare_host(recipes, epoch=0)
    else:
        selected = set(indices)
        recipes = {parent: recipe for recipe, (parent, entry, _) in enumerate(family.hp_data.recipes)
                   if parent in selected and entry is not None and entry["stage"] == stage}
        if recipes.keys() != selected:
            raise ValueError("The curated HP parent lacks the requested qualified anchor")
        cached = [family.sample_cached_iterate(recipes[index]) for index in indices]
        if any(value is None for value in cached):
            raise ValueError("The curated HP rollout requires the selected nonprotected anchor to be materialized")
        rhs, teacher = batch.host_rows(indices)
        iterate = np.stack(cached)
    if any(not np.any(load) or _relative(load - matrix @ target, load) >= STRICT_TOLERANCE
           for load, target in zip(rhs, teacher, strict=True)):
        raise ValueError("On-policy generation requires a strict original-CSR parent teacher")
    frames = []
    for index in indices:
        u, q = family.sample_state(index)
        frame = default if u is family.U and q is family.Q else domain.frame(u, q, dt_s=family.dt_s)
        frames.append(carrier.stage_frame(frame, time_step_s=family.dt_s) if batch.resident_hot_path else frame)
    protected = domain.binding.decoder.protected
    alive = list(range(len(indices)))
    workset_seconds = perf_counter() - begin
    identity = dict(checkpoint_sha256=frozen.checkpoint_sha256, checkpoint_step=CHECKPOINT_STEP,
                    anchor=stage, execution_policy=batch.execution_policy, optimizer_updates=0,
                    teacher_tolerance=STRICT_TOLERANCE, workset_seconds=workset_seconds)
    for step in range(1, horizons[-1] + 1):
        if not alive:
            break
        started = perf_counter()
        residuals = np.stack([rhs[row] - matrix @ iterate[row] for row in alive])
        current_frames = tuple(frames[row] for row in alive)
        if batch.resident_hot_path:
            r = torch.as_tensor(residuals, dtype=torch.float64, device=batch.device)
            prepared = carrier.pack_device(current_frames, r)
        else:
            prepared = carrier.pack(current_frames, residuals, time_step_s=family.dt_s)
        try:
            fine, coarse = (mode.detach().cpu().numpy() for mode in batch._decoded_modes(model, carrier, prepared, physics))
        except ResidentPrecisionError as error:
            for row in alive:
                yield RolloutStage(indices[row], step, None, None, None, dict(
                    identity, status="ACTION_REJECTED", reason="RESIDENT_PRECISION_ERROR", detail=str(error)))
            return
        proceed = []
        for position, row in enumerate(alive):
            load, target, old = rhs[row], teacher[row], iterate[row]
            candidate, action = _action_transition(matrix, load, old, target, protected, fine[position], coarse[position])
            if diagnostics is not None:
                diagnostics(indices[row], step, residuals[position], fine[position], coarse[position], action)
            metadata = dict(identity, action=action, elapsed_step_batch_seconds=perf_counter() - started)
            if candidate is None:
                yield RolloutStage(indices[row], step, None, None, None, dict(
                    metadata, status="ACTION_REJECTED", reason=action["reason"]))
                continue
            iterate[row] = candidate
            residual = load - matrix @ candidate
            remainder = _relative(residual, load)
            if remainder < STRICT_TOLERANCE:
                yield RolloutStage(indices[row], step, None, None, None, dict(
                    metadata, status="NUMERICAL_FLOOR", stage_over_parent_rhs=_number(remainder)))
                continue
            proceed.append(row)
            if step not in horizons:
                continue
            correction, certificate = _qualified_target(matrix, load, residual, target, candidate, solve_correction)
            certificate.update(metadata, status="STRICT_TEACHER" if correction is not None else "NUMERICALLY_UNRESOLVED",
                               stage_over_parent_rhs=_number(remainder), stage_rhs_norm=_number(norm(residual)),
                               parent_rhs_norm=_number(norm(load)),
                               source_teacher_relative=_number(_relative(load - matrix @ target, load)))
            goals = getattr(family, "goals", None)
            if correction is not None and goals is not None:
                certificate["target_goal_abs_max_m"] = _number(np.max(np.abs(goals @ correction), initial=0.))
            yield RolloutStage(indices[row], step, candidate, residual, correction, certificate)
        alive = proceed

def _pilot_main():
    import argparse
    import json
    from statistics import median
    import sys

    from scripts.amhf_p12.sampling import load_teacher_admission
    from scripts.amhf_p12.sparse_train import NATIVE_CURRICULUM, NativeSparseBatch, ResidentCache

    parser = argparse.ArgumentParser(description="Run a bounded train-only frozen AMHF rollout pilot")
    parser.add_argument("bank", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("admission", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--operator", action="append", required=True, metavar="FAMILY:DT")
    parser.add_argument("--parents", type=int, default=8, choices=range(2, 33, 2))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--native-library", type=Path)
    parser.add_argument("--native-library-sha256")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "amhf_p11"))
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    device = torch.device(args.device)
    inputs = {name: bank.pin(getattr(args, name)) for name in ("bank", "plan", "checkpoint", "admission")}
    bank.put(args.output / "PILOT_PROGRAM.json", dict(
        inputs=inputs, operators=args.operator, parents_per_operator=args.parents,
        device=args.device, anchors=["protected"], horizons=HORIZONS, optimizer_updates=0,
        stopping="Frozen checkpoint or native/teacher guard mismatch, explicit numerical exclusion, or GPU lease deadline.",
        tolerance=STRICT_TOLERANCE, source=bank.pin(__file__)))
    frozen = load_frozen_model(args.checkpoint, args.plan, device)
    frozen.verify()
    execution = "reference"
    if device.type == "cuda":
        from train_residual_pse import load_training_library

        if not args.native_library or frozen.run_config.get("native_library_sha256") != args.native_library_sha256:
            raise ValueError("CUDA pilot requires the exact selected model's native runtime pin")
        load_training_library(args.native_library, args.native_library_sha256, device)
        execution = frozen.run_config["execution_policy"]
        torch.cuda.reset_peak_memory_stats(device)
    plan = bank.read(args.plan)
    strict_groups = load_teacher_admission(
        args.admission, inputs["admission"]["sha256"], inputs["bank"]["sha256"])
    pending = set(args.operator)
    reports = []
    for family in bank.load_family(args.bank, "train"):
        key = family.record["family"], family.dt_s, family.record["matrix"]["matrix_digest"]
        label = f"{key[0]}:{key[1]}"
        if label not in pending:
            continue
        _, strict = strict_groups[key]
        ordered = sorted(strict)
        if len(ordered) < args.parents:
            raise ValueError(f"{label} lacks enough distinct strict pilot parents")
        indices = [ordered[i] for i in np.linspace(0, len(ordered) - 1, args.parents, dtype=int)]
        cache = ResidentCache(1_500_000_000)
        batch = NativeSparseBatch(
            family, frozen.model, device, plan, cache, partition_size=frozen.run_config["partition_size"],
            goal_floor_m=1e-4, native_curriculum=NATIVE_CURRICULUM, execution_policy=execution)
        started = perf_counter()
        batch_reports = []
        for offset in range(0, len(indices), 2):
            rows, stored = [], {}
            began = perf_counter()
            for item in iter_guarded_rollout(batch, frozen, indices[offset:offset+2]):
                if item.loader_eligible:
                    stored[f"parent_{item.parent_index}_model_{item.step}"] = item.iterate
                rows.append(dict(parent_index=item.parent_index, horizon=item.step,
                                 loader_eligible=item.loader_eligible, **item.certificate))
            command_elapsed = perf_counter() - began
            stem = args.output / f"{key[0]}_{key[1]}_{offset:04d}"
            with stem.with_suffix(".npz.tmp").open("xb") as stream:
                np.savez(stream, **stored)
            shard = stem.with_suffix(".npz")
            stem.with_suffix(".npz.tmp").replace(shard)
            metadata = dict(operator=key, elapsed_s=command_elapsed, rows=rows, iterate_shard=bank.pin(shard))
            bank.put(stem.with_suffix(".json"), metadata)
            batch_reports.append(metadata)
            print(label, offset, round(command_elapsed, 3), len(stored), flush=True)
        reports.append(dict(operator=key, elapsed_s=perf_counter()-started, batches=batch_reports,
                            steady_seconds_per_parent=median(row["elapsed_s"] / 2 for row in batch_reports[1:])
                            if len(batch_reports) > 1 else None))
        del batch
        cache.clear()
        pending.remove(label)
        if not pending:
            break
    if pending:
        raise ValueError(f"Unknown or unavailable TRAIN operators: {sorted(pending)}")
    frozen.verify()
    result = dict(status="PILOT_FINISHED", reports=reports, execution_policy=execution,
                  torch=torch.__version__, weights_sha256_before_after=frozen.tensor_sha256,
                  optimizer_updates=0, python=sys.version)
    if device.type == "cuda":
        result.update(cuda_peak_bytes=torch.cuda.max_memory_allocated(device),
                      cuda_reserved_peak_bytes=torch.cuda.max_memory_reserved(device))
    temporary = args.output / "PILOT.json.tmp"
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(args.output / "PILOT.json")


if __name__ == "__main__":
    _pilot_main()
