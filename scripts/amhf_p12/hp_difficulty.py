"""Bounded outgoing-action diagnostics for exact HP TRAIN recipes.

This is a read-only diagnostic, not a teacher generator or a training route.
Incoming HARD certificates are never treated as outgoing difficulty labels.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

from scripts.amhf_p12.hp_focus import recipe_from_metadata, select_focus
from scripts.amhf_p12.hp_checkpoint import CHECKPOINT_STEP, matches_selected_checkpoint

SCHEMA = "vkm.amhf.hp-outgoing-difficulty/1"
LIMIT = 1e-10


def _norm(x):
    n = float(np.linalg.norm(x))
    if not np.isfinite(n):
        raise ValueError("Nonfinite diagnostic norm")
    return n


def oracle_metrics(matrix, residual, fine, coarse):
    """FP64 residual-space oracle; not the authoritative physical safeguard."""
    r, f, c = (np.asarray(x, dtype=np.float64) for x in (residual, fine, coarse))
    if r.ndim != 1 or f.shape != r.shape or c.shape != r.shape or matrix.shape != (len(r), len(r)):
        raise ValueError("Mismatched native diagnostic vectors")
    if not all(np.isfinite(x).all() for x in (r, f, c)):
        raise ValueError("Nonfinite diagnostic input")
    n = _norm(r)
    if n <= 0.:
        raise ValueError("Zero residual cannot define relative model difficulty")
    unit = r / n
    images = np.column_stack((matrix @ f, matrix @ c))
    norms = np.array([_norm(images[:, j]) for j in range(2)])
    valid = norms > 0.
    raw_image = (images[:, 0] + images[:, 1]) / n
    raw = _norm(unit - raw_image)
    amplitude = _norm(raw_image)
    alignment = float(np.clip(unit @ (raw_image / amplitude), -1., 1.)) if amplitude else None
    # Include the raw positive combination, zero and both rays. This also
    # ensures that the diagnostic cone cannot be worse than the raw action.
    candidates = [1., raw]
    for j in np.flatnonzero(valid):
        v = images[:, j] / norms[j]
        candidates.append(_norm(unit - max(0., float(unit @ v)) * v))
    rank, singular, span = 0, np.zeros(0), 1.
    if np.any(valid):
        basis = images[:, valid] / norms[valid]
        weights, _, rank, singular = np.linalg.lstsq(basis, unit, rcond=1e-10)
        span = _norm(unit - basis @ weights)
        if np.all(weights >= 0.):
            candidates.append(span)
    cone = min(candidates)
    image_ratios = norms / n
    if not np.isfinite(image_ratios).all():
        raise ValueError("Nonfinite channel action ratio")
    channel_cosine = (float(np.clip((images[:, 0] / norms[0]) @ (images[:, 1] / norms[1]), -1., 1.))
                      if np.all(valid) else None)
    cancellation = float(image_ratios.sum() / amplitude) if amplitude else None
    if cancellation is not None and not np.isfinite(cancellation):
        cancellation = None
    # The rank-truncated span is a numerical diagnostic, not a rigorous bound
    # when a discarded singular direction is active in the actual proposal.
    return dict(raw_algebraic_stage_ratio=raw, diagnostic_cone_stage_ratio=cone,
                diagnostic_span_stage_ratio=span, resolved_rank=int(rank),
                singular_values=singular.tolist(), action_amplitude_ratio=amplitude,
                residual_action_cosine=alignment,
                fine_image_over_residual=float(image_ratios[0]),
                coarse_image_over_residual=float(image_ratios[1]),
                fine_coarse_image_cosine=channel_cosine, cancellation_ratio=cancellation)


def choose_probes(family, per_operator, seed):
    """Fixed, distinct-parent sample across available TRAIN strata."""
    rows = [recipe_from_metadata(0, i, family.sample_metadata(i))
            for i in family.supervised_indices()]
    if not rows:
        return [], None
    chosen, report = select_focus(rows, per_operator, seed=seed, parent_cap=1)
    return sorted(i for _, i in chosen), report


def _identity(family, index):
    row = family.sample_metadata(index)
    recipe_from_metadata(0, index, row)
    _, stage, _ = family.hp_data.recipe(index)
    if stage is None or stage["stage_id"] != row["stage_id"]:
        raise ValueError("Probe stage does not bind the exact loader recipe")
    return dict({k: row[k] for k in ("parent_id", "recipe_id", "stage_id", "stage", "origin",
                                      "carrier", "operator_sha256", "dt_s", "state_sha256")},
                operator_id=family.record["operator_id"], recipe_index=index,
                iterate_sha256=stage["iterate_sha256"])


def evaluate_action(matrix, b, dstar, base, fine, coarse, goals, guard):
    """Score a proposal from this exact input, with an independent CSR readback.

    guard is the existing physical action transition, not the oracle above.
    It returns (accepted iterate or None, action metadata).
    """
    r = b - matrix @ base
    t = dstar - base
    rn, bn = _norm(r), _norm(b)
    if rn <= 0. or bn <= 0. or _norm(r - matrix @ t) / rn >= LIMIT:
        raise ValueError("Probe has no resolved strict FP64 correction target")
    result = oracle_metrics(matrix, r, fine, coarse)
    raw = base + fine + coarse
    raw_residual = _norm(b - matrix @ raw)
    candidate, details = guard()
    applied = base if candidate is None else candidate
    guarded_residual = _norm(b - matrix @ applied)
    g = np.asarray(goals, dtype=np.float64)
    if g.ndim != 2 or g.shape[1] != len(b) or not np.isfinite(g).all():
        raise ValueError("Probe observation covectors do not bind the operator")
    raw_goal = np.abs(g @ (dstar - raw))
    guarded_goal = np.abs(g @ (dstar - applied))
    if not np.isfinite(raw_goal).all() or not np.isfinite(guarded_goal).all():
        raise ValueError("Nonfinite goal readback")
    result.update(raw_stage_ratio=raw_residual / rn, raw_parent_ratio=raw_residual / bn,
                  guarded_stage_ratio=guarded_residual / rn, guarded_parent_ratio=guarded_residual / bn,
                  guard_accepted=candidate is not None, guard_reason=details["reason"],
                  raw_goal_abs=raw_goal.tolist(), guarded_goal_abs=guarded_goal.tolist(),
                  parent_rhs_norm=bn, stage_rhs_norm=rn)
    if not all(np.isfinite(result[k]) for k in ("raw_stage_ratio", "raw_parent_ratio",
                                                "guarded_stage_ratio", "guarded_parent_ratio")):
        raise ValueError("Nonfinite original residual ratio")
    return result


def run(args):
    from scripts.amhf_p12 import native_bank as bank

    source = bank.pin(args.bank)
    weights = bank.pin(args.checkpoint)
    plan_pin = bank.pin(args.plan)
    document = bank.read(args.bank)
    if source["sha256"] != args.bank_sha256 or document["schema"] != bank.HP_SCHEMA:
        raise ValueError("Difficulty index requires the exact HP TRAIN bank")
    if not matches_selected_checkpoint(weights["sha256"]):
        raise ValueError("Difficulty probes require frozen selected checkpoint 28160")
    if not 1 <= args.per_operator <= 64 or args.seed < 0:
        raise ValueError("Use a bounded positive probe cap and nonnegative seed")
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.plan_only:
        frozen = None
        execution = None
    else:
        import torch
        from scripts.amhf_p12.hp_residuals import load_frozen_model
        from scripts.amhf_p12.sparse_train import NativeSparseBatch, NATIVE_CURRICULUM, ResidentCache
        from scripts.amhf_p12.hp_storage import _vector_sha
        from scripts.amhf_p12.hp_residuals import _action_transition
        from scripts.amhf_p12.hp_hard_bank import _stop_requested
        from vkm_world.representations.world0.pse_decoder import ResidentPrecisionError

        p11 = str(Path(__file__).resolve().parents[1] / "amhf_p11")
        if p11 not in sys.path:
            sys.path.insert(0, p11)
        device = torch.device(args.device)
        frozen = load_frozen_model(args.checkpoint, args.plan, device)
        frozen.verify()
        execution = "reference"
        if device.type == "cuda":
            from train_residual_pse import load_training_library

            expected = frozen.run_config.get("native_library_sha256")
            if (not args.native_library or args.native_library_sha256 != expected
                    or bank.sha(args.native_library) != expected):
                raise ValueError("CUDA difficulty probes require the pinned native library and existing lease")
            load_training_library(args.native_library, expected, device)
            execution = frozen.run_config["execution_policy"]
        cache = ResidentCache(1_500_000_000)
        plan = bank.read(args.plan)
    operators = []
    stopped = False
    for family in bank.load_family(args.bank, "train"):
        indices, selection = choose_probes(family, args.per_operator,
                                          args.seed ^ int(family.record["operator_id"][:12], 16))
        rows = [dict(_identity(family, i), status="NOT_MEASURED") for i in indices]
        operators.append(dict(operator_id=family.record["operator_id"], selection=selection, rows=rows))
        if frozen is None or not rows:
            continue
        batch = NativeSparseBatch(family, frozen.model, device, plan, cache,
                                  partition_size=frozen.run_config["partition_size"], goal_floor_m=1e-4,
                                  native_curriculum=NATIVE_CURRICULUM, execution_policy=execution)
        try:
            with torch.inference_mode():
                for start in range(0, len(rows), 2):
                    if _stop_requested():
                        stopped = True
                        break
                    pair = indices[start:start+2]
                    carrier, prepared, target, rhs, base, residual, physics = batch.prepare(
                        frozen.model, pair, epoch=0)
                    host = [x.detach().cpu().numpy().copy() for x in (rhs, target, base, residual)]
                    valid = []
                    for j, index in enumerate(pair):
                        row = rows[start+j]
                        b, dstar, x, runtime_r = (v[j] for v in host)
                        r = b - family.matrix @ x
                        rn = _norm(r)
                        if _vector_sha(x) != row["iterate_sha256"] or rn <= 0.:
                            row.update(status="NOT_QUALIFIED", reason="EXACT_ITERATE_OR_RESIDUAL")
                            continue
                        parity = _norm(runtime_r-r) / rn
                        if parity >= LIMIT or _norm(r-family.matrix@(dstar-x))/rn >= LIMIT:
                            row.update(status="NOT_QUALIFIED", reason="ORIGINAL_CSR_PARITY_OR_CLOSURE")
                            continue
                        valid.append(j)
                        row["runtime_residual_parity"] = parity
                    if not valid:
                        continue
                    try:
                        fine, coarse = (x.detach().cpu().numpy().copy() for x in
                                        batch._decoded_modes(frozen.model, carrier, prepared, physics))
                    except ResidentPrecisionError:
                        for j in valid:
                            rows[start+j].update(status="MODEL_ACTION_INVALID", reason="RESIDENT_PRECISION_ERROR")
                        continue
                    protected = batch.workset(frozen.model)[4].binding.decoder.protected
                    for j in valid:
                        row = rows[start+j]
                        b, dstar, x, _ = (v[j] for v in host)
                        if not np.isfinite(fine[j]).all() or not np.isfinite(coarse[j]).all():
                            row.update(status="MODEL_ACTION_INVALID", reason="NONFINITE_PROPOSAL")
                            continue
                        def guard():
                            return _action_transition(family.matrix, b, x, dstar, protected, fine[j], coarse[j])
                        row.update(status="MEASURED",
                                   metrics=evaluate_action(family.matrix, b, dstar, x, fine[j], coarse[j],
                                                           family.goals, guard))
        finally:
            del batch
            cache.clear()
        if stopped:
            break
        print(family.record["family"], family.dt_s, sum(r["status"] == "MEASURED" for r in rows), flush=True)
    if frozen is not None:
        frozen.verify()
    if bank.pin(args.bank) != source or bank.pin(args.checkpoint) != weights or bank.pin(args.plan) != plan_pin:
        raise ValueError("Difficulty inputs changed during evaluation")
    counts = {status: sum(r["status"] == status for op in operators for r in op["rows"])
              for status in ("MEASURED", "NOT_MEASURED", "NOT_QUALIFIED", "MODEL_ACTION_INVALID")}
    status = ("PLAN_ONLY" if args.plan_only else "PARTIAL_DIAGNOSTIC" if stopped or
              counts["NOT_MEASURED"] or counts["NOT_QUALIFIED"] or counts["MODEL_ACTION_INVALID"]
              or not counts["MEASURED"] else "DIAGNOSTIC_ONLY")
    result = dict(schema=SCHEMA, status=status, bank=source, checkpoint=weights, plan=plan_pin,
                  checkpoint_step=CHECKPOINT_STEP, execution=execution, device=None if args.plan_only else args.device,
                  optimizer_updates=0, seed=args.seed, per_operator=args.per_operator,
                  counts=counts, operators=operators,
                  operators_expected=len(document["families"]), operators_scanned=len(operators),
                  metric_scope="outgoing single action at the exact input recipe; unmeasured stages remain unknown",
                  tensor_sha256=None if frozen is None else frozen.tensor_sha256)
    bank.put(args.output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bank-sha256", required=True)
    parser.add_argument("--per-operator", type=int, default=8)
    parser.add_argument("--seed", type=int, default=261211)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--native-library", type=Path)
    parser.add_argument("--native-library-sha256")
    args = parser.parse_args()
    result = run(args)
    print(result["status"], result["counts"], flush=True)


if __name__ == "__main__":
    main()
