"""Shared, side-effect-free R3 solver steps for pilot, qualification and selection."""
from contextlib import contextmanager
from dataclasses import dataclass
import math

import numpy as np
import torch

from scripts.amhf_p12.hp_r3_action import relative_norm
from scripts.amhf_p12.hp_r32_gates import validate_amplitude
from scripts.amhf_p12.hp_storage import STRICT_LIMIT
from scripts.amhf_p12.sparse_train import NativeBatchPipeline


@contextmanager
def ordered_inputs(batches, order, device):
    """Two owned ingress slots. A prefetched position has no coverage semantics."""
    pipeline = NativeBatchPipeline(device)
    def iterate():
        waiting = None
        for offset, micros in order:
            for micro, (group, indices) in enumerate(micros):
                batch = batches[group]
                ticket = pipeline.submit(batch, indices, epoch=0)
                if waiting is not None:
                    with pipeline.consume(waiting[-1]) as rows:
                        yield (*waiting[:-1], rows)
                waiting = offset, micro, batch, group, indices, ticket
        if waiting is not None:
            with pipeline.consume(waiting[-1]) as rows:
                yield (*waiting[:-1], rows)
    iterator = iterate()
    try:
        yield iterator
    finally:
        iterator.close()
        pipeline.close()


@dataclass
class PreparedStage:
    carrier: object
    packed: object
    target: torch.Tensor
    load: torch.Tensor
    start: torch.Tensor
    residual: torch.Tensor
    physics: object
    balance: object
    anchor: object
    matrix: object
    verifier: object = None
    seed: object = None
    r32: bool = False
    objective_terms: tuple | None = None
    decisions: tuple = ()
    amplitude: tuple[float, float] | None = None

    def closure(self, checks=None):
        # The reconstruction certificate lives on the original stage. Also
        # verify that subtracting Br on both sides preserves that same defect.
        a = self.physics.operator
        t = self.target - self.start
        d = self.anchor.total if self.seed is None else self.seed.displacement
        if self.r32:
            # Trust neither the cached image nor the packed residual. Reapply the
            # original operator to the increment representable at the stage.
            if self.seed is None:
                raise ValueError("Missing R3.2 classical seed")
            actual = (self.start + d) - self.start
            at, image, rest, start_image = a(torch.cat((t, actual, t - actual, self.start))).chunk(4)
            images = torch.cat((at, image, rest))
            if not bool(((self.residual == self.load - start_image)
                         & (actual == d) & (image == self.seed.image)
                         & (self.residual - image == self.seed.remaining)
                         & torch.isfinite(self.seed.remaining)).all()):
                raise ArithmeticError("R3.2 rounded anchor image or residual mismatch")
        elif self.seed is None:
            images = a(torch.cat((t, d, t - d)))
        else:
            at, arem = a(torch.cat((t, t - d))).chunk(2)
            images = torch.cat((at, self.seed.image, arem))
        act, act_d, act_rem = images.chunk(3)
        direct = torch.stack((relative_norm(act - self.residual, self.residual),
                              relative_norm(act_rem - (self.residual - act_d), self.residual)), dim=1)
        if self.verifier is not None:
            upper = self.verifier(a.matrix, t, d, self.residual, images)
            if checks is not None:
                checks.extend(dict(index=i, direct=row, compensated=ref) for i, (row, ref) in
                              enumerate(zip(direct.tolist(), upper.tolist(), strict=True)))
            return upper
        if checks is not None:
            from scripts.amhf_p12.hp_r3_closure import certify
            for i, row in enumerate(direct.tolist()):
                if max(row) < STRICT_LIMIT or not all(map(math.isfinite, row)):
                    continue
                images = torch.stack((act[i], act_d[i], act_rem[i]), 1).cpu().numpy()
                verified = certify(self.matrix, t[i].cpu().numpy(), d[i].cpu().numpy(),
                                   self.residual[i].cpu().numpy(), images)
                checks.append(dict(index=i, direct=row, compensated=verified.tolist()))
                direct[i] = torch.as_tensor(verified, device=t.device)
        return direct

    def evaluate(self, model, *, return_delta=False):
        from scripts.amhf_p12.hp_r3_objective import r3_objective
        delta = model.r3_addition(self.carrier, self.packed,
                                  lift_action=self.physics.lift_action, fast_graph=True)
        if self.seed is not None:
            from scripts.amhf_p12.hp_r31_objective import r31_objective
            fine = self.balance.complement(delta)
            if self.r32:
                from scripts.amhf_p12.hp_r32_objective import r32_bundle
                decisions = []
                options = {} if self.amplitude is None else {"amplitude": self.amplitude}
                result, terms = r32_bundle(self, fine, decisions=decisions, **options)
                self.decisions = tuple(decisions)
                self.objective_terms = terms
            else:
                result = r31_objective(self.physics.operator, self.residual,
                                       self.seed.displacement, fine, self.seed.remaining)
            return (fine, result, delta) if return_delta else (fine, result)
        fine = self.anchor.local + self.balance.complement(delta)
        result = r3_objective(self.physics.operator, self.residual, self.anchor.protected,
                              fine, self.anchor.global_extra)
        return (fine, result, delta) if return_delta else (fine, result)


def prepare_stage(batch, model, indices, device_rows=None):
    if not getattr(batch, "r3_enabled", False) or getattr(batch, "r3_verifier", None) is None:
        raise ValueError("An unbound R3 workset is not an implicit R2 fallback")
    amplitude = getattr(batch, "r32_amplitude", None)
    if amplitude is not None:
        validate_amplitude(amplitude)
        if not (getattr(batch, "r31_enabled", False) and getattr(batch, "r32_enabled", False)):
            raise PermissionError("Amplitude requires a bound R3.2 stage")
    if getattr(batch, "r31_enabled", False):
        from scripts.amhf_p12.hp_r31_anchor import classical_seed
        carrier, _, target, load, start, residual, physics, frames = batch.prepare(
            model, indices, epoch=0, device_rows=device_rows, retain_staged_frames=True, defer_r31_pack=True)
        balance = carrier._r3_balance
        anchor = balance.anchor(residual)
        seed = classical_seed(balance, residual, start, anchor)
        packed = carrier.pack_device(frames, seed.remaining)
        return PreparedStage(carrier, packed, target, load, start, residual, physics, balance,
                             anchor, batch.family.matrix, batch.r3_verifier, seed,
                             r32=getattr(batch, "r32_enabled", False), amplitude=amplitude)
    prepared = batch.prepare(model, indices, epoch=0, device_rows=device_rows)
    carrier, _, _, _, _, residual, _ = prepared
    balance = carrier._r3_balance
    return PreparedStage(*prepared, balance, balance.anchor(residual), batch.family.matrix,
                         getattr(batch, "r3_verifier", None))


@torch.no_grad()
def screen_stage(stage, checks=None):
    if stage.verifier is None:
        raise RuntimeError("The high-accuracy verifier is mandatory for every R3 update")
    closure = stage.closure([] if checks is None else checks)
    if not bool(torch.isfinite(closure).all() & (closure < STRICT_LIMIT).all()):
        raise FloatingPointError(f"Unresolved R3 stage or re-anchored teacher closure: {closure.tolist()}")
    return closure


def loss_components(stage, result):
    loss, raw, guarded, _ = result
    with torch.no_grad():
        # Keep the historical unscaled training metric for dc+h. For the
        # certified action, only the increment surviving addition to x counts.
        if getattr(stage, "r32", False):
            guarded = (stage.start + guarded) - stage.start
        raw_force, guard_force = stage.physics.operator(torch.cat((raw, guarded))).chunk(2)
        r = stage.residual
        return torch.stack((loss.detach(), relative_norm(raw_force-r, r).square(),
                            relative_norm(guard_force-r, r).square()), dim=1)


def _metric_row(matrix, b, x, target, r, raw, guarded, classic, local, coefficients):
    from vkm_world.representations.world0.forecast_learning import measure_seed_gain
    from vkm_world.representations.world0.r3_mechanics import energy_certificate

    # These are trial seeds, not accepted physical steps. Re-evaluate the
    # actual displacement after addition and subtraction in native coordinates.
    start = np.zeros_like(r)
    anchor = (x + classic) - x
    if not energy_certificate(matrix, r, anchor, start).against_zero:
        anchor = start
    trial = (x + guarded) - x
    certificate = energy_certificate(matrix, r, trial, anchor)
    gain = measure_seed_gain(matrix, b, x + anchor, x + guarded, min_gain=1e-8)
    accepted = bool(gain["accepted"] and certificate.against_zero and certificate.against_anchor
                    and coefficients[0] > 0)
    delivered = trial if accepted else anchor
    norm = np.linalg.norm
    rnorm, bnorm = norm(r), norm(b)
    t = target - x
    en, tn = t @ (matrix @ t), norm(t)
    if min(rnorm, bnorm, tn, en) <= 0 or not np.isfinite([rnorm, bnorm, tn, en]).all():
        raise ValueError("Undefined R3 stage metric")
    values = {}
    for name, d in (("base", start), ("anchor", anchor), ("raw", (x + raw) - x),
                    ("nnls", trial), ("guarded", delivered), ("local", local)):
        image = matrix @ d
        error = norm(r - image)
        diff = t - d
        values["q_" + name] = float(error / rnorm)
        values[name + "_residual"] = float(error / bnorm)
        values[name + "_energy"] = math.sqrt(float((diff @ (matrix @ diff)) / en))
        values[name + "_motion"] = float(norm(diff) / tn)
        if name == "raw":
            values["scale"] = float(norm(image) / rnorm)
            values["force_cosine"] = float((r @ image) / rnorm / norm(image)) if np.any(image) else None
    if not all(v is None or math.isfinite(v) for v in values.values()):
        raise FloatingPointError("Nonfinite R3 monitor row")
    return dict(**values, resolved_gain=accepted, learned_used=accepted,
                lambda_local=float(coefficients[0]), lambda_global=float(coefficients[1]),
                physical_ok=bool(energy_certificate(matrix, r, delivered, start).against_zero
                                 or not np.any(delivered)))


@torch.no_grad()
def monitor_rows(bound, model):
    """Read only the pre-bound TRAIN control population, never development data."""
    from scripts.amhf_p12.hp_r3_objective import r3_objective

    previous = model.training
    results = []
    model.eval()
    try:
        for batch, recipes in bound.batches:
            for first in range(0, len(recipes), 2):
                chunk = recipes[first:first+2]
                stage = prepare_stage(batch, model, [row["recipe_index"] for row in chunk])
                screen_stage(stage)
                fine, (_, raw, guarded, scales) = stage.evaluate(model)
                if stage.r32:
                    from scripts.amhf_p12.hp_r32_objective import standalone_action
                    standalone = (stage.seed.displacement + standalone_action(stage, fine)).cpu().numpy()
                a = stage.anchor
                if stage.seed is None:
                    _, _, classic, _ = r3_objective(stage.physics.operator, stage.residual,
                                                    a.protected, a.local, a.global_extra)
                else:
                    classic = stage.seed.displacement
                arrays = [v.detach().cpu().numpy() for v in
                          (stage.load, stage.start, stage.target, stage.residual, raw,
                           guarded, classic, a.protected+a.local, scales)]
                for j, (row, *inputs) in enumerate(zip(chunk, *arrays, strict=True)):
                    metrics = _metric_row(batch.family.matrix, *inputs)
                    if stage.seed is not None:
                        import hashlib
                        b, x, _, r, _, _, dc, _, _ = inputs
                        from vkm_world.representations.world0.r3_mechanics import energy_certificate
                        if not energy_certificate(batch.family.matrix, r, dc, np.zeros_like(r)).against_zero:
                            raise ArithmeticError("Device seed not certified by the CPU monitor")
                        if stage.r32:
                            from vkm_world.representations.world0.r32_ray import is_fatal_ray_reason, select_ray
                            ray = select_ray(batch.family.matrix, b, x, r, dc,
                                             stage.seed.remaining[j].cpu().numpy(), fine[j].cpu().numpy())
                            if (is_fatal_ray_reason(ray.reason) or ray.reason != stage.decisions[j].reason
                                    or ray.policy != stage.decisions[j].policy
                                    or not np.array_equal(ray.guard, inputs[5]) or ray.alpha != inputs[8][0]
                                    or metrics["learned_used"] != (ray.alpha > 0)):
                                raise ArithmeticError("R3.2 direction decision changed during monitor replay")
                            # Keep the R3.1 raw action (dc+h) intact. This is a separate proposal.
                            error = r - stage.matrix @ ((x + standalone[j]) - x)
                            metrics["q_standalone"] = float(np.linalg.norm(error) / np.linalg.norm(r))
                            if not math.isfinite(metrics["q_standalone"]):
                                raise FloatingPointError("Invalid standalone action")
                            metrics.update(alpha_r=ray.alpha_r, work=ray.work, curvature=ray.curvature,
                                           ray_policy=ray.policy, ray_reason=ray.reason)
                        metrics["alpha"] = metrics.pop("lambda_local")
                        del metrics["lambda_global"]
                        metrics.update(r_norm=float(np.linalg.norm(r)), b_norm=float(np.linalg.norm(b)),
                                       anchor_weights=stage.seed.weights[j].tolist(),
                                       anchor_energy_ok=bool(stage.seed.energy_ok[j]))
                        for k, v in (("x", x), ("b", b), ("r", r), ("anchor", dc),
                                     ("remaining", stage.seed.remaining[j].cpu().numpy())):
                            metrics[k + "_sha256"] = hashlib.sha256(v.tobytes()).hexdigest()
                    results.append({**row, **metrics})
    finally:
        model.train(previous)
    if not results:
        raise ValueError("No R3 monitor observations")
    return results
