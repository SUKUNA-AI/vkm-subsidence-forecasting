"""Adapt a qualified PSE proposal to the mechanical solver hook."""

from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np
from scipy import sparse

from .correction_contract import _relative, assess_correction, guarded_correction
from .pse_decoder import ResidentPrecisionError


_ACCEPTED_LEARNED = ("RAW_ACCEPTED", "SCALED_COMPLEMENT", "WARM_ITERATIVE")


def measure_seed_gain(matrix, rhs, base, candidate, *, min_gain):
    """Measure the original residual gain resolved at the working FP64 precision."""
    if isinstance(min_gain, bool) or not np.isfinite(min_gain) or not 0 <= min_gain < 1:
        raise ValueError("Invalid minimum learned residual gain")
    vectors = tuple(np.asarray(value) for value in (rhs, base, candidate) if value is not None)
    if any(value.dtype != np.float64 or value.shape != (matrix.shape[0],) or not np.isfinite(value).all()
           for value in vectors):
        return dict(accepted=False, reason="INVALID_VECTOR", base=None, candidate=None, relative_gain=None)
    if not np.any(rhs):
        return dict(accepted=False, reason="ZERO_RHS", base=None, candidate=None, relative_gain=None)
    if candidate is None or np.array_equal(candidate, base):
        return dict(accepted=False, reason="UNCHANGED_SEED", base=None, candidate=None, relative_gain=None)
    original = assess_correction(matrix, rhs, base).relative_residual
    proposed = assess_correction(matrix, rhs, candidate).relative_residual
    if not np.isfinite(original) or not np.isfinite(proposed):
        return dict(accepted=False, reason="NONFINITE_RESIDUAL", base=None, candidate=None, relative_gain=None)
    gain = (original - proposed) / original if original > 0 else 0.
    evidence = dict(accepted=False, reason="NO_RESOLVED_RESIDUAL_GAIN", base=original,
                    candidate=proposed, relative_gain=gain, roundoff_bound=None)
    if proposed >= original or gain < min_gain:
        return evidence
    absolute = abs(matrix)
    count = int(np.diff(absolute.tocsr().indptr).max()) if sparse.issparse(matrix) else matrix.shape[1]
    product_epsilon = (count + 1) * np.finfo(np.float64).eps
    if product_epsilon >= 1:
        return evidence
    with np.errstate(over="ignore", invalid="ignore"):
        budget = 2 * np.abs(rhs) + absolute @ np.abs(base) + absolute @ np.abs(candidate)
    if not np.isfinite(budget).all():
        return {**evidence, "reason": "UNRESOLVED_ARITHMETIC"}
    # Bound both independent residual evaluations, including subnormal arithmetic.
    underflow = np.full(rhs.shape, 2 * (count + 1) * np.nextafter(0., 1.))
    noise = product_epsilon / (1. - product_epsilon) * _relative(budget, rhs) + _relative(underflow, rhs)
    if not np.isfinite(noise):
        return {**evidence, "reason": "UNRESOLVED_ARITHMETIC"}
    accepted = bool(original - proposed > noise)
    return {**evidence, "accepted": accepted, "roundoff_bound": noise,
            "reason": "IMPROVED" if accepted else "GAIN_BELOW_ROUNDOFF"}


def best_residual_line(matrix, rhs, base, direction):
    """Minimize the unweighted original residual along a positive direction."""
    image = matrix @ direction
    norm = np.linalg.norm(image)
    if not norm or not np.isfinite(norm):
        return base.copy()
    scale = float(((rhs - matrix @ base) @ (image / norm)) / norm)
    return base.copy() if not np.isfinite(scale) or scale <= 0. else base + scale * direction


def best_residual_modes(matrix, rhs, base, modes):
    """Use a nonnegative two-direction residual step with safe rank-one limits."""
    if len(modes) != 2:
        raise ValueError("Full-domain safeguard requires one fine and one coarse mode")
    remainder = rhs - matrix @ base
    images = np.column_stack([matrix @ mode for mode in modes])
    norms = np.linalg.norm(images, axis=0)
    candidates = [(np.zeros_like(rhs), np.zeros(2), np.linalg.norm(remainder))]
    for index in range(2):
        if not np.isfinite(norms[index]) or norms[index] == 0.:
            continue
        coefficient = (remainder @ (images[:, index] / norms[index])) / norms[index]
        if np.isfinite(coefficient) and coefficient > 0.:
            scale = np.zeros(2)
            scale[index] = coefficient
            update = coefficient * modes[index]
            candidates.append((update, scale, np.linalg.norm(remainder - matrix @ update)))
    if np.isfinite(norms).all() and np.all(norms > 0.):
        scale, _, rank, _ = np.linalg.lstsq(images / norms, remainder, rcond=1e-10)
        scale = scale / norms
        if rank == 2 and np.isfinite(scale).all() and np.all(scale > 0.):
            update = modes[0] * scale[0] + modes[1] * scale[1]
            candidates.append((update, scale, np.linalg.norm(remainder - matrix @ update)))
    update, scale, norm = min(candidates, key=lambda row: row[2])
    return update, dict(fine_weight=float(scale[0]), coarse_weight=float(scale[1]),
                        original_relative_residual=float(norm / max(np.linalg.norm(rhs), np.finfo(float).tiny)))


@dataclass(frozen=True)
class FixedPartitionSeed:
    """Original global seed followed by a fixed, work-projected local correction."""
    mechanics: object
    global_action: object = None

    @property
    def operator_sha256(self):
        return self.mechanics.decoder.operator_sha256

    def __call__(self, rhs, *, operator_sha256):
        if operator_sha256 != self.operator_sha256:
            raise ValueError("Deterministic partition action changed operator")
        decoder = self.mechanics.decoder
        base, remainder = self.mechanics.complement_rhs(rhs)
        if self.global_action is not None:
            global_seed = self.global_action(rhs, operator_sha256=operator_sha256)
            projected, _ = self.mechanics.complement_rhs(rhs, global_seed)
            base = best_residual_line(decoder.matrix, rhs, base, projected - base)
            remainder = rhs - decoder.matrix @ base
        local = self.mechanics.local_precondition(remainder)
        zeros = np.zeros(decoder.lift.shape[1])
        combined = decoder.components(rhs, zeros, global_seed=base + local).value
        return best_residual_line(decoder.matrix, rhs, base, combined - base)


def refine_learned_seed(matrix, rhs, base, proposal, *, propose, updates):
    """Apply bounded nonlinear residual updates before passing a fixed seed to PCG.

    Only the learned complement is retained. The projection in the decoder
    preserves the original exact protected contribution through every update.
    """
    if proposal is None or updates == 0:
        return proposal, []
    direction = np.asarray(proposal, dtype=np.float64)
    log = []
    for _ in range(updates):
        candidate = base + direction
        residual = rhs - matrix @ candidate
        try:
            increment = propose(residual)
        except ResidentPrecisionError as error:
            log.append({"accepted": False, "reason": "RESIDENT_PRECISION_REJECTED", "error": str(error)})
            break
        update = np.asarray(increment, dtype=np.float64)
        image = matrix @ update
        scale = np.linalg.norm(image)
        if not np.isfinite(scale) or scale == 0.:
            break
        # Minimize the original residual on this one direction. No learned or
        # nonlinear map participates in PCG's preconditioner.
        step = float((residual @ (image / scale)) / scale)
        if not np.isfinite(step) or step <= 0.:
            break
        improved = direction + step * update
        record = measure_seed_gain(matrix, rhs, candidate, base + improved, min_gain=0.)
        log.append({**record, "step": step})
        if not record["accepted"]:
            break
        direction = improved
    return direction, log


class LocalCorrectionReach:
    """Conservative row-support bound for any learned direction plus its protected projection."""

    def __init__(self, decoder):
        self.matrix = decoder.matrix
        pattern = self.matrix.astype(bool)
        pattern.eliminate_zeros()
        support = sparse.hstack((decoder.lift.astype(bool), decoder.protected.astype(bool)), format="csr")
        support.eliminate_zeros()
        affected = pattern @ support
        self.outside = np.diff(affected.indptr) == 0

    def __call__(self, rhs, base):
        remainder = rhs - self.matrix @ base
        defect = _relative(np.where(self.outside, remainder, 0.), rhs)
        return dict(untouched_rows=int(np.count_nonzero(self.outside)), original_rows=rhs.size,
                    stable_base_residual=_relative(remainder, rhs),
                    untouched_relative_residual=defect,
                    scope="Any lifted local direction at this fixed base, before the physical corrector")


@dataclass(frozen=True)
class PseBinding:
    model: object
    carrier: object
    operator_sha256: str
    frame: object
    global_action: object = None
    neural_precision: str | None = None
    fast_graph: bool = False


class PhysicalPseAction:
    """Run the actual encoder/processor/decoder on the current causal substep."""

    def __init__(self, binding, *, goal_rows=None, baseline=None, iterate=None, exact=None,
                 guard_options=None, min_seed_gain=1e-8, compare_corrector=False, audit_baseline_iterate=None,
                 local_reach=None, residual_updates=0, safeguard_original_seed=False):
        self.binding = binding
        self.goal_rows = goal_rows
        self.baseline = baseline
        self.iterate = iterate
        self.exact = exact
        self.guard_options = dict(guard_options or {})
        self.min_seed_gain = min_seed_gain
        self.compare_corrector = compare_corrector
        self.audit_baseline_iterate = audit_baseline_iterate
        self.local_reach = local_reach
        if type(residual_updates) is not int or not 0 <= residual_updates <= 4:
            raise ValueError("Residual updates must be a bounded nonnegative integer")
        self.residual_updates = residual_updates
        self.safeguard_original_seed = safeguard_original_seed
        self.witnesses = []

    def __call__(self, rhs, context):
        binding = self.binding
        if context.operator_sha256 != binding.operator_sha256:
            raise ValueError("PSE operator differs from the native substep")
        started = perf_counter()
        frame = binding.frame(context)
        schema = getattr(binding.model, "schema", None)
        context_options = {"time_step_s": context.dt_s} if getattr(schema, "residual_conditioned", False) else {}
        if binding.neural_precision is not None:
            context_options["neural_precision"] = binding.neural_precision
        if binding.fast_graph:
            context_options["fast_graph"] = True
        def propose(residual):
            options = {"separate_overlap": True} if self.safeguard_original_seed else {}
            return binding.model.propose(binding.carrier, frame, residual,
                                         operator_sha256=binding.operator_sha256,
                                         global_action=binding.global_action, **context_options, **options)

        decoder = binding.carrier.binding.decoder
        reference_required = any(self.guard_options.get(key) is not None for key in (
            "goal_absolute_tolerance", "energy_relative_tolerance"))
        if reference_required and self.baseline is None:
            raise ValueError("The original goal or energy admission requires an exact reference")
        proposal_error = None
        try:
            proposed = propose(rhs)
        except ResidentPrecisionError as error:
            proposed = None
            proposal_error = str(error)
        base = np.zeros_like(rhs) if proposed is None else proposed.global_seed + proposed.protected_bypass
        raw_direction = None if proposed is None else proposed.learned_complement
        initial = raw_direction
        mode_step = None
        if self.safeguard_original_seed and initial is not None:
            modes = getattr(proposed, "learned_modes", None)
            if modes is None:
                initial = best_residual_line(decoder.matrix, rhs, base, initial) - base
            else:
                initial, mode_step = best_residual_modes(decoder.matrix, rhs, base, modes)
        direction, updates = refine_learned_seed(
            decoder.matrix, rhs, base, initial,
            propose=lambda residual: propose(residual).learned_complement,
            updates=self.residual_updates,
        )
        elapsed = perf_counter() - started
        oracle_start = perf_counter()
        reference = None if self.baseline is None else self.baseline(rhs.copy())
        oracle_seconds = perf_counter() - oracle_start if self.baseline is not None else 0.
        guarded = guarded_correction(
            decoder.matrix, rhs, base, direction,
            goal_rows=self.goal_rows, reference=reference, protected_basis=decoder.protected,
            iterative_solve=self.iterate, exact_solve=self.exact,
            prefer_original_seed=self.safeguard_original_seed, proposal_error=proposal_error,
            **self.guard_options,
        )
        selected = guarded.selected
        seed = None
        if selected is not None and selected.route in _ACCEPTED_LEARNED:
            seed = guarded.safeguarded if selected.route == "WARM_ITERATIVE" else selected
        gain = measure_seed_gain(decoder.matrix, rhs, base, None if seed is None else seed.direction,
                                 min_gain=self.min_seed_gain)
        proposal = guarded.safeguarded or guarded.raw
        reach = None if self.local_reach is None else self.local_reach(rhs, base)
        attempted_gain = None if proposal is None or proposal is seed else measure_seed_gain(
            decoder.matrix, rhs, base, proposal.direction, min_gain=self.min_seed_gain)
        matched = None
        warm = getattr(self.iterate, "last_run", None) if guarded.iterative is not None else None
        if (self.compare_corrector and guarded.iterative is not None and
                guarded.iterative.route == "WARM_ITERATIVE"):
            cold_runner = self.audit_baseline_iterate or self.iterate
            try:
                cold = cold_runner(rhs.copy(), base.copy())
            except (ArithmeticError, RuntimeError, ValueError):
                matched = getattr(cold_runner, "last_run", None)
            else:
                assessment = assess_correction(decoder.matrix, rhs, cold, goal_rows=self.goal_rows,
                                               reference=reference, **self.guard_options)
                matched = {**(getattr(cold_runner, "last_run", None) or {}), "passed": assessment.passed}

        def summarize(trial):
            return None if trial is None else dict(
                route=trial.route, assessment=None if trial.assessment is None else {
                    key: None if isinstance(value, float) and not np.isfinite(value) else value
                    for key, value in asdict(trial.assessment).items()
                },
                seconds=trial.seconds, error=trial.error,
            )

        self.witnesses.append(dict(
            context=context.provenance(), protected_base_relative_residual=gain["base"],
            inference_and_decode_s=elapsed, alpha=guarded.alpha, raw=summarize(guarded.raw),
            safeguarded=summarize(guarded.safeguarded), iterative=summarize(guarded.iterative),
            exact_residual=summarize(guarded.exact_residual), fallback=summarize(guarded.fallback),
            selected=summarize(selected), elapsed_s=perf_counter()-started, learned_linear=gain["accepted"],
            seed_gain=gain, warm_corrector=warm, matched_deterministic_corrector=matched,
            attempted_seed_gain=attempted_gain, local_reach=reach,
            residual_updates=updates, exact_reference_required=reference_required,
            exact_reference_seconds=oracle_seconds,
            original_residual_mode_step=mode_step,
            raw_model_seed_gain=measure_seed_gain(decoder.matrix, rhs, base,
                None if raw_direction is None else base + raw_direction,
                min_gain=self.min_seed_gain),
            safeguarded_model_seed_gain=measure_seed_gain(decoder.matrix, rhs, base,
                None if direction is None else base + direction, min_gain=self.min_seed_gain),
        ))
        if selected is None:
            raise ValueError("PSE and its declared physical corrector failed the native numerical gate")
        return selected.direction
