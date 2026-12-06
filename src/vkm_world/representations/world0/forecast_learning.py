"""Adapt a qualified PSE proposal to the mechanical solver hook."""

from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np
from scipy import sparse

from .correction_contract import _relative, assess_correction, guarded_correction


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


class PhysicalPseAction:
    """Run the actual encoder/processor/decoder on the current causal substep."""

    def __init__(self, binding, *, goal_rows=None, baseline=None, iterate=None, exact=None,
                 guard_options=None, min_seed_gain=1e-8, compare_corrector=False, audit_baseline_iterate=None,
                 local_reach=None):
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
        self.witnesses = []

    def __call__(self, rhs, context):
        binding = self.binding
        if context.operator_sha256 != binding.operator_sha256:
            raise ValueError("PSE operator differs from the native substep")
        started = perf_counter()
        frame = binding.frame(context)
        schema = getattr(binding.model, "schema", None)
        context_options = {"time_step_s": context.dt_s} if getattr(schema, "residual_conditioned", False) else {}
        proposed = binding.model.propose(binding.carrier, frame, rhs,
                                         operator_sha256=binding.operator_sha256,
                                         global_action=binding.global_action, **context_options)
        elapsed = perf_counter() - started
        decoder = binding.carrier.binding.decoder
        base = proposed.global_seed + proposed.protected_bypass
        reference = None if self.baseline is None else self.baseline(rhs.copy())
        guarded = guarded_correction(
            decoder.matrix, rhs, base, proposed.learned_complement,
            goal_rows=self.goal_rows, reference=reference, protected_basis=decoder.protected,
            iterative_solve=self.iterate, exact_solve=self.exact, **self.guard_options,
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
        ))
        if selected is None:
            raise ValueError("PSE and its declared physical corrector failed the native numerical gate")
        return selected.direction
