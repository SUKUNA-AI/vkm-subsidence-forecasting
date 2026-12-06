"""Adapt a qualified PSE proposal to the mechanical solver hook."""

from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np

from .correction_contract import assess_correction, guarded_correction


_ACCEPTED_LEARNED = ("RAW_ACCEPTED", "SCALED_COMPLEMENT", "WARM_ITERATIVE")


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
                 guard_options=None):
        self.binding = binding
        self.goal_rows = goal_rows
        self.baseline = baseline
        self.iterate = iterate
        self.exact = exact
        self.guard_options = dict(guard_options or {})
        self.witnesses = []

    def __call__(self, rhs, context):
        binding = self.binding
        if context.operator_sha256 != binding.operator_sha256:
            raise ValueError("PSE operator differs from the native substep")
        started = perf_counter()
        frame = binding.frame(context)
        proposed = binding.model.propose(binding.carrier, frame, rhs,
                                         operator_sha256=binding.operator_sha256,
                                         global_action=binding.global_action)
        elapsed = perf_counter() - started
        decoder = binding.carrier.binding.decoder
        base = proposed.global_seed + proposed.protected_bypass
        reference = None if self.baseline is None else self.baseline(rhs.copy())
        guarded = guarded_correction(
            decoder.matrix, rhs, base, proposed.learned_complement,
            goal_rows=self.goal_rows, reference=reference, protected_basis=decoder.protected,
            iterative_solve=self.iterate, exact_solve=self.exact, **self.guard_options,
        )
        base_check = assess_correction(decoder.matrix, rhs, base)
        selected = guarded.selected
        accepted = (selected is not None and selected.route in _ACCEPTED_LEARNED and
                    np.any(proposed.learned_complement != 0.) and
                    selected.assessment.relative_residual < base_check.relative_residual)

        def summarize(trial):
            return None if trial is None else dict(
                route=trial.route, assessment=None if trial.assessment is None else {
                    key: None if isinstance(value, float) and not np.isfinite(value) else value
                    for key, value in asdict(trial.assessment).items()
                },
                seconds=trial.seconds, error=trial.error,
            )

        self.witnesses.append(dict(
            context=context.provenance(), protected_base_relative_residual=(
                base_check.relative_residual if np.isfinite(base_check.relative_residual) else None),
            inference_and_decode_s=elapsed, alpha=guarded.alpha, raw=summarize(guarded.raw),
            safeguarded=summarize(guarded.safeguarded), iterative=summarize(guarded.iterative),
            exact_residual=summarize(guarded.exact_residual), fallback=summarize(guarded.fallback),
            selected=summarize(selected), elapsed_s=perf_counter()-started, learned_linear=bool(accepted),
        ))
        if selected is None:
            raise ValueError("PSE and its declared physical corrector failed the native numerical gate")
        return selected.direction
