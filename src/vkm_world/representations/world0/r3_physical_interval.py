"""Bridge native incremental mechanics to one causal R3 forecast pair."""

from dataclasses import replace
from functools import cache

from .forecast_runtime import ForecastMode, TrialRejected
from .physical_forecast_operator import PhysicalForecastOperator, TimedOperator
from .pse_features import readonly
from .r3_mechanics import R3_CONTRACT, R31_CONTRACT, R3ForecastAction, R3Substep


def build_r3_interval(*, contract, identity, event_cursor, cohorts, operator_digest,
                      mechanics, load, finish, stage, propose, classic, goals, adjudicate,
                      guard_options=None, reference=None, iterate=None, reference_substep=None,
                      min_gain=1e-8):
    """Build a PhysicalForecastOperator using the owner's physical equations.

    operator_digest(dt) and mechanics(dt) bind each duration independently.
    load(context) forms the native incremental RHS from the current parent.
    stage(rhs, context) gives x. propose receives the original stage residual
    in R3 and the residual after the rounded classical anchor in R3.1.
    classic(rhs, context) returns the full linear solution on rejection.
    Optional reference(rhs, context) supplies independent numerical checks,
    iterate(rhs, seed, context) is a fixed classical solver.
    finish(context, rhs, solution) returns a PhysicalPhase after the original
    interface, memory and work update. Its inputs are immutable snapshots.
    An optional reference_substep(context) supplies the original retry route.
    """
    if contract not in (R3_CONTRACT, R31_CONTRACT):
        raise ValueError("An explicit R3 interval contract is required")

    def prepare(dt):
        # The runtime prepares both durations before FULL. Load the large
        # mechanics only on demand and share it only across the two halves.
        return TimedOperator(dt, operator_digest(dt), cache(lambda: mechanics(dt)))

    def substep(context, timed, mode):
        if mode is ForecastMode.REFERENCE and reference_substep is not None:
            return reference_substep(context)
        if mode is not ForecastMode.HYBRID:
            raise TrialRejected("No matching R3 interval route")
        model = timed.factors()
        if model.operator_sha256 != timed.digest:
            raise ValueError("R3 interval mechanics changed operator")
        rhs = readonly(load(context))
        action = R3ForecastAction(
            model, contract=contract, stage=stage, propose=propose,
            classic=lambda b: classic(b, context),
            reference=None if reference is None else lambda b: reference(b, context),
            iterate=None if iterate is None else lambda b, seed: iterate(b, seed, context),
            guard_options=guard_options, min_gain=min_gain,
        )
        adapter = R3Substep(
            load=lambda ctx, _: rhs,
            finish=lambda ctx, _, solution: finish(ctx, rhs, solution),
        )
        try:
            phase = adapter(context, replace(timed, factors=action), mode)
            witness, = action.witnesses
            diagnostics = {}
            if contract == R31_CONTRACT:
                diagnostics = dict(r31_proposal=witness.get("proposal"),
                                   r31_seed_gain=witness.get("seed_gain"))
            return replace(phase, work={
                **phase.work,
                **diagnostics,
                "r3_proposal_error": witness.get("proposal_error"),
                "r3_attempts": witness["attempts"],
            })
        finally:
            if context.phase != "HALF1":
                timed.factors.cache_clear()

    return PhysicalForecastOperator(
        identity=identity, event_cursor=event_cursor, cohorts=cohorts,
        factors=prepare, substep=substep, goals=goals, adjudicate=adjudicate,
    )
