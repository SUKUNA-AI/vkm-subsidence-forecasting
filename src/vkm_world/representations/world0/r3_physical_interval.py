"""Bridge native incremental mechanics to one causal R3 forecast pair."""

from dataclasses import asdict, replace
from functools import cache
from time import perf_counter

import numpy as np

from . import r3_mechanics
from .correction_contract import assess_correction
from .forecast_runtime import ForecastMode, TrialRejected
from .physical_forecast_operator import PhysicalForecastOperator, TimedOperator
from .pse_features import readonly
from .r3_mechanics import R3_CONTRACT, R31_CONTRACT, R3ForecastAction, R3Substep
from .r32_pcg import R32PCG
from .solver_capability import matrix_fingerprint, vector


def build_r3_interval(*, contract, identity, event_cursor, cohorts, operator_digest,
                      mechanics, load, finish, stage, propose, classic, goals, adjudicate,
                      guard_options=None, reference=None, iterate=None, reference_substep=None,
                      min_gain=1e-8, pcg_capability=None, pcg_options=None, schur_system=None,
                      schur_only=False):
    """Build a PhysicalForecastOperator using the owner's physical equations.

    Bind mechanics independently for the full and half durations. R3.2 builds
    one fixed PCG per duration and supplies only iterates to the guarded action.
    schur_system(dt) supplies (original matrix, protected basis) for the pure
    reference route, which uses the same load, finish and paired physical gates.
    """
    r32 = contract is not None and contract == getattr(r3_mechanics, "R32_CONTRACT", None)
    if not r32 and contract not in (R3_CONTRACT, R31_CONTRACT):
        raise ValueError("An explicit R3 interval contract is required")
    if r32 and (iterate is not None or schur_system is None or reference_substep is not None
                or (schur_only and propose is not None)
                or (not schur_only and pcg_capability is None)):
        raise ValueError("R3.2 requires bound fixed PCG and Schur routes")
    if not r32 and (pcg_capability is not None or pcg_options is not None
                    or schur_system is not None or schur_only):
        raise ValueError("R3.2 interval options require the R3.2 contract")

    pcg_options = dict(pcg_options or {})

    def prepare(dt):
        # The runtime prepares both durations before FULL. Load the large
        # mechanics only on demand and share it only across the two halves.
        digest = operator_digest(dt)

        @cache
        def factors():
            model = mechanics(dt)
            if not r32:
                return model
            if model.operator_sha256 != digest:
                raise ValueError("R3 interval mechanics changed operator")
            pcg = R32PCG(model.matrix, pcg_capability(dt), **pcg_options)
            return model, pcg

        return TimedOperator(dt, digest, factors)

    def schur_phase(context, timed):
        matrix, protected = schur_system(context.dt_s)
        if matrix_fingerprint(matrix) != timed.digest:
            raise ValueError("R3.2 Schur reference changed operator")
        rhs = readonly(load(context))
        x = vector(stage(rhs.copy(), context), len(rhs), "Schur stage").copy()
        oracle = None if reference is None else reference(rhs.copy(), context)
        started = perf_counter()
        try:
            solution = readonly(vector(classic(rhs.copy(), context), len(rhs), "Schur solution"))
        except (ArithmeticError, RuntimeError, TypeError, ValueError) as error:
            raise TrialRejected("R3.2 Schur reference solve failed") from error
        seconds = perf_counter() - started
        numerical = assess_correction(matrix, rhs, solution, protected_basis=protected,
                                      reference=oracle, **(guard_options or {}))
        energy = r3_mechanics.energy_certificate(matrix, rhs - matrix @ x, solution - x,
                                                 np.zeros_like(x))
        if not numerical.passed or not energy.against_zero:
            raise TrialRejected(f"R3.2 Schur reference failed admission: {numerical.reason}")
        phase = finish(context, rhs, solution)
        return replace(phase, route="REFERENCE_DIRECT_NATIVE", learned_accepted=False, work={
            **phase.work, "r3_contract": contract, "r32_pcg": [],
            "r3_final": dict(route="REFERENCE_DIRECT_NATIVE", assessment=asdict(numerical),
                             energy=asdict(energy), seconds=seconds),
        })

    def substep(context, timed, mode):
        if mode is ForecastMode.REFERENCE:
            if r32:
                if context.dt_s != timed.dt_s or context.operator_sha256 != timed.digest:
                    raise TrialRejected("R3 timed context mismatch")
                return schur_phase(context, timed)
            if reference_substep is not None:
                return reference_substep(context)
        if mode is not ForecastMode.HYBRID or schur_only:
            raise TrialRejected("No matching R3 interval route")
        try:
            factors = timed.factors()
            runs = []
            if r32:
                model, pcg = factors
                refinement = lambda b, seed, ctx: pcg(b, seed, ctx, runs=runs)
            else:
                model = factors
                refinement = None if iterate is None else lambda b, seed: iterate(b, seed, context)
            if model.operator_sha256 != timed.digest:
                raise ValueError("R3 interval mechanics changed operator")
            rhs = readonly(load(context))
            action = R3ForecastAction(
                model, contract=contract, stage=stage, propose=propose,
                classic=lambda b: classic(b, context),
                reference=None if reference is None else lambda b: reference(b, context),
                iterate=refinement, guard_options=guard_options, min_gain=min_gain,
            )
            adapter = R3Substep(
                load=lambda ctx, _: rhs,
                finish=lambda ctx, _, solution: finish(ctx, rhs, solution),
            )
            phase = adapter(context, replace(timed, factors=action), mode)
            witness, = action.witnesses
            diagnostics = {}
            if contract == R31_CONTRACT:
                diagnostics = dict(r31_proposal=witness.get("proposal"),
                                   r31_seed_gain=witness.get("seed_gain"))
            if r32:
                diagnostics = dict(r32_proposal=witness.get("proposal"),
                                   r32_seed_gain=witness.get("seed_gain"), r32_pcg=runs)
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
