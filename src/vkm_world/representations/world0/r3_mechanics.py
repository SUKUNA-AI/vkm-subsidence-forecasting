"""Opt-in R3 mechanical correction on one capability-bound native operator.

The local inverse and both projectors are fixed. The nonlinear NNLS proposal
is only an initial displacement, never a preconditioner for PCG.
"""

from dataclasses import asdict, dataclass, replace
import re
from typing import Callable

import numpy as np
from scipy import sparse

from .correction_contract import _relative, assess_correction
from .forecast_learning import best_residual_modes, measure_seed_gain
from .forecast_runtime import ForecastMode, TrialRejected
from .global_mechanics import GlobalAction
from .pse_decoder import sparse_map
from .pse_features import readonly
from .solver_capability import iterative_operator, vector


R3_CONTRACT = "AMHF_R3_BALANCED_NATIVE_NNLS_V1"
R31_CONTRACT = "AMHF_R31_CLASSICAL_ANCHOR_NATIVE_RAY_V1"
R32_CONTRACT = "AMHF_R32_CLASSICAL_ANCHOR_ENERGY_RAY_PCG_V1"
_MAX_COLUMNS = 256
_EPS = np.finfo(float).eps


def build_r3_global(mechanics, capability, aggregate_basis):
    """Factor [protected, native aggregates] once in energy-scaled coordinates.

    Input aggregates exclude the protected columns. Refuse a dependent union
    instead of silently changing the protected span or device column ordering.
    """
    decoder = mechanics.decoder
    if capability.system_class != "SPD" or capability.method != "PCG":
        raise ValueError("R3 requires an SPD capability")
    if capability.matrix_sha256 != decoder.operator_sha256:
        raise ValueError("R3 capability differs from the native decoder")
    a = iterative_operator(decoder.matrix, capability)
    if (a - a.T).nnz or not 0 <= capability.symmetric_part_defect <= 32 * _EPS:
        raise ValueError("R3 requires the qualified symmetric operator")
    p = decoder.protected
    if (not sparse.issparse(aggregate_basis) or aggregate_basis.ndim != 2
            or aggregate_basis.shape[0] != a.shape[0] or not aggregate_basis.shape[1]
            or not p.shape[1] or p.shape[1] + aggregate_basis.shape[1] > _MAX_COLUMNS):
        raise ValueError("R3 requires small sparse native aggregates and protected columns")
    z = sparse_map(sparse.hstack((p, aggregate_basis), format="csr"))
    energy = np.asarray(z.multiply(a @ z).sum(axis=0)).ravel()
    if not np.isfinite(energy).all() or np.any(energy <= 0):
        raise ValueError("R3 coarse columns need finite positive energy")
    normalized = z.multiply(1. / np.sqrt(energy)).tocsr()
    action = GlobalAction(decoder.matrix, capability, normalized)
    if action.gram_condition > 1e10:
        raise ValueError("R3 protected and aggregate union is numerically dependent")
    return action


def _unity_aggregates(mechanics):
    """P12 unity aggregation, kept sparse through the native lift."""
    overlap = mechanics.two_level
    starts = np.cumsum(np.r_[0, overlap.patch_ranks[:-1]])
    _, component = mechanics.kernel_components()
    groups = np.empty(len(component), dtype=np.int64)
    count = 0
    for label in np.unique(component):
        owners = np.flatnonzero(component == label)
        groups[owners] = count + np.arange(len(owners)) // 32
        count += (len(owners) + 31) // 32
    aggregate = sparse.csr_matrix((np.ones(len(groups)), (np.arange(len(groups)), groups)),
                                  shape=(len(groups), count))
    packed = overlap.basis[:, starts] @ aggregate
    return mechanics.decoder.lift @ sparse.diags(mechanics.inverse_stiffness_root) @ packed


@dataclass(frozen=True)
class R3Stage:
    r: np.ndarray
    p: np.ndarray
    g: np.ndarray
    local: np.ndarray
    h_delta: np.ndarray
    raw: np.ndarray
    guard: np.ndarray
    weights: tuple[float, float]
    q_raw: float | None
    q_guard: float | None
    R_raw: float | None
    R_guard: float | None


@dataclass(frozen=True)
class R31Stage:
    """Native increments before the final energy, gain and physical checks."""

    r: np.ndarray
    anchor: np.ndarray
    remaining: np.ndarray
    h_delta: np.ndarray
    raw: np.ndarray
    guard: np.ndarray
    alpha: float
    q_raw: float | None
    q_guard: float | None
    R_raw: float | None
    R_guard: float | None


def _ray_alpha(remaining, image):
    """Positive least-squares coefficient, including tiny nonzero images."""
    if not np.any(image) or not np.any(remaining):
        return 0.
    # Independent binary scalings avoid overflow/underflow in the two dots.
    er = int(np.frexp(np.max(np.abs(remaining)))[1])
    ei = int(np.frexp(np.max(np.abs(image)))[1])
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        v = np.ldexp(image, -ei)
        numerator = np.ldexp(remaining, -er) @ v
        if numerator <= 0.:
            return 0.
        return float(np.ldexp(numerator / (v @ v), er - ei))


def _ratio(error, denominator):
    return _relative(error, denominator) if np.any(denominator) else None


class R3Mechanics:
    """CPU reference. Vectors are in the original constrained coordinates."""

    def __init__(self, mechanics, capability, coarse=None):
        if mechanics.two_level is None:
            raise ValueError("R3 requires a complete packed partition inverse")
        if coarse is None:
            coarse = _unity_aggregates(mechanics)
        self.global_action = build_r3_global(mechanics, capability, coarse)
        self.matrix = mechanics.decoder.matrix
        self.operator_sha256 = mechanics.decoder.operator_sha256
        self.protected = mechanics.decoder.protected
        self.basis = self.global_action.basis
        self._p = GlobalAction(self.matrix, capability, self.basis[:, :self.protected.shape[1]])
        self._local = mechanics.local_precondition

    def project_fine(self, displacement):
        """Apply H = I - QA to a native displacement."""
        return displacement - self.global_action.project(
            displacement, operator_sha256=self.global_action.operator_sha256)

    def decompose(self, b, x, delta=None):
        """Compute both pre-veto directions without altering the stage or teacher."""
        a = self.matrix
        n = a.shape[0]
        b = vector(b, n, "load")
        x = vector(x, n, "stage")
        r = vector(b - a @ x, n, "residual")
        return self._decompose(b, r, delta)

    def _decompose(self, b, r, delta):
        a = self.matrix
        n = a.shape[0]
        p = self._p(r, operator_sha256=self._p.operator_sha256)
        coarse = self.global_action(r, operator_sha256=self.global_action.operator_sha256)
        g = coarse - p
        local = self.project_fine(self._local(r - a @ coarse))
        h_delta = np.zeros_like(r) if delta is None else self.project_fine(vector(delta, n, "delta"))
        fine = local + h_delta
        raw = vector(p + g + fine, n, "raw")
        # A common binary rescaling keeps the existing NNLS norm reductions
        # in range without changing either coefficient or the physical rays.
        if np.any(r):
            exponent = np.frexp(np.max(np.abs(r)))[1]
            scale = np.ldexp(1., exponent - 1)
            update, info = best_residual_modes(a, r / scale, p / scale, (fine / scale, g / scale))
            guard = vector(p + scale * update, n, "guard")
            weights = info["fine_weight"], info["coarse_weight"]
        else:
            guard = p.copy()
            weights = (0., 0.)
        e_raw = vector(r - a @ raw, n, "raw residual")
        e_guard = vector(r - a @ guard, n, "guard residual")
        return R3Stage(r, p, g, local, h_delta, raw, guard, weights,
                       _ratio(e_raw, r), _ratio(e_guard, r),
                       _ratio(e_raw, b), _ratio(e_guard, b))

    def _anchor31(self, b, x, r):
        classic = self._decompose(b, r, None)
        anchor = (x + classic.guard) - x
        if not energy_certificate(self.matrix, r, anchor, np.zeros_like(r)).against_zero:
            anchor = np.zeros_like(r)
        remaining = vector(r - self.matrix @ anchor, len(r), "remaining residual")
        return anchor, remaining

    def _trial31(self, b, r, anchor, remaining, delta):
        a, n = self.matrix, len(r)
        h = np.zeros_like(r) if delta is None else self.project_fine(vector(delta, n, "delta"))
        raw = vector(anchor + h, n, "raw")
        alpha = _ray_alpha(remaining, vector(a @ h, n, "projected image"))
        guard = vector(anchor + alpha * h, n, "trial")
        e_raw = vector(r - a @ raw, n, "raw residual")
        e_guard = vector(r - a @ guard, n, "trial residual")
        return R31Stage(r, anchor, remaining, h, raw, guard, alpha,
                        _ratio(e_raw, r), _ratio(e_guard, r),
                        _ratio(e_raw, b), _ratio(e_guard, b))

    def decompose31(self, b, x, delta=None, *, residual=None):
        """R3.1 CPU reference with optional fixed-order SpMV residual for parity.

        residual supplies the original r before the classical correction.
        Forecasts always compute their own r from the native load and stage.
        """
        n = self.matrix.shape[0]
        b = vector(b, n, "load")
        x = vector(x, n, "stage")
        r = vector(b - self.matrix @ x if residual is None else residual, n, "residual")
        anchor, remaining = self._anchor31(b, x, r)
        return self._trial31(b, r, anchor, remaining, delta)


@dataclass(frozen=True)
class EnergyCertificate:
    value: float
    bound: float
    anchor_value: float
    anchor_bound: float
    against_zero: bool
    against_anchor: bool


def energy_certificate(matrix, r, d, anchor):
    """Certify d'Ad - 2r'd at fixed FP64 r, including both comparison errors.

    Bound a CSR row followed by the two dot reductions by gamma(k), allowing
    serial additions and multiplications. Double the bound for evaluating the
    absolute majorant itself. The additive term covers gradual underflow in
    the two reductions and row errors amplified by the displacement.
    """
    return _energy_comparison(matrix, r, anchor)(d)


def _energy_comparison(matrix, r, anchor, *, remaining=None):
    """Prepare a comparison for one call with fixed operator, r and anchor.

    At fixed r put S=(A+A.T)/2, c=anchor and t=d-c (exact differences).
    E(d)-E(c) = t.S.t - 2 (r-S.c).t
              = t.A.t - 2 (r-A.c).t + t.(A.T-A).c.
    Thus the original residual is not generally the energy gradient. The
    local formula is diagnostic only. Certify the two full energies including
    their separate rounding errors, without trusting subtraction or r-A.c.
    """
    n = matrix.shape[0]
    r = vector(r, n, "residual")
    anchor = vector(anchor, n, "anchor increment")
    # Only the coefficients need storage. Borrow canonical CSR structure
    # read-only for this comparison, never across calls or operators.
    if sparse.isspmatrix_csr(matrix) and matrix.has_canonical_format:
        absolute = sparse.csr_matrix((np.abs(matrix.data), matrix.indices, matrix.indptr),
                                     shape=matrix.shape, copy=False)
    else:
        absolute = abs(matrix)
    width = int(np.diff(absolute.indptr).max())
    k = 2 * (n + width + 4)
    if k * _EPS >= .25:
        raise ArithmeticError("Unresolved R3 energy reduction")
    gamma = k * _EPS / (1. - k * _EPS)
    force = np.abs(r)
    tiny = np.finfo(float).smallest_subnormal

    def evaluate(v, rc=None):
        if not np.any(v):
            if rc is not None and not np.array_equal(rc, r):
                raise ValueError("Inconsistent remaining residual at zero anchor")
            return 0., 0.
        magnitude = np.abs(v)
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            image = matrix @ v
            envelope = absolute @ magnitude
            value = float(v @ image - 2. * (r @ v))
            majorant = float(magnitude @ (envelope + 2. * force))
            floor = 4. * k * tiny * (1. + magnitude.sum())
            bound = float(2. * gamma * majorant + floor)
            if rc is not None:
                # Two independently rounded FP64 CSR rows and subtractions,
                # allowing different reduction orders and a rounded envelope.
                depth = 2 * (width + 1)
                scale = depth * _EPS
                error = 4. * (scale / (1. - scale) * (force + envelope) + depth * tiny)
                if np.any(np.abs(rc - (r - image)) > error):
                    raise ValueError("Inconsistent remaining residual at rounded anchor")
        if not np.isfinite(value) or not np.isfinite(bound):
            raise ArithmeticError("Unresolved R3 energy certificate")
        return value, bound

    prior, uncertainty = evaluate(anchor, remaining)
    if remaining is not None and np.any(anchor) and np.nextafter(prior + uncertainty, np.inf) >= 0.:
        raise ValueError("Uncertified rounded R3.2 anchor")
    lower = np.nextafter(prior - uncertainty, -np.inf)

    def compare(d):
        d = vector(d, n, "final increment")
        value, bound = evaluate(d)
        upper = np.nextafter(value + bound, np.inf)
        return EnergyCertificate(value, bound, prior, uncertainty,
                                 not np.any(d) or bool(upper < 0.),
                                 np.array_equal(d, anchor) or bool(upper < lower))

    return compare


_FAILURES = (ArithmeticError, RuntimeError, TypeError, ValueError)


def _iteration_refused(error):
    """Only explicit rejection and finite PCG tolerance/iteration limits permit retry."""
    if isinstance(error, TrialRejected):
        return True
    # The current fixed PCG API signals non-convergence with a ValueError.
    # Negative status (breakdown) and nonfinite residuals must propagate.
    return type(error) is ValueError and re.fullmatch(
        r"R3[.]2 PCG did not converge: status=[0-9]+, true residual=[0-9][.][0-9]{3}e[+-][0-9]{2,3}",
        str(error),
    ) is not None


class R3ForecastAction:
    """Native (rhs, StepContext) hook. Only a pinned R3 caller can opt in.

    stage(b, context) gives x. The proposal consumes r in R3 and the remaining
    residual after the certified classical anchor in R3.1 and R3.2.
    By default the energy anchor is the zero-delta guarded step if certified
    downhill, otherwise the unchanged stage. An external anchor(r, context)
    supplies an already accepted increment. classic(b) and iterate(b, seed)
    return full solutions. In R3.2 the fixed solver instead takes
    iterate(b, seed, context), and propose=None starts from the classical anchor.
    """

    def __init__(self, mechanics, *, contract, stage, propose, classic, iterate=None,
                 reference=None, guard_options=None, anchor=None, min_gain=1e-8):
        if contract not in (R3_CONTRACT, R31_CONTRACT, R32_CONTRACT):
            raise ValueError("An explicit R3 contract is required")
        if contract == R31_CONTRACT and anchor is not None:
            raise ValueError("R3.1 requires its own rounded classical anchor")
        if contract == R32_CONTRACT and anchor is not None:
            raise ValueError("R3.2 requires its own rounded classical anchor")
        if isinstance(min_gain, bool) or not np.isfinite(min_gain) or not 0 <= min_gain < 1:
            raise ValueError("Invalid R3 minimum seed gain")
        self.contract = contract
        self.mechanics = mechanics
        self.stage = stage
        self.propose = propose
        self.classic = classic
        self.iterate = iterate
        self.reference = reference
        self.anchor = anchor
        self.min_gain = min_gain
        self.options = dict(guard_options or {})
        if reference is None and any(self.options.get(k) is not None for k in
                                     ("goal_absolute_tolerance", "energy_relative_tolerance")):
            raise ValueError("R3 goal or energy limits need an independent reference")
        self.witnesses = []

    def __call__(self, rhs, context):
        m = self.mechanics
        if context.operator_sha256 != m.operator_sha256:
            raise ValueError("R3 native operator mismatch")
        a = m.matrix
        n = a.shape[0]
        b = vector(rhs, n, "native load")
        x = vector(self.stage(b.copy(), context), n, "stage").copy()
        r = vector(b - a @ x, n, "stage residual")
        reference = None if self.reference is None else self.reference(b.copy())
        r31 = self.contract == R31_CONTRACT
        r32 = self.contract == R32_CONTRACT
        if r31 or r32:
            anchor, remaining = m._anchor31(b, x, r)
            base = x + anchor
            if r32:
                rounded_anchor = base - x
                if not np.array_equal(rounded_anchor, anchor):
                    if not energy_certificate(a, r, rounded_anchor, np.zeros_like(r)).against_zero:
                        base, anchor = x, np.zeros_like(r)
                        rounded_anchor = anchor
                    remaining = vector(r - a @ rounded_anchor, n, "remaining residual")
        else:
            remaining = r
            anchor = (m.decompose(b, x).guard if self.anchor is None else
                      vector(self.anchor(r.copy(), context), n, "accepted anchor"))
            base = x + anchor
            anchor = base - x
            if not energy_certificate(a, r, anchor, np.zeros_like(r)).against_zero:
                if self.anchor is not None:
                    raise TrialRejected("R3 external anchor lacks an energy certificate")
                base, anchor = x, np.zeros_like(r)

        certified_anchor = rounded_anchor if r32 else anchor
        log = dict(context=context.provenance(), contract=self.contract, attempts=[],
                   selected=None, learned_linear=False)
        self.witnesses.append(log)

        def check(solution, route, learned):
            y = vector(solution, n, route)
            # Reconstruct the increment that actually survived addition to x.
            energy = energy_certificate(a, r, y - x, certified_anchor)
            assessment = assess_correction(a, b, y, protected_basis=m.protected,
                                           reference=reference, **self.options)
            record = dict(route=route, energy=asdict(energy), assessment=asdict(assessment))
            log["attempts"].append(record)
            if r32 and any(value is not None and not np.isfinite(value) for value in (
                    assessment.relative_residual, assessment.protected_residual,
                    assessment.goal_error, assessment.relative_energy_error)):
                raise ArithmeticError("Nonfinite R3.2 final assessment")
            safe = energy.against_zero and energy.against_anchor
            if (r31 or r32) and learned:
                # Refinement can lose a gain that the original seed had.
                gain = (log["seed_gain"] if r31 and route == "SCALED_COMPLEMENT" else
                        measure_seed_gain(a, b, base, y, min_gain=self.min_gain))
                record["gain"] = gain
                if r32:
                    from .r32_ray import is_fatal_ray_reason
                    if is_fatal_ray_reason(gain["reason"]):
                        raise ArithmeticError(gain["reason"])
                safe = safe and gain["accepted"] and not np.array_equal(y - x, certified_anchor)
            if safe and assessment.passed and (not learned or not np.array_equal(y, base)):
                log.update(selected=record, learned_linear=learned)
                return y
            return None

        if r32:
            selected = self._iterate32(b, x, r, anchor, remaining, base, context, log, check)
            if selected is not None:
                return selected
        elif self.propose is not None and np.any(r) and np.any(b) and np.any(remaining):
            try:
                delta = self.propose(remaining.copy(), context)
                if r31:
                    trial = m._trial31(b, r, anchor, remaining, delta)
                    coefficient = trial.alpha
                    parameters = dict(alpha=coefficient)
                else:
                    trial = m.decompose(b, x, delta)
                    coefficient = trial.weights[0]
                    parameters = dict(weights=trial.weights)
                log["proposal"] = dict(**parameters, q_raw=trial.q_raw, q_guard=trial.q_guard,
                                       R_raw=trial.R_raw, R_guard=trial.R_guard)
                seed = x + trial.guard
                gain = measure_seed_gain(a, b, base, seed, min_gain=self.min_gain)
                log["seed_gain"] = gain
                if gain["accepted"] and coefficient > 0. and np.any(trial.h_delta):
                    selected = check(seed, "SCALED_COMPLEMENT", True)
                    if selected is not None:
                        return selected
                    if self.iterate is not None:
                        final = self.iterate(b.copy(), seed.copy())
                        selected = check(final, "WARM_ITERATIVE", True)
                        if selected is not None:
                            return selected
            except _FAILURES as error:
                log["proposal_error"] = str(error)

        selected = check(base, "R3_CLASSICAL_ANCHOR", False)
        if selected is not None:
            return selected
        try:
            selected = check(self.classic(b.copy()), "R3_CLASSICAL_FALLBACK", False)
        except _FAILURES as error:
            log["fallback_error"] = str(error)
            if r32:
                raise
            raise TrialRejected("R3 classical fallback failed") from error
        if selected is None:
            raise TrialRejected("R3 final energy or original numerical gates failed")
        return selected

    def _iterate32(self, b, x, r, anchor, remaining, base, context, log, check):
        from .r32_ray import is_fatal_ray_reason, select_ray

        matrix = self.mechanics.matrix

        def finish(seed, route, learned):
            try:
                result = self.iterate(b.copy(), seed.copy(), context)
            except _FAILURES as error:
                log["attempts"].append(dict(route=route, error=str(error), error_type=type(error).__name__))
                if _iteration_refused(error):
                    return None
                raise
            return check(result, route, learned)

        if self.propose is not None and np.any(r) and np.any(b) and np.any(remaining):
            try:
                delta = self.propose(remaining.copy(), context)
                h = (np.zeros_like(r) if delta is None else
                     self.mechanics.project_fine(vector(delta, len(r), "delta")))
                ray = select_ray(matrix, b, x, r, anchor, remaining, h, min_gain=self.min_gain)
                log["proposal"] = dict(
                    alpha=ray.alpha, alpha_r=ray.alpha_r, policy=ray.policy,
                    fraction=ray.fraction, reason=ray.reason, free_energy_ok=ray.free_energy_ok,
                    work=ray.work if np.isfinite(ray.work) else None,
                    curvature=ray.curvature if np.isfinite(ray.curvature) else None,
                    alpha_energy=(ray.alpha_energy if ray.alpha_energy is not None
                                  and np.isfinite(ray.alpha_energy) else None),
                )
                log["seed_gain"] = ray.gain
                if is_fatal_ray_reason(ray.reason):
                    raise ArithmeticError(ray.reason)
                if ray.alpha > 0.:
                    # The ray admitted the actual rounded seed against both
                    # energy baselines and the full-load residual.
                    seed = x + ray.guard
                    if self.iterate is None:
                        selected = check(seed, "SCALED_COMPLEMENT", True)
                    else:
                        selected = finish(seed, "WARM_ITERATIVE", True)
                    if selected is not None:
                        return selected
            except _FAILURES as error:
                log["proposal_error"] = str(error)
                raise

        if self.iterate is not None:
            return finish(base, "R32_CLASSICAL_ITERATIVE", False)
        return None


@dataclass(frozen=True)
class R3Substep:
    """PhysicalForecastOperator.substep adapter for timed R3ForecastAction factors.

    The owner supplies the original RHS and constitutive update. Physical
    pair adjudication and committing the fine endpoint stay in the runtime.
    A reference retry can use the owner's original substep from the same
    parent, without calling the R3 stage or learned proposal.
    """

    load: Callable
    finish: Callable
    reference_substep: Callable | None = None

    def __call__(self, context, timed, mode):
        if context.dt_s != timed.dt_s or context.operator_sha256 != timed.digest:
            raise TrialRejected("R3 timed context mismatch")
        if mode is ForecastMode.REFERENCE and self.reference_substep is not None:
            return self.reference_substep(context, timed, mode)
        if mode is not ForecastMode.HYBRID or not isinstance(timed.factors, R3ForecastAction):
            raise TrialRejected("R3 requires an explicitly bound hybrid substep")
        action = timed.factors
        solution = action(self.load(context, timed), context)
        witness = action.witnesses[-1]
        phase = self.finish(context, timed, readonly(solution))
        return replace(phase, route=witness["selected"]["route"],
                       learned_accepted=witness["learned_linear"],
                       work={**phase.work, "r3_contract": witness["contract"],
                             "r3_final": witness["selected"]})
