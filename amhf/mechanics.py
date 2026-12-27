"""CPU evolution of two coupled seam closures and the overlying surface.

Time is in years. Stiffness is in N/m, forces in N, stresses in Pa, and
displacements in metres unless the name specifies mm. Positive closure and
surface movement are downward. The reference state is a gravity-loaded,
unexcavated state with zero incremental displacement and zero memory.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
from numpy.typing import ArrayLike, NDArray
from scipy.sparse.linalg import splu

from .spatial import Geometry, synthetic_geometry

__all__ = ["Geometry", "MechanicalModel", "MechanicalProbe", "MechanicalRun", "WorldParameters", "synthetic_geometry"]

SECONDS_PER_YEAR = 365.2425 * 86400.0
FILL_GAPS_M = np.array([0.0, 0.002, 0.005, 0.010])[None, :, None]
CAPACITY_LIMIT = 0.85
BALANCE_TOLERANCE = 1e-7
SOLVE_TOLERANCE = 2e-12


@dataclass(frozen=True)
class WorldParameters:
    """Material and schedule assumptions of one scenario, with relative years.

    `soft` and `stiff` select the deep seam's modulus. Both use a spring in
    parallel with Maxwell memory. `norton` uses the stiff modulus, replacing
    Maxwell by a Norton dashpot in the deep memory branch only. The shallow
    seam retains its own modulus and a separate Maxwell memory in every case.
    """

    law: str = "soft"
    cut_fraction: float = 0.4
    backfill: bool = True
    front: str = "forward"
    deep_start: float = 9.0
    deep_duration: float = 7.0
    shallow_times: tuple[float, float] = (1.5, 3.0)
    fill_delay: float = 1.5
    soft_modulus_pa: float = 8e8
    stiff_modulus_pa: float = 7e9
    shallow_modulus_pa: float = 8e8
    deep_tau_years: float = 121.28
    shallow_tau_years: float = 24.0
    norton_viscosity_mpa5_year: float = 7.58e7
    fill_modulus_pa: float = 28e6
    fill_tau_years: float = 5.0

    def __post_init__(self) -> None:
        if self.law not in {"soft", "stiff", "norton"} or self.front not in {"forward", "reverse"}:
            raise ValueError("unsupported constitutive law or excavation front")
        if type(self.backfill) is not bool:
            raise ValueError("backfill must be a boolean")
        shallow_times = tuple(self.shallow_times)
        if len(shallow_times) != 2 or shallow_times[1] < shallow_times[0]:
            raise ValueError("shallow_times must provide the two ordered excavation dates")
        object.__setattr__(self, "shallow_times", shallow_times)
        times = (self.deep_start, self.deep_duration, *shallow_times, self.fill_delay)
        if not np.all(np.isfinite(times)) or self.deep_duration < 0 or self.fill_delay <= 0:
            raise ValueError("invalid excavation or backfill times")
        if not 0 <= self.cut_fraction <= 1:
            raise ValueError("cut_fraction must lie between zero and one")
        properties = (self.soft_modulus_pa, self.stiff_modulus_pa, self.shallow_modulus_pa,
                      self.deep_tau_years, self.shallow_tau_years, self.norton_viscosity_mpa5_year,
                      self.fill_modulus_pa, self.fill_tau_years)
        if not np.all(np.isfinite(properties)) or min(properties) <= 0:
            raise ValueError("material parameters must be finite and positive")


@dataclass(frozen=True)
class MechanicalProbe:
    """Closure Schur system with graph fields and a separate surface Schur matrix."""

    stiffness: NDArray
    xyz_m: NDArray
    active: NDArray
    norton: NDArray
    tau_years: NDArray
    displacement_m: NDArray
    memory_m: NDArray
    stress_pa: NDArray
    strain: NDArray
    effort_n: NDArray
    increment_m: NDArray
    rhs_n: NDArray
    surface_stiffness: NDArray
    duration_s: float
    increment_duration_s: float

    def physics_kwargs(self) -> dict:
        """Fields for the graph's Maxwell-aware physics packet."""
        return {name: getattr(self, name) for name in (
            "stiffness", "xyz_m", "active", "tau_years", "displacement_m", "memory_m",
            "stress_pa", "strain", "effort_n", "increment_m", "rhs_n", "duration_s", "increment_duration_s",
        )}


@dataclass(frozen=True)
class MechanicalRun:
    """State at requested epochs, including any events at those epochs.

    Seam arrays have shape (years, 2 * columns), deep seam first. Station
    profiles and surface fields have shape (years, stations or columns).
    `compaction_m` retains the separate event and gap groups at every epoch.
    """

    years: NDArray
    profiles_mm: NDArray
    surface_m: NDArray
    closure_m: NDArray
    memory_m: NDArray
    fractions: NDArray
    compaction_m: NDArray
    probes: dict[float, MechanicalProbe]
    diagnostics: dict[str, float | int]


def _norton_stress(stress_mpa: NDArray, coefficient: NDArray) -> NDArray:
    """Solve y + a*y**5 = stress by bracketed Newton, including negative stress."""
    upper = np.abs(stress_mpa)
    lower = np.zeros_like(upper)
    target = upper.copy()
    value = np.minimum(upper, (target / coefficient) ** 0.2)
    for _ in range(80):
        residual = value + coefficient * value**5 - target
        converged = np.abs(residual) <= 1e-13 * np.maximum(1.0, target)
        if np.all(converged):
            return np.copysign(value, stress_mpa)
        lower = np.where(residual < 0, value, lower)
        upper = np.where(residual > 0, value, upper)
        newton = value - residual / (1 + 5 * coefficient * value**4)
        inside = (lower < newton) & (newton < upper)
        value = np.where(converged, value, np.where(inside, newton, (lower + upper) / 2))
    raise ArithmeticError("Norton constitutive iteration failed to converge")


class MechanicalModel:
    """Five vertical levels and horizontal nearest-neighbour coupling.

    Condense three translations per column by minimum elastic energy subject
    to the two independent seam closures. The resulting dense closure solve
    and Schur probes are intended for small inputs on a CPU.
    """

    def __init__(
        self, geometry: Geometry, *, host_modulus_pa: float = 8e8, host_shear_ratio: float = 2.4,
        base_anchor_m: float = 100.0, density_kg_m3: float = 2200.0, gravity_m_s2: float = 9.81,
        horizontal_weights: tuple[float, ...] = (12.0, 6.0, 6.0, 30.0, 70.0),
    ) -> None:
        parameters = (host_modulus_pa, host_shear_ratio, base_anchor_m, density_kg_m3, gravity_m_s2,
                      *horizontal_weights)
        if len(horizontal_weights) != 5 or not np.all(np.isfinite(parameters)) or min(parameters) <= 0:
            raise ValueError("host parameters must be finite and positive with five horizontal weights")

        self.geometry = geometry
        nx, ny = geometry.nx, geometry.ny
        self.n = n = nx * ny
        self.area_m2 = geometry.dx_m * geometry.dy_m
        self.h = geometry.thickness_m.ravel()
        centre_depth = (geometry.floor_depth_m - geometry.thickness_m / 2).ravel()
        self.p0 = density_kg_m3 * gravity_m_s2 * centre_depth
        self.xyz_m = np.column_stack((np.tile(geometry.xy_m, (2, 1)), -centre_depth))
        self.survey_ids = np.arange((ny // 2) * nx, (ny // 2 + 1) * nx)
        self.survey_xyz_m = np.column_stack((geometry.xy_m[self.survey_ids], np.zeros(nx)))
        self.survey_weights = geometry.survey_weights
        self.closure_ids = np.r_[self.survey_ids, n + self.survey_ids]
        self.outer_ids = np.setdiff1d(np.arange(2 * n), self.closure_ids)

        identity = sp.eye(5 * n, format="csr")
        floor_deep, roof_deep, floor_shallow, roof_shallow, surface = [
            identity[i * n:(i + 1) * n] for i in range(5)
        ]
        self.B = sp.vstack((roof_deep - floor_deep, roof_shallow - floor_shallow), format="csr")
        deep_floor, shallow_floor = geometry.floor_depth_m
        deep_h, shallow_h = geometry.thickness_m
        vertical_scale = host_modulus_pa * self.area_m2
        R = floor_deep.T @ floor_deep * (vertical_scale / base_anchor_m)
        for jump, span in ((floor_shallow - roof_deep, deep_floor - deep_h - shallow_floor),
                           (surface - roof_shallow, shallow_floor - shallow_h)):
            R += jump.T @ sp.diags(vertical_scale / span) @ jump

        grid = np.arange(n).reshape(ny, nx)
        cells = sp.eye(n, format="csr")
        G = host_modulus_pa / host_shear_ratio
        for left, right, weight in (
            (grid[:, 1:], grid[:, :-1], geometry.dy_m / geometry.dx_m),
            (grid[1:, :], grid[:-1, :], geometry.dx_m / geometry.dy_m),
        ):
            gradient = cells[left.ravel()] - cells[right.ravel()]
            R += sp.kron(sp.diags(horizontal_weights), gradient.T @ gradient) * (G * weight)

        self.R = R.tocsr()
        free = sp.vstack((floor_deep, floor_deep, floor_shallow, floor_shallow, surface), format="csr")
        free = free[:, np.r_[0:n, 2*n:3*n, 4*n:5*n]]
        imposed = sp.vstack((0 * floor_deep, roof_deep, 0 * floor_shallow, roof_shallow, 0 * surface), format="csr")
        imposed = imposed[:, np.r_[n:2*n, 3*n:4*n]]
        reduced = splu((free.T @ R @ free).tocsc())
        self.T = imposed.toarray() - free @ reduced.solve((free.T @ R @ imposed).toarray())
        self.H = _symmetric(self.T.T @ (R @ self.T))
        if np.max(np.abs(self.B @ self.T - np.eye(2 * n))) > 1e-10:
            raise ArithmeticError("condensation violates the seam-closure constraint")

    def simulate(
        self, parameters: WorldParameters, times_years: ArrayLike, *, start_year: float = 0.0,
        max_step_years: float = 0.25, probe_times: ArrayLike = (), probe_step_years: float = 0.125,
        probe_increment_years: float = 0.25,
    ) -> MechanicalRun:
        """Integrate from the in-situ state, splitting at outputs and events.

        A probe predicts the residual of one hypothetical creep step starting
        at its epoch. It does not update the accepted simulation state.
        """
        times = np.asarray(times_years, dtype=np.float64)
        probes_at = np.asarray(probe_times, dtype=np.float64)
        if times.ndim != 1 or len(times) == 0 or not np.isfinite(times).all():
            raise ValueError("times_years must be a nonempty finite vector")
        if not np.isfinite(start_year) or times[0] < start_year or np.any(np.diff(times) <= 0):
            raise ValueError("times_years must increase strictly from start_year or later")
        steps = (max_step_years, probe_step_years, probe_increment_years)
        if not np.all(np.isfinite(steps)) or min(steps) <= 0:
            raise ValueError("step and probe durations must be finite and positive")
        if probes_at.ndim != 1 or not np.isin(probes_at, times).all():
            raise ValueError("probe_times must be a subset of requested times")
        if np.any(probes_at - probe_increment_years < start_year):
            raise ValueError("probe lookback cannot precede start_year")

        state = _Evolution(self, parameters)
        if len(state.event_times) and state.event_times[0] < start_year:
            raise ValueError("start_year cannot skip active excavation history")
        requested = set(times)
        lookback = set(probes_at - probe_increment_years)
        events = {t for t in state.event_times if t <= times[-1]}
        boundaries = sorted(requested | lookback | events | {start_year})
        histories = []
        past = {}
        probes = {}
        previous = start_year
        for year in boundaries:
            span = year - previous
            if span > 0:
                steps = ceil(span / max_step_years)
                for _ in range(steps):
                    state.advance(span / steps)
            if year in events:
                state.apply_events(year)
            if year in lookback:
                past[year] = state.c.copy()
            if year in requested:
                histories.append((self.T[-self.n:] @ state.c, state.c.copy(), state.z.copy(),
                                  state.q.copy(), state.compaction.copy()))
            if year in probes_at:
                probes[float(year)] = state.probe(
                    probe_step_years, probe_increment_years, past[year - probe_increment_years]
                )
            previous = year

        surface, closure, memory, fractions, compaction = map(np.stack, zip(*histories))
        profile_mm = 1000.0 * surface @ self.geometry.observation_weights.T
        return MechanicalRun(times.copy(), profile_mm, surface, closure, memory, fractions, compaction,
                             probes, state.diagnostics())


def _symmetric(matrix: NDArray) -> NDArray:
    return (matrix + matrix.T) / 2


class _Evolution:
    def __init__(self, model: MechanicalModel, parameters: WorldParameters) -> None:
        self.model = model
        self.parameters = parameters
        n = model.n
        deep_modulus = parameters.soft_modulus_pa if parameters.law == "soft" else parameters.stiff_modulus_pa
        self.modulus = np.repeat([deep_modulus, parameters.shallow_modulus_pa], n)
        self.tau = np.repeat([parameters.deep_tau_years, parameters.shallow_tau_years], n)
        self.norton = np.repeat([parameters.law == "norton", False], n)
        self.base_stiffness = self.modulus * model.area_m2 / model.h
        self.elastic = self.base_stiffness.copy()
        self.memory_stiffness = np.zeros(2 * n)
        self.q = np.zeros(2 * n)
        self.load = np.zeros(2 * n)
        self.c = np.zeros(2 * n)
        self.z = np.zeros(2 * n)
        self.pillar_force = np.zeros(2 * n)
        self.fill_stiffness = np.zeros((3, 2 * n))
        self.fill_reference = np.zeros((3, 2 * n))
        self.compaction = np.zeros((3, 4, 2 * n))
        self.fractions = np.zeros((3, 2 * n))
        self.fractions[0, :n] = model.geometry.extraction_support[0] * parameters.cut_fraction
        self.fractions[1:, n:] = model.geometry.shallow_event_fractions
        if self.fractions.sum(axis=0).max() >= CAPACITY_LIMIT:
            raise ValueError("extraction must leave at least 15 percent of each seam cell intact")
        phase = np.linspace(0, 1, model.geometry.nx)
        if parameters.front == "reverse":
            phase = phase[::-1]
        self.excavation_year = np.zeros_like(self.fractions)
        self.excavation_year[0, :n] = parameters.deep_start + parameters.deep_duration * np.tile(phase, model.geometry.ny)
        self.excavation_year[1:, n:] = np.asarray(parameters.shallow_times)[:, None]
        self.fill_year = self.excavation_year + parameters.fill_delay
        active = self.fractions > 0
        times = self.excavation_year[active]
        if parameters.backfill:
            times = np.r_[times, self.fill_year[active]]
        if not np.isfinite(times).all():
            raise ValueError("nonfinite event date")
        self.event_times = np.unique(times)
        self.tangent_cache = None
        self.condensed_balance = self.full_balance = self.energy_balance = 0.0
        self.dissipation = self.numerical_loss = self.event_energy = self.instant_release = 0.0
        self.steps = self.events = self.max_iterations = 0

    def energy(self, c: NDArray, z: NDArray, compaction: NDArray) -> float:
        gap = c - self.fill_reference[:, None, :] - FILL_GAPS_M - compaction
        fill_energy = np.sum(self.fill_stiffness[:, None, :] * np.maximum(0, gap)**2)
        return float(0.5 * (c @ self.model.H @ c + self.elastic @ c**2 +
                            self.memory_stiffness @ (c - z)**2 + fill_energy) - self.load @ c)

    def constitutive(self, c: NDArray, dt: float) -> tuple[NDArray, NDArray, NDArray, NDArray, NDArray]:
        elastic_part = c - self.z
        fraction = 1 / (1 + dt / self.tau)
        relaxed = elastic_part * fraction
        use_norton = self.norton & (self.memory_stiffness > 0)
        if dt > 0 and np.any(use_norton):
            modulus_mpa = self.modulus[use_norton] / 1e6
            thickness = self.model.h[use_norton]
            trial = modulus_mpa * elastic_part[use_norton] / thickness
            coefficient = modulus_mpa * dt / self.parameters.norton_viscosity_mpa5_year
            effective = _norton_stress(trial, coefficient)
            fraction[use_norton] = 1 / (1 + 5 * coefficient * effective**4)
            relaxed[use_norton] = thickness * effective / modulus_mpa

        z_new = np.where(self.memory_stiffness > 0, c - relaxed, self.z) if dt else self.z
        gap = c - self.fill_reference[:, None, :] - FILL_GAPS_M - self.compaction
        k = self.fill_stiffness[:, None, :] / (1 + dt / self.parameters.fill_tau_years)
        fill = np.maximum(0, gap) * k
        compaction = self.compaction + (fill > 0) * np.maximum(0, gap) * (dt / (self.parameters.fill_tau_years + dt))
        tangent = self.elastic + fraction * self.memory_stiffness + np.sum(k * (gap > 0), axis=(0, 1))
        pillar = self.elastic * c + self.memory_stiffness * relaxed
        return pillar, fill.sum(axis=(0, 1)), z_new, compaction, tangent

    def apply_events(self, year: float) -> None:
        before = self.energy(self.c, self.z, self.compaction)
        excavation = (self.excavation_year == year) & (self.fractions > 0)
        self.q += (excavation * self.fractions).sum(axis=0)
        self.load = self.model.p0 * self.model.area_m2 * self.q
        capacity = self.model.geometry.extraction_support.ravel() - self.q
        viscous_share = np.where(self.norton, 1.0, 0.8)
        self.memory_stiffness = self.base_stiffness * np.maximum(0, capacity) * viscous_share * (self.q > 0)
        self.elastic = self.base_stiffness * (1 - self.q) - self.memory_stiffness

        if self.parameters.backfill:
            placement = (self.fill_year == year) & (self.fractions > 0)
            # Each placed group is stress-free at its own installation closure.
            self.fill_reference[placement] = np.broadcast_to(self.c, self.fractions.shape)[placement]
            stiffness = self.fractions * self.parameters.fill_modulus_pa * self.model.area_m2 / (4 * self.model.h)
            self.fill_stiffness[placement] = stiffness[placement]
        self.event_energy += self.energy(self.c, self.z, self.compaction) - before
        self.events += 1
        self.advance(0.0)

    def advance(self, dt: float) -> None:
        H = self.model.H
        c_next = self.c.copy()
        load_scale = max(1.0, np.linalg.norm(self.load))
        trial = self.constitutive(c_next, dt)
        for iteration in range(32):
            pillar, fill, z_next, compaction, tangent = trial
            residual = self.load - H @ c_next - pillar - fill
            residual_norm = np.linalg.norm(residual)
            if residual_norm <= SOLVE_TOLERANCE * load_scale:
                break
            key = tangent.tobytes()
            if self.tangent_cache is None or self.tangent_cache[0] != key:
                self.tangent_cache = key, la.cho_factor(H + np.diag(tangent))
            direction = la.cho_solve(self.tangent_cache[1], residual)
            for exponent in range(25):
                candidate = c_next + direction * 0.5**exponent
                candidate_trial = self.constitutive(candidate, dt)
                candidate_residual = self.load - H @ candidate - candidate_trial[0] - candidate_trial[1]
                if np.linalg.norm(candidate_residual) < residual_norm:
                    c_next, trial = candidate, candidate_trial
                    break
            else:
                raise ArithmeticError("equilibrium line search failed")
        else:
            raise ArithmeticError("equilibrium iteration failed to converge")

        self.max_iterations = max(self.max_iterations, iteration)
        self.condensed_balance = max(self.condensed_balance, residual_norm / load_scale)
        displacement = self.model.T @ c_next
        force = self.model.R @ displacement + self.model.B.T @ (pillar + fill - self.load)
        full_balance = np.linalg.norm(force) / load_scale
        if full_balance > BALANCE_TOLERANCE or np.max(np.abs(self.model.B @ displacement - c_next)) > 1e-8:
            raise ArithmeticError("full-space equilibrium or closure check failed")
        self.full_balance = max(self.full_balance, full_balance)

        delta = c_next - self.c
        pre_gap = self.c - self.fill_reference[:, None, :] - FILL_GAPS_M - self.compaction
        post_gap = c_next - self.fill_reference[:, None, :] - FILL_GAPS_M - compaction
        stiffness = self.fill_stiffness[:, None, :]
        contact = stiffness * np.maximum(0, post_gap)
        dissipation = (self.memory_stiffness * (c_next - z_next)) @ (z_next - self.z)
        dissipation += np.sum(contact * (compaction - self.compaction))
        loss = delta @ H @ delta + self.elastic @ delta**2 + self.memory_stiffness @ (delta - z_next + self.z)**2
        loss = 0.5 * loss + np.sum(0.5 * stiffness * (np.maximum(0, pre_gap)**2 - np.maximum(0, post_gap)**2)
                                   + contact * (post_gap - pre_gap))
        old_energy = self.energy(self.c, self.z, self.compaction)
        new_energy = self.energy(c_next, z_next, compaction)
        scale = max(1.0, abs(old_energy), abs(new_energy))
        balance = max(abs(old_energy - new_energy - dissipation - loss), -dissipation, -loss) / scale
        if balance > BALANCE_TOLERANCE or np.any(compaction < self.compaction) or np.any(fill < 0):
            raise ArithmeticError("energy balance, unilateral contact, or dissipation check failed")
        if np.max(np.abs(c_next / self.model.h)) >= 0.25:
            raise ArithmeticError("closure exceeded the reduced model's strain limit")

        self.energy_balance = max(self.energy_balance, balance)
        self.dissipation += dissipation
        if dt > 0:
            self.numerical_loss += loss
        else:
            self.instant_release += loss
        self.steps += 1
        self.c, self.z, self.compaction, self.pillar_force = c_next, z_next, compaction, pillar

    def probe(self, duration: float, increment_duration: float, past: NDArray) -> MechanicalProbe:
        model = self.model
        inner, outer = model.closure_ids, model.outer_ids
        pillar, fill, _, _, tangent = self.constitutive(self.c, duration)
        full = model.H + np.diag(tangent)
        residual = self.load - model.H @ self.c - pillar - fill
        outer_factor = la.cho_factor(full[np.ix_(outer, outer)])
        link = full[np.ix_(inner, outer)]
        eliminated = la.cho_solve(outer_factor, link.T).T
        stiffness = _symmetric(full[np.ix_(inner, inner)] - eliminated @ link.T)
        rhs = residual[inner] - eliminated @ residual[outer]
        la.cholesky(stiffness)
        exact = la.solve(full, residual, assume_a="pos")
        if np.linalg.norm(stiffness @ exact[inner] - rhs) > 1e-8 * max(1.0, np.linalg.norm(rhs)):
            raise ArithmeticError("closure Schur probe disagrees with the full solve")

        elastic_tangent = (model.R + model.B.T @ sp.diags(tangent) @ model.B).tocsc()
        indices = 4 * model.n + model.survey_ids
        rhs_surface = np.eye(5 * model.n)[:, indices]
        flexibility = _symmetric(splu(elastic_tangent).solve(rhs_surface)[indices])
        surface_stiffness = _symmetric(la.cho_solve(la.cho_factor(flexibility), np.eye(len(indices))))
        active = self.memory_stiffness[inner] > 0
        norton = active & self.norton[inner]
        strain = self.c / model.h
        stress = model.p0 + self.pillar_force / (model.area_m2 * (1 - self.q))
        return MechanicalProbe(stiffness, model.xyz_m[inner], active & ~norton, norton, self.tau[inner],
                               self.c[inner], self.z[inner], stress[inner], strain[inner],
                               self.pillar_force[inner], (self.c - past)[inner], rhs, surface_stiffness,
                               duration * SECONDS_PER_YEAR, increment_duration * SECONDS_PER_YEAR)

    def diagnostics(self) -> dict[str, float | int]:
        final_energy = self.energy(self.c, self.z, self.compaction)
        ledger = abs(self.event_energy - self.instant_release - self.dissipation - self.numerical_loss - final_energy)
        ledger /= max(1.0, abs(self.event_energy), abs(final_energy), self.instant_release, self.dissipation)
        if ledger > BALANCE_TOLERANCE:
            raise ArithmeticError("global energy ledger failed to close")
        return dict(condensed_balance=float(self.condensed_balance), full_balance=float(self.full_balance),
                    energy_balance=float(self.energy_balance), energy_ledger=float(ledger),
                    dissipation_j=float(self.dissipation), numerical_loss_j=float(self.numerical_loss),
                    event_energy_j=float(self.event_energy), instant_release_j=float(self.instant_release),
                    accepted_steps=self.steps, events=self.events, max_iterations=self.max_iterations)
