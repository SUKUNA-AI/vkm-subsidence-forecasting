"""Typed AMHF HP directions in the admitted native work-dual coordinates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import linalg, sparse
from scipy.spatial import cKDTree

from vkm_world.representations.world0.solver_capability import matrix_fingerprint


GENERATOR_REVISION = "amhf-hp-r1-directions/3"
GOAL_PROBE_REVISION = "amhf-hp-r1-manufactured-goal-probes/1"
ADJOINT_TOLERANCE = 1e-10


@dataclass(frozen=True)
class Direction:
    rhs: np.ndarray
    metadata: dict
    prescribed_motion: np.ndarray | None = None


def _metadata(origin, kind, seed, **details):
    return dict(origin=origin, kind=kind, seed=int(seed), generator_revision=GENERATOR_REVISION,
                coordinate_space="original_constrained_solver", rhs_units="native_work_dual", **details)


def physical_directions(kinematics, coordinates, interface_nodes, seed, *, variants=16,
                        work_mask=None, force_range_N=(1e3, 1e6), rejections=None):
    """Generate nodal-resultant directions on the witnessed physical XYZ trace.

    The load codec uses metres and Newtons. Only covered physical rows carry
    effort, and the original signed lift restricts effort to the free space.
    """
    xyz = np.asarray(coordinates, dtype=np.float64)
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 2 or not np.isfinite(xyz).all()
            or 3 * len(xyz) != kinematics.lift.shape[0] or variants < 1):
        raise ValueError("Physical force geometry and signed trace codec disagree")
    interface_nodes = np.asarray(interface_nodes)
    if (interface_nodes.ndim != 1 or interface_nodes.dtype.kind not in "iu"
            or np.any(interface_nodes < 0) or np.any(interface_nodes >= len(xyz))):
        raise ValueError("Interface has no native nodal address binding")
    lower, upper = force_range_N
    if not 0 < lower <= upper < np.inf:
        raise ValueError("Finite positive physical force range required")
    active = (np.diff(kinematics.lift.indptr) > 0).reshape(xyz.shape)
    if work_mask is not None:
        allowed = np.asarray(work_mask)
        if allowed.shape != xyz.shape or allowed.dtype.kind != "b":
            raise ValueError("A physical work mask must select XYZ rows")
        active &= allowed
    support = np.flatnonzero(active.any(axis=1))
    points = np.unique(xyz[support], axis=0)
    if len(points) < 2:
        raise ValueError("Native physical support has fewer than two distinct points")
    spacing = float(np.median(cKDTree(points).query(points, k=2)[0][:, 1]))
    diameter = float(np.linalg.norm(np.ptp(points, axis=0)))
    witnessed_work = kinematics.work_witness(seed)
    witness_q = np.random.default_rng(np.random.SeedSequence([seed, 700])).normal(size=kinematics.lift.shape[1])
    witness_motion = kinematics.lift @ witness_q
    witness_norm = linalg.norm(witness_motion)
    centered = xyz - points.mean(axis=0)
    interface = np.isin(np.arange(len(xyz)), interface_nodes)

    for variant in range(variants):
        rng = np.random.default_rng(np.random.SeedSequence([seed, variant]))
        for axis in rng.permutation(3):
            eligible = np.flatnonzero(active[:, axis])
            if len(eligible) < 2:
                _reject(rejections, "physical_axis", "insufficient_work_support", variant=variant, axis=int(axis))
                continue
            p, q = rng.choice(eligible, size=2, replace=False)
            delta = centered - centered[p]
            distance = np.linalg.norm(delta, axis=1)
            radius = np.exp(rng.uniform(np.log(2 * spacing), np.log(max(2 * spacing, diameter / 4))))
            rho = np.exp(-0.5 * (distance / radius) ** 2)
            axes = rng.normal(size=3)
            axes /= np.linalg.norm(axes)
            projection = centered @ axes
            extent = float(np.ptp(projection[eligible]))
            phase = rng.uniform(-np.pi, np.pi)
            long_wave = max(extent, 8 * spacing) * rng.uniform(.7, 1.6)
            short_wave = rng.uniform(4., 8.) * spacing
            low = np.cos(2 * np.pi * projection / long_wave + phase)
            high = np.cos(2 * np.pi * projection / short_wave + phase)
            point = np.zeros(len(xyz))
            point[p] = 1.
            dipole = point.copy()
            dipole[q] = -1.
            envelopes = [
                ("distributed", "distributed_resultant", .75 + .25 * low, {"wavelength_m": long_wave}),
                ("local_dipole", "nodal", point, {"nodes": [int(p)]}),
                ("local_dipole", "balanced_dipole", dipole,
                 {"nodes": [int(p), int(q)], "span_m": float(distance[q]), "net_effort_N": 0.}),
                ("distributed", "physical_patch", rho, {"node": int(p), "radius_m": radius}),
                ("distributed", "long_wave", low, {"wavelength_m": long_wave}),
                ("distributed", "short_wave", high,
                 {"wavelength_m": short_wave, "mesh_spacing_m": spacing}),
                ("distributed", "global_local_mix", .5 * low + rho, {"radius_m": radius, "wavelength_m": long_wave}),
            ]
            if len(eligible) >= 5:
                count = min(6, len(eligible))
                nearest = np.argpartition(distance[eligible], count - 1)[:count]
                multipole_nodes = np.sort(eligible[nearest])
                span = float(np.max(distance[multipole_nodes]))
                if span > 0.:
                    moments = np.vstack((np.ones(len(nearest)), (delta[multipole_nodes] / span).T))
                    null = linalg.null_space(moments)
                    coefficients = null @ rng.normal(size=null.shape[1])
                    coefficients /= linalg.norm(coefficients)
                    multipole = np.zeros(len(xyz))
                    multipole[multipole_nodes] = coefficients
                    envelopes.append(("local_dipole", "balanced_multipole", multipole,
                        {"nodes": multipole_nodes.tolist(), "span_m": span,
                         "scaled_moment_defect": float(linalg.norm(moments @ coefficients))}))
            interface_support = eligible[interface[eligible]]
            if len(interface_support):
                anchor = int(rng.choice(interface_support))
                offset = np.linalg.norm(centered - centered[anchor], axis=1)
                patch = np.exp(-0.5 * (offset / radius) ** 2) * interface
                envelopes.append(("interface", "interface_patch", patch, {"node": anchor, "radius_m": radius}))
            else:
                _reject(rejections, "interface_patch", "empty_interface_work_support",
                        variant=variant, axis=int(axis))

            for origin, kind, scalar, description in envelopes:
                weight = np.where(active[:, axis], scalar, 0.)
                size = linalg.norm(weight)
                if size == 0.:
                    _reject(rejections, kind, "empty_work_support", variant=variant, axis=int(axis))
                    continue
                magnitude = float(np.exp(rng.uniform(np.log(lower), np.log(upper))))
                force = np.zeros_like(xyz)
                force[:, axis] = weight * (magnitude / size)
                rhs = kinematics.pull(force)
                if not np.any(rhs):
                    _reject(rejections, kind, "annihilated_by_signed_work_map", variant=variant, axis=int(axis))
                    continue
                work_error = abs(force.ravel() @ witness_motion - rhs @ witness_q) / (magnitude * witness_norm)
                if work_error > 2e-14:
                    raise ArithmeticError("Generated nodal effort violates discrete virtual work")
                yield Direction(rhs, _metadata(
                    origin, kind, seed, **description, variant=variant, physical_axis=int(axis),
                    source_space="physical_nodal", physical_force_l2_N=magnitude,
                    nodal_support=int(np.count_nonzero(weight)), virtual_work_defect=float(work_error),
                    work_map_witness=witnessed_work,
                ))


def _reject(rejections, kind, reason, **details):
    if rejections is not None:
        rejections.append(dict(kind=kind, reason=reason, **details))


def _verify_spd(matrix, capability):
    if (not sparse.isspmatrix_csr(matrix) or matrix.dtype != np.float64
            or capability.system_class != "SPD" or capability.matrix_sha256 != matrix_fingerprint(matrix)):
        raise ValueError("Direction generation requires an exact admitted native FP64 SPD operator")


def _scale(diagonal_scale, size):
    scale = np.asarray(diagonal_scale, dtype=np.float64)
    if scale.shape != (size,) or not np.isfinite(scale).all() or np.any(scale <= 0.):
        raise ValueError("Equilibrated coordinates require a finite positive scale")
    return scale


def _work_columns(loads, scale, limit):
    columns = []
    for index, value in enumerate(loads):
        if index >= limit:
            break
        load = np.asarray(value, dtype=np.float64)
        if load.shape != scale.shape or not np.isfinite(load).all():
            raise ValueError("Trial load is not on the original constrained support")
        column = scale * load
        if linalg.norm(column) > 0.:
            columns.append(column)
    return columns


def _append_basis(basis, candidates, maximum):
    room = maximum - basis.shape[1]
    if room <= 0 or not candidates.shape[1]:
        return basis
    lengths = linalg.norm(candidates, axis=0)
    keep = lengths > 0.
    candidates = candidates[:, keep] / lengths[keep]
    if not candidates.shape[1]:
        return basis
    for _ in range(2):
        candidates -= basis @ (basis.T @ candidates)
    orthogonal, factor, _ = linalg.qr(candidates, mode="economic", pivoting=True)
    rank = min(room, np.count_nonzero(np.abs(factor.diagonal()) > 1e-10))
    return np.concatenate((basis, orthogonal[:, :rank]), axis=1)


def _ritz(matrix, apply, initial, factor, scale, *, basis_size, depth):
    n = matrix.shape[0]
    basis = _append_basis(np.empty((n, 0)), initial, basis_size)
    width = max(1, min(6, basis.shape[1]))
    forward = inverse = basis[:, :width]
    for _ in range(depth):
        if basis.shape[1] == basis_size:
            break
        forward = apply(forward)
        inverse = factor.solve(inverse / scale[:, None]) / scale[:, None]
        # Normalize between Krylov steps to avoid amplification overflow.
        forward /= linalg.norm(forward, axis=0)
        inverse /= linalg.norm(inverse, axis=0)
        basis = _append_basis(basis, np.concatenate((inverse, forward), axis=1), basis_size)
    image = apply(basis)
    gram = basis.T @ image
    values, vectors = linalg.eigh(0.5 * (gram + gram.T))
    if not np.isfinite(values).all() or values[0] <= 0.:
        raise ArithmeticError("Ritz restriction failed positivity in the admitted SPD support")
    orthogonality = float(np.max(np.abs(basis.T @ basis - np.eye(basis.shape[1]))))
    if orthogonality > 1e-10:
        raise ArithmeticError("Krylov basis failed the orthogonality witness")
    return basis, values, vectors, orthogonality


def spectral_directions(matrix, diagonal_scale, seed, *, factor, capability, trial_loads=(),
                        interface_mask=None, modes_per_band=8, basis_size=56, depth=4, mixes=32,
                        preconditioner=None, motion_l2=1., ritz_tolerance=.1, rejections=None):
    """Make measurable Rayleigh-Ritz probes of the sparse equilibrated operator.

    A bounded mixed Krylov space uses original sparse products and the admitted
    scaled Cholesky solves. A projected vector remains a probe if its full
    Ritz defect exceeds the declared approximation tolerance.
    """
    _verify_spd(matrix, capability)
    n = matrix.shape[0]
    scale = _scale(diagonal_scale, n)
    if (modes_per_band < 1 or basis_size < 3 or depth < 0 or mixes < 0
            or not 0. < motion_l2 < np.inf or not 0. < ritz_tolerance < 1.):
        raise ValueError("Invalid bounded Krylov or Ritz contract")
    basis_size = min(n, basis_size)
    mask = np.zeros(n, dtype=bool) if interface_mask is None else np.asarray(interface_mask)
    if mask.shape != (n,) or mask.dtype.kind != "b":
        raise ValueError("Interface mask does not bind to the constrained coordinate space")
    rng = np.random.default_rng(seed)
    refined = _work_columns(trial_loads, scale, max(1, basis_size // 8))
    initial = [rng.choice((-1., 1.), n) for _ in range(min(4, n))]
    initial.extend(refined)
    if mask.any():
        initial.extend([mask * rng.choice((-1., 1.), n) for _ in range(2)])
    if capability.symmetric_part_defect:
        transpose = matrix.T

        def action(v):
            return .5 * ((matrix @ v) + (transpose @ v))
    else:
        def action(v):
            return matrix @ v

    def apply(block):
        weights = scale[:, None] if block.ndim == 2 else scale
        return weights * action(weights * block)

    basis, values, vectors, orthogonality = _ritz(
        matrix, apply, np.column_stack(initial), factor, scale, basis_size=basis_size, depth=depth,
    )
    rank = len(values)
    if rank < 3:
        _reject(rejections, "spectral_bands", "projected_rank_below_three", rank=rank)
    picks = {}
    for band, indices in zip(("low", "intermediate", "high"), np.array_split(np.arange(rank), 3), strict=True):
        if band == "low":
            chosen = indices[:modes_per_band]
        elif band == "high":
            chosen = indices[-modes_per_band:]
        else:
            chosen = indices[np.linspace(0, len(indices) - 1, min(len(indices), modes_per_band), dtype=int)]
        picks.update((int(index), band) for index in chosen)
    low, high = map(float, values[[0, -1]])

    def candidate(q, kind, band, **details):
        image = apply(q)
        value = float(q @ image)
        defect = float(linalg.norm(image - value * q))
        relative = defect / max(float(linalg.norm(image)), abs(value))
        motion = scale * q
        motion *= motion_l2 / linalg.norm(motion)
        rhs = matrix @ motion
        rhs_norm = linalg.norm(rhs)
        if not rhs_norm or not np.isfinite(rhs).all() or value <= 0.:
            raise ArithmeticError("Positive-definite action did not yield a finite manufactured RHS")
        status = "resolved_ritz" if relative <= ritz_tolerance else "projected_probe"
        return Direction(rhs, _metadata(
            "spectral", kind, seed, **details, spectral_band=band, rayleigh_value=value,
            spectral_ratio_to_projected_upper=value / high, projected_extremes=[low, high],
            absolute_ritz_residual=defect, relative_ritz_residual=relative,
            ritz_tolerance=ritz_tolerance, ritz_status=status, projected_rank=rank,
            basis_orthogonality_error=orthogonality, interface_mass_fraction=float(q[mask] @ q[mask]),
            response_amplification=float(motion_l2 / rhs_norm), source_space="equilibrated_solver_motion",
        ), motion)

    modes = basis @ vectors[:, list(picks)]
    for q, (index, band) in zip(modes.T, picks.items(), strict=True):
        item = candidate(q, "ritz_probe", band, ritz_index=index)
        result = item.metadata
        result["near_null_candidate"] = (
            band == "low" and result["ritz_status"] == "resolved_ritz" and result["spectral_ratio_to_projected_upper"] <= 1e-6
        )
        yield item

    # Distinct signed mixtures in the same or different Ritz bands. An
    # independently measured defect is kept for every manufactured load.
    pairs = [(left, right) for left in range(len(picks)) for right in range(left + 1, len(picks))]
    keys, bands = list(picks), list(picks.values())
    for sequence, pair in enumerate(rng.permutation(len(pairs))[:mixes]):
        left, right = pairs[pair]
        angle = rng.uniform(np.pi / 6, np.pi / 3)
        weights = (float(np.cos(angle)), float(rng.choice((-1., 1.)) * np.sin(angle)))
        q = weights[0] * modes[:, left] + weights[1] * modes[:, right]
        band = bands[left] if bands[left] == bands[right] else "mixed"
        yield candidate(q, "ritz_mixture", band, combination=sequence,
                        source_ritz_indices=[keys[left], keys[right]], weights=weights)

    if mask.any():
        support = np.flatnonzero(mask)
        trial = rng.choice((-1., 1.), (n, min(6, len(support)))) * mask[:, None]
        local = _append_basis(np.empty((n, 0)), trial, trial.shape[1])
        block = local.T @ apply(local)
        local_values, local_vectors = linalg.eigh(0.5 * (block + block.T))
        if local_values[0] <= 0.:
            raise ArithmeticError("The admitted interface principal restriction failed positivity")
        for index in np.unique([0, len(local_values) - 1]):
            yield candidate(local @ local_vectors[:, index], "interface_projected_ritz", "interface",
                            local_ritz_index=int(index))
    if preconditioner is not None and preconditioner.matrix_sha256 != capability.matrix_sha256:
        raise ValueError("Classical preconditioner does not bind to the admitted operator")
    diagonal = matrix.diagonal()
    for index, column in enumerate(refined):
        load = column / scale
        z = load / diagonal if preconditioner is None else preconditioner.operator @ load
        image = matrix @ z
        numerator, denominator = float(load @ z), float(z @ image)
        if not 0. < numerator < np.inf or not 0. < denominator < np.inf:
            raise ArithmeticError("Classical first action has invalid preconditioned work")
        residual = load - (numerator / denominator) * image
        if linalg.norm(scale * residual) <= 64 * np.finfo(float).eps * linalg.norm(column):
            _reject(rejections, "post_preconditioned_residual", "arithmetic_floor", trial_index=index)
            continue
        yield Direction(residual, _metadata(
            "spectral", "post_preconditioned_residual", seed, trial_index=index,
            spectral_band="post_preconditioned", source_space="original_constrained_solver",
            preconditioner="Jacobi" if preconditioner is None else preconditioner.title,
            equilibrated_residual_fraction=float(linalg.norm(scale * residual) / linalg.norm(column)),
        ))


def manufactured_directions(matrix, diagonal_scale, seed, *, capability, count=4, motion_l2=1.):
    """Prescribe independent coordinate probes with exact original matrix action."""
    _verify_spd(matrix, capability)
    scale = _scale(diagonal_scale, matrix.shape[0])
    if count < 0 or not 0. < motion_l2 < np.inf:
        raise ValueError("Invalid manufactured probe budget")
    rng = np.random.default_rng(seed)
    for index in range(count):
        motion = scale * rng.choice((-1., 1.), matrix.shape[0])
        motion *= motion_l2 / linalg.norm(motion)
        yield Direction(matrix @ motion, _metadata(
            "manufactured", "signed_algebraic_motion", seed, probe_index=index,
            source_space="equilibrated_solver_motion", motion_l2=motion_l2,
        ), motion)


def _adjoint(matrix, factor, rows, refinements):
    """Keep the best bounded refinement of the transpose residual in FP64."""
    transpose = matrix.T
    solutions = factor.solve(rows)
    best = solutions.copy()
    best_defects = linalg.norm(rows - transpose @ best, axis=0)
    for _ in range(refinements):
        selection = best_defects >= ADJOINT_TOLERANCE * linalg.norm(rows, axis=0)
        if not selection.any():
            break
        residual = rows[:, selection] - transpose @ solutions[:, selection]
        solutions[:, selection] += factor.solve(residual)
        defects = linalg.norm(rows - transpose @ solutions, axis=0)
        improved = defects < best_defects
        if not improved.any():
            break
        best[:, improved] = solutions[:, improved]
        best_defects[improved] = defects[improved]
    return best


def local_goal_covectors(goals, goal_sources, kinematics, coordinates, *, count_per_goal=6):
    """Localize an existing vertical covector on exactly traced physical rows.

    The restricted signed covector keeps the parent observation units and
    normalization. It is an inferred component of the original observation.
    """
    covectors = np.asarray(goals, dtype=np.float64)
    xyz = np.asarray(coordinates, dtype=np.float64)
    lift = kinematics.lift.tocsc(copy=False)
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.size != lift.shape[0] or not np.isfinite(xyz).all()
            or covectors.shape != (len(goal_sources), lift.shape[1])
            or not np.isfinite(covectors).all() or count_per_goal < 0):
        raise ValueError("Local goals require the exact physical trace and parent goal covectors")
    trace_sizes = np.diff(lift.indptr)
    vertical = np.flatnonzero((kinematics.axis == 2) & (trace_sizes == 1))
    nodes = lift.indices[lift.indptr[vertical]] // 3
    localized, definitions = [], []
    for goal, source in zip(covectors, goal_sources, strict=True):
        if any(not source.get(key) for key in ("source_id", "observation_mapping", "unit")):
            raise ValueError("Local goal covectors require a bound parent observation")
        nonzero = goal[vertical] != 0.
        original_rows, geometry = vertical[nonzero], xyz[nodes[nonzero]]
        if count_per_goal == 0 or len(original_rows) < 8:
            continue
        extent = np.ptp(geometry, axis=0)
        axis = int(np.argmax(extent))
        if extent[axis] <= 0.:
            continue
        centers = np.linspace(.08, .92, count_per_goal)
        radii = extent[axis] * np.resize([.13, .22, .32], count_per_goal)
        origin = geometry.min(axis=0)
        for index, (fraction, radius) in enumerate(zip(centers, radii, strict=True)):
            coordinate = float(origin[axis] + fraction * extent[axis])
            anchor = geometry[np.argmin(abs(geometry[:, axis] - coordinate))]
            distance = linalg.norm(geometry - anchor, axis=1)
            weight = np.maximum(1. - (distance / radius) ** 2, 0.) ** 2
            if np.count_nonzero(weight) < 4:
                continue
            restricted = np.zeros_like(goal)
            restricted[original_rows] = goal[original_rows] * weight
            localized.append(restricted)
            definitions.append(dict(source_id=f"{source['source_id']}/local_{index}", unit=source["unit"],
                observation_mapping=dict(parent=source["observation_mapping"], geometry="signed_native_vertical_trace",
                    equation="g_local[i] = g_parent[i] * max(1 - distance[i]^2 / radius^2, 0)^2",
                    center_m=anchor.tolist(), radius_m=float(radius),
                    retained_nonzero_native_rows=int(np.count_nonzero(restricted)))))
    return np.asarray(localized).reshape(-1, lift.shape[1]), definitions


def goal_response_probes(matrix, goals, goal_sources, kinematics, coordinates, seed, *, capability,
                         excluded_native_mask=None, work_mask=None, count_per_goal=6,
                         physical_motion_l2_m=1e-4, rejections=None):
    """Prescribe matched nodal motions on the injective signed vertical trace.

    On selected columns with u_i = L[r,i] d_i, the physical covector is
    h_i = g_i / L[r,i]. The full-support probe follows h, while local probes
    follow compactly weighted h. All use the original sparse action b = A d.
    """
    _verify_spd(matrix, capability)
    xyz = np.asarray(coordinates, dtype=np.float64)
    rows = np.asarray(goals, dtype=np.float64)
    lift = kinematics.lift.tocsc(copy=False)
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.size != lift.shape[0] or not np.isfinite(xyz).all()
            or rows.shape != (len(goal_sources), matrix.shape[0]) or lift.shape[1] != matrix.shape[0]
            or not np.isfinite(rows).all() or count_per_goal < 0
            or not 0. < physical_motion_l2_m < np.inf):
        raise ValueError("Goal response probes need a qualified covector and its exact signed map")
    allowed = np.ones(lift.shape[1], dtype=bool)
    if excluded_native_mask is not None:
        excluded = np.asarray(excluded_native_mask)
        if excluded.shape != allowed.shape or excluded.dtype.kind != "b":
            raise ValueError("Protected goal probe coordinates need a boolean native mask")
        allowed &= ~excluded
    candidates = np.flatnonzero(allowed & (kinematics.axis == 2) & (np.diff(lift.indptr) == 1))
    addresses = lift.indices[lift.indptr[candidates]]
    row_nnz = np.diff(kinematics.lift.indptr)
    bijective = (addresses % 3 == 2) & (row_nnz[addresses] == 1)
    if work_mask is not None:
        permitted = np.asarray(work_mask)
        if permitted.shape != xyz.shape or permitted.dtype.kind != "b":
            raise ValueError("A physical goal work mask must select XYZ rows")
        bijective &= permitted.ravel()[addresses]
    columns, physical_rows = candidates[bijective], addresses[bijective]
    signed_scale = lift.data[lift.indptr[columns]]
    if not np.isfinite(signed_scale).all() or np.any(signed_scale == 0.):
        raise ValueError("The injective physical motion map is singular or nonfinite")

    for goal, source in zip(rows, goal_sources, strict=True):
        if any(not source.get(key) for key in ("source_id", "observation_mapping", "unit")):
            raise ValueError("A goal response probe requires a qualified observation binding")
        covector = goal[columns] / signed_scale
        covector_norm = linalg.norm(covector)
        if covector_norm <= 0.:
            _reject(rejections, "manufactured_goal_response", "no_exact_physical_goal_support",
                    goal_source=source["source_id"])
            continue
        restricted = np.zeros_like(goal)
        restricted[columns] = goal[columns]
        local, local_sources = local_goal_covectors(
            restricted[None, :], [source], kinematics, xyz, count_per_goal=count_per_goal)
        payloads = [(restricted, dict(source, scope="exact_vertical_goal_support"))]
        payloads.extend(zip(local, local_sources, strict=True))
        emitted = []
        for selected, direction_source in payloads:
            weighted = selected[columns] / signed_scale
            gain = linalg.norm(weighted)
            if gain == 0.:
                _reject(rejections, "manufactured_goal_response", "empty_local_goal_support",
                        goal_source=direction_source["source_id"])
                continue
            unit_motion = weighted / gain
            if any(abs(unit_motion @ previous) >= 1. - 1e-8 for previous in emitted):
                _reject(rejections, "manufactured_goal_response", "collinear_physical_projection",
                        goal_source=direction_source["source_id"])
                continue
            physical = unit_motion * physical_motion_l2_m
            motion = np.zeros(matrix.shape[0])
            motion[columns] = physical / signed_scale
            traced = kinematics.lift @ motion
            expected = np.zeros_like(traced)
            expected[physical_rows] = physical
            map_error = linalg.norm(traced - expected) / physical_motion_l2_m
            response = float(goal @ motion)
            physical_response = float(covector @ traced[physical_rows])
            response_error = abs(response - physical_response) / (covector_norm * physical_motion_l2_m)
            if not (np.isfinite(response) and response > 0. and map_error < 2e-14 and response_error < 2e-14):
                raise ArithmeticError("Original covector and the signed physical trace disagree")
            rhs = matrix @ motion
            if not np.isfinite(rhs).all() or linalg.norm(rhs) == 0.:
                raise ArithmeticError("Manufactured goal motion has no resolvable original action")
            emitted.append(unit_motion)
            metadata = _metadata(
                "goal", "manufactured_goal_response", seed, source_space="signed_physical_nodal_motion",
                construction="physical_goal_projection_and_original_sparse_action",
                goal_source=source, direction_source=direction_source, goal_response=response,
                goal_response_unit=source["unit"], physical_motion_l2_m=float(linalg.norm(traced)),
                maximum_nodal_motion_m=float(np.max(np.abs(traced))),
                maximum_response_at_l2_budget=float(covector_norm * physical_motion_l2_m),
                retained_covector_l2_fraction=float(linalg.norm(restricted) / linalg.norm(goal)),
                traced_nonzero_rows=int(np.count_nonzero(traced)), signed_motion_relative_defect=float(map_error),
                goal_work_duality_defect=float(response_error),
            )
            yield Direction(rhs, dict(metadata, generator_revision=GOAL_PROBE_REVISION), motion)


def goal_directions(matrix, factor, goals, goal_sources, seed, *, capability, diagonal_scale,
                    variants=12, scaled_rhs_l2=1., adjoint_motion_l2=1e-3, work_trial=None, rejections=None):
    """Generate adjoint-sensitive RHS without consulting observed target values.

    Each goal source identifies the immutable observation mapping and its unit.
    A force maximizing directional response for a given scaled force budget is
    parallel to the adjoint covector expressed in the equilibrated force space.
    The adjoint itself is a distinct, energy-goal-sensitive prescribed motion.
    """
    _verify_spd(matrix, capability)
    scale = _scale(diagonal_scale, matrix.shape[0])
    goals = np.asarray(goals, dtype=np.float64)
    if (goals.ndim != 2 or goals.shape[1] != len(scale) or goals.shape[0] != len(goal_sources)
            or not np.isfinite(goals).all() or variants < 0 or not 0. < scaled_rhs_l2 < np.inf
            or not 0. <= adjoint_motion_l2 < np.inf):
        raise ValueError("Goal sources and native observation covectors disagree")
    for source in goal_sources:
        if any(not source.get(key) for key in ("source_id", "observation_mapping", "unit")):
            raise ValueError("An admitted goal requires a source id, mapping and units")
    if len({source["unit"] for source in goal_sources}) > 1:
        raise ValueError("Combined goals must have a common unit")
    if not len(goals):
        _reject(rejections, "adjoint", "no_qualified_observation_mappings")
        return
    if np.any(linalg.norm(goals, axis=1) == 0.):
        raise ValueError("A zero observation covector cannot supply a goal-sensitive direction")
    rng = np.random.default_rng(seed)
    trial = rng.normal(size=len(scale)) if work_trial is None else np.asarray(work_trial, dtype=np.float64)
    if trial.shape != scale.shape or not np.isfinite(trial).all() or not np.any(trial):
        raise ValueError("Adjoint identity needs a nonzero native motion witness")
    action = matrix @ trial
    accepted = []

    def qualify(goal, adjoint, ingredients, index):
        residual = linalg.norm(goal - matrix.T @ adjoint) / linalg.norm(goal)
        lhs, rhs = float(goal @ trial), float(adjoint @ action)
        normalizer = max(linalg.norm(goal) * linalg.norm(trial), linalg.norm(adjoint) * linalg.norm(action))
        identity = abs(lhs - rhs) / normalizer
        if not residual < ADJOINT_TOLERANCE or not identity <= 1e-12:
            _reject(rejections, "adjoint", "transpose_readback_or_identity", index=index,
                    original_adjoint_relative_residual=float(residual), identity_scaled_defect=float(identity))
            return None
        equilibrated_dual = adjoint / scale
        load = (equilibrated_dual / scale) * (scaled_rhs_l2 / linalg.norm(equilibrated_dual))
        witness = dict(goal_index=index, goal_sources=ingredients, source_space="goal_adjoint",
                       original_adjoint_relative_residual=float(residual), identity_scaled_defect=float(identity))
        directions = [Direction(load, _metadata(
            "goal", "adjoint_force", seed, **witness,
            scaled_rhs_l2=scaled_rhs_l2, adjoint_response=float(adjoint @ load),
        ))]
        if adjoint_motion_l2 > 0.:
            motion = adjoint * (adjoint_motion_l2 / linalg.norm(adjoint))
            load = matrix @ motion
            primal, dual = float(goal @ motion), float(adjoint @ load)
            identity_error = abs(primal - dual) / max(abs(primal), abs(dual)) if primal or dual else None
            if identity_error is not None and primal > 0. and identity_error < ADJOINT_TOLERANCE:
                directions.append(Direction(load, _metadata(
                    "goal", "adjoint_motion", seed, **witness, motion_l2=adjoint_motion_l2,
                    goal_response=primal, adjoint_response=dual, goal_motion_identity_relative=identity_error,
                ), motion))
            else:
                _reject(rejections, "adjoint_motion", "goal_action_readback", index=index,
                        goal_motion_identity_relative=identity_error)
        return directions

    for start in range(0, len(goals), 12):
        rows = goals[start:start + 12]
        adjoints = _adjoint(matrix, factor, rows.T, 4)
        for offset, (goal, adjoint) in enumerate(zip(rows, adjoints.T, strict=True)):
            index = start + offset
            directions = qualify(goal, adjoint, [dict(goal_sources[index], weight=1.)], index)
            if directions:
                accepted.append((index, goal, adjoint))
                yield from directions
    if len(accepted) >= 2:
        for variant in range(variants):
            first, second = sorted(rng.choice(len(accepted), size=2, replace=False))
            left, right = accepted[first], accepted[second]
            angle = rng.uniform(np.pi / 6, np.pi / 3)
            alpha, beta = float(np.cos(angle)), float(rng.choice((-1., 1.)) * np.sin(angle))
            goal = alpha * left[1] + beta * right[1]
            adjoint = alpha * left[2] + beta * right[2]
            ingredients = [dict(goal_sources[left[0]], weight=alpha), dict(goal_sources[right[0]], weight=beta)]
            directions = qualify(goal, adjoint, ingredients, len(goals) + variant)
            if directions:
                yield from directions
