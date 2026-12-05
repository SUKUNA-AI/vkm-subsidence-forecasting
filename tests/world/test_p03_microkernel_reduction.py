import numpy as np
import pytest
from scipy.sparse import eye

from vkm_world.representations.world0.kernel_alignment import (
    GoalCandidate,
    LatentAlignment,
    PhysicalAlignment,
    choose_goal_action,
    linear_goal_errors,
)
from vkm_world.representations.world0.microkernels import (
    ElementSupport,
    PhysicalInterface,
    assemble_mechanical_forms,
    condense_ports,
    partition_basis,
    partition_elements,
    reduce_operators,
)
from vkm_world.representations.world0.ports import PortKind


def carrier():
    elements = (
        ElementSupport(10, "salt", "elastic", (0, 1, 2), 1.),
        ElementSupport(20, "salt", "elastic", (2, 3, 4), 2.),
        ElementSupport(30, "potash", "Maxwell", (4, 5, 6), 4.),
        ElementSupport(40, "salt", "elastic", (3, 7, 8), 8.),
    )
    traces = (
        PhysicalInterface("left", 10, 20, (2,), (2,)),
        PhysicalInterface("material", 20, 30, (4,), (4,)),
        PhysicalInterface("support", 20, 40, (3,), (3,)),
        PhysicalInterface("gap", 30, 40, (6,), (8,), PortKind.CONTACT),
    )
    return elements, traces, partition_elements(elements, traces, max_elements=2, max_port_dofs=3)


def assembled(elements):
    contributions = {e.element_id: np.array([[4., -.8, -.3], [-.8, 3., -.4], [-.3, -.4, 2.]]) * (i+1)
                     for i, e in enumerate(elements)}
    loads = {e.element_id: np.array([-.1, .2, .4]) * (i+1) for i, e in enumerate(elements)}
    k, f = assemble_mechanical_forms(elements, contributions, loads, size=9)
    return k, f, contributions


def test_stable_partition_unique_support_and_contact():
    elements, contacts, layout = carrier()
    reverse = partition_elements(elements[::-1], contacts[::-1], max_elements=2, max_port_dofs=3)
    assert layout == reverse
    assert [b.element_ids for b in layout.blocks] == [(10, 20), (30,), (40,)]
    assert [b.interior_dofs for b in layout.blocks] == [(0, 1, 2), (5,), (7,)]
    assert layout.interface_dofs == (3, 4)
    assert layout.retained_dofs == (3, 4, 6, 8)
    assert [(p.declaration.kind, p.left_kernel, p.right_kernel) for p in layout.ports] == [
        (PortKind.CONTACT, 1, 2), (PortKind.MECHANICAL, 0, 1), (PortKind.MECHANICAL, 0, 2),
    ]
    assert sum(b.volume for b in layout.blocks) == sum(e.volume for e in elements)
    assert len(dict(layout.element_ownership)) == len(elements)
    with pytest.raises(ValueError, match="port budget"):
        partition_elements(elements, contacts, max_elements=1, max_port_dofs=0)
    alias = PhysicalInterface("reverse-duplicate", 20, 10, (2,), (2,))
    with pytest.raises(ValueError, match="physical traces were declared twice"):
        partition_elements(elements, (*contacts, alias), max_elements=2)


def test_hard_boundary_cannot_be_bypassed_by_an_alternative_path():
    elements = [ElementSupport(i, "m", "elastic", (2*i, 9), 1.) for i in range(3)]
    edges = [PhysicalInterface("01", 0, 1, (9,), (9,)),
             PhysicalInterface("12", 1, 2, (9,), (9,)),
             PhysicalInterface("02", 0, 2, (9,), (9,), join_allowed=False)]
    layout = partition_elements(elements, edges, max_elements=3)
    assert [b.element_ids for b in layout.blocks] == [(0, 1), (2,)]
    assert layout.interface_dofs == (9,)


def test_distinct_mechanical_trace_coordinates_are_retained():
    elements = [ElementSupport(1, "m", "elastic", (0, 1, 2), 1.),
                ElementSupport(2, "m", "elastic", (3, 4, 5), 1.)]
    with pytest.raises(ValueError, match="matching coordinate identities"):
        PhysicalInterface("implicit-tie", 1, 2, (0,), (3,))
    interfaces = [PhysicalInterface("tie", 1, 2, (0,), (3,), join_allowed=False)]
    layout = partition_elements(elements, interfaces, max_elements=1, max_port_dofs=1)
    assert layout.retained_dofs == (0, 3)
    assert layout.interface_dofs == ()
    assert [block.port_dofs for block in layout.blocks] == [(0,), (3,)]
    basis = partition_basis(layout, 6, {0: np.empty((2, 0)), 1: np.empty((2, 0))})
    np.testing.assert_array_equal(basis.toarray(), np.eye(6)[:, [0, 3]])
    with pytest.raises(ValueError, match="port budget"):
        partition_elements(elements, interfaces, max_elements=1, max_port_dofs=0)


def test_element_assembly_and_schur_memory_rhs():
    elements, _, layout = carrier()
    k, load, elemental = assembled(elements)
    dense = k.toarray()
    rng = np.random.default_rng(42)
    u = rng.normal(size=9)
    assert u @ dense @ u == pytest.approx(sum(u[list(e.dofs)] @ elemental[e.element_id] @ u[list(e.dofs)] for e in elements))
    memory_force = np.array([.5, 0., -.2, 0., 0., 0., 0., .3, 0.])
    f = load + memory_force
    exact = np.linalg.solve(dense, f)
    interior = [i for b in layout.blocks for i in b.interior_dofs]
    reduced, receipt = condense_ports(k, f, interior, context={"carrier": "manufactured"})
    dropped, _ = condense_ports(k, load, interior, context={"carrier": "manufactured"})
    np.testing.assert_allclose(reduced, exact, atol=1e-12)
    assert np.linalg.norm(dropped - exact) > .01
    assert receipt["retained_dofs"] == layout.retained_dofs
    assert receipt["full_residual_linf"] < 1e-12
    assert len(receipt["operator_signature"]) == 64


def test_variable_rank_affine_and_common_congruence():
    elements, _, layout = carrier()
    k, _, _ = assembled(elements)
    basis = partition_basis(layout, 9, {0: np.array([[1.], [2.], [1.]]), 1: np.empty((1, 0))})
    assert basis.shape == (9, 6)
    np.testing.assert_array_equal(basis[list(layout.retained_dofs), :4].toarray(), np.eye(4))
    q = np.arange(6) * .1
    affine = np.eye(9)[5] * .7
    target = basis @ q + affine
    reduced = reduce_operators(k, k @ target, basis, affine=affine, forms={"mass": eye(9), "damping": .5 * k})
    np.testing.assert_allclose(reduced.solve(), target, rtol=0., atol=1e-12)
    projected_value = basis @ q
    assert q @ reduced.forms["mass"] @ q == pytest.approx(projected_value @ projected_value)
    assert q @ reduced.forms["damping"] @ q == pytest.approx(.5 * projected_value @ k @ projected_value)
    with pytest.raises(ValueError, match="different carrier"):
        reduce_operators(k, k @ target, basis, forms={"bad": eye(8)})
    with pytest.raises(ValueError, match="independent columns"):
        partition_basis(layout, 9, {0: np.ones((3, 2))})


def test_oriented_physical_work_adjoint_and_basis_invariance():
    left = np.eye(3)
    right = np.column_stack((left[:, ::-1], [.2, .4, .3]))
    weights = np.array([.3, .4, .6])
    physical = PhysicalAlignment.from_oriented_vectors(left, right, np.diag([1., 3., 4.]), np.eye(4), np.diag(weights),
                                                      "paired-face", [0., 1., 0.], [1., 0., 0.], [0., -1., 0.])
    x, y = np.array([.5, -.1, .3]), np.array([.4, .2, -.1, .5])
    traction = np.array([.3, -.2, .4])
    a, b = physical.traction_pullback(traction, weights)
    assert a @ x + b @ y == pytest.approx((weights * traction) @ physical.jump(x, y))
    a, b = physical.adjoint(traction)
    assert a @ physical.left_metric @ x + b @ physical.right_metric @ y == pytest.approx((weights * traction) @ physical.jump(x, y))
    c, d = np.diag([2., .7, .5])[:, ::-1], np.eye(4)[:, ::-1]
    reframed = physical.reframe(c, d)
    np.testing.assert_array_equal(reframed.physical_frame, physical.physical_frame)
    np.testing.assert_allclose(reframed.jump(np.linalg.solve(c, x), np.linalg.solve(d, y)), physical.jump(x, y))
    assert physical.span_mismatch() < 1e-12
    for q in (np.r_[x, y], np.ones(7)):
        assert q @ physical.penalty_matrix(np.diag(weights)) @ q >= -1e-12
    mismatched = PhysicalAlignment(left[:, :1], right, np.eye(1), np.eye(4), np.eye(3), "rank-loss")
    assert mismatched.span_mismatch() == pytest.approx(1.)


def test_distinct_latent_and_contact_paths():
    contact = PhysicalAlignment([[1.], [0.]], [[0.], [1.]], np.eye(1), np.eye(1), np.eye(2), "gap", PortKind.CONTACT)
    np.testing.assert_array_equal(contact.jump([2.], [3.]), [2., -3.])
    with pytest.raises(ValueError, match="gap or slip"):
        contact.penalty_matrix(np.eye(2))
    latent = LatentAlignment([[1., 2.], [0., 1.]], [[.5], [.5]])
    np.testing.assert_array_equal(latent.difference([2., 3.], [6.]), [5., 0.])


def test_goal_error_conservative_ownership_and_hysteresis():
    elements, _, layout = carrier()
    k, f, _ = assembled(elements)
    exact = np.linalg.solve(k.toarray(), f)
    q = np.linspace(-1., 2., len(f))
    goals = np.array([np.arange(9), np.arange(9)[::-1]], dtype=float)
    ownership = {str(b.kernel_id): b.interior_dofs for b in layout.blocks}
    ownership["port"] = layout.retained_dofs
    estimate = linear_goal_errors(k, f, q, goals, ownership)
    np.testing.assert_allclose(estimate.signed, goals @ (exact - q), atol=1e-12)
    assert np.all(np.abs(estimate.signed) <= estimate.conservative + 1e-12)
    assert estimate.adjoint_relative_residual < 1e-12
    with pytest.raises(ValueError, match="double-counted"):
        linear_goal_errors(k, f, q, goals, {**ownership, "duplicated": [0]})

    def pick(current, alternatives, steps=0):
        return choose_goal_action(current, alternatives, [.1, .1], memory_bytes_limit=100,
                                  stable_steps=steps, coarsen_dwell_steps=3)

    in_budget = GoalCandidate("CURRENT", [.03, .04], 3., 60, True)
    cheaper = GoalCandidate("COARSEN", [.06, .08], 2., 50, True)
    fallback = GoalCandidate("FALLBACK", [.01, .01], 6., 80, True)
    assert pick(in_budget, [cheaper]).action == "RETAIN"
    assert pick(in_budget, [cheaper], steps=3).action == "COARSEN"
    bad_guard = GoalCandidate("CURRENT", [.01, .01], 3., 60, False)
    assert pick(bad_guard, [cheaper]).action == "HOLD"
    assert pick(bad_guard, [cheaper, fallback]).alternative_index == 1
    needs_work = GoalCandidate("CURRENT", [.5, .5], 3., 70, True)
    smaller = GoalCandidate("REFINE", [.4, .4], 4., 85, True)
    better = GoalCandidate("REFINE", [.3, .3], 5., 90, True)
    decision = pick(needs_work, [smaller, better])
    assert (decision.action, decision.alternative_index, decision.meets_budget) == ("REFINE", 1, False)


def test_native_adaptation_requires_qualified_cost_and_error():
    def pick(current, alternatives):
        return choose_goal_action(current, alternatives, [.1], memory_bytes_limit=100,
                                  stable_steps=0, coarsen_dwell_steps=3)

    direct = GoalCandidate("CURRENT", [.03], 2., 80, True)
    unknown = GoalCandidate("CURRENT", None, 2., 80, True)
    fast = GoalCandidate("SWITCH_SOLVER", [.04], 1., 70, True)
    invalid = GoalCandidate("SWITCH_SOLVER", [.01], .1, 50, False)
    assert pick(direct, [invalid, fast]).alternative_index == 1
    assert pick(unknown, [GoalCandidate("ENRICH", None, .1, 70, True)]).action == "HOLD"
    assert pick(unknown, [GoalCandidate("REBUILD", [.02], 8., 95, True)]).action == "REBUILD"
    time_refinement = GoalCandidate("REFINE_TIME", [.04], 3., 90, True)
    over_budget = GoalCandidate("CURRENT", [.2], 2., 80, True)
    assert pick(over_budget, [time_refinement]).action == "REFINE_TIME"
