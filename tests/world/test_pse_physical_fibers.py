import numpy as np
import pytest
from scipy import sparse

from vkm_world.representations.world0.physical_ports import (
    PackedPhysicalPorts,
    PortBoundary,
    PortField,
    PortIncidence,
)
from vkm_world.representations.world0.pse_decoder import PhysicalDecoder, canonical_lift
from vkm_world.representations.world0.pse_features import (
    PORT_UNITS,
    FiberLayout,
    FieldSpec,
    PhysicalFeatures,
    SignedValues,
    canonical_fiber_values,
)
from vkm_world.representations.world0.solver_capability import matrix_fingerprint


def fixture(negate=False, reverse_normal=False):
    sizes = np.array([2, 3, 2, 4, 3, 2, 3, 2])
    memory_width = np.array([1, 4, 0, 3, 5, 0, 2, 1])
    d_ptr = np.r_[0, sizes.cumsum()]
    layout = FiberLayout(tuple(f"kernel-{i}" for i in range(len(sizes))), d_ptr, np.r_[0, memory_width.cumsum()])
    n = d_ptr[-1] + 2
    axis = np.arange(n - 1)
    springs = sparse.csr_matrix((np.r_[np.ones(n - 1), -np.ones(n - 1)],
                                 (np.r_[axis, axis], np.r_[axis, axis + 1])), shape=(n - 1, n))
    matrix = (springs.T @ springs + 0.4 * sparse.eye(n)).tocsr()
    lift = sparse.eye(n, d_ptr[-1], format="csr")
    protected = sparse.csr_matrix(np.column_stack((np.ones(n), np.linspace(-1., 1., n))))
    decoder = PhysicalDecoder(matrix, matrix_fingerprint(matrix), layout, lift, protected)
    trace_rows = []
    incidence, offsets = [], [0]
    for pair in range(len(sizes) - 1):
        rank = 1 + pair % 2
        boundary = PortBoundary.CONTACT if pair % 3 == 1 else PortBoundary.TIED
        for owner, side in ((pair, 1), (pair + 1, -1)):
            addresses = tuple(map(int, np.arange(d_ptr[owner], d_ptr[owner] + rank)))
            normal = float(side)
            if reverse_normal and pair == 0 and side == -1:
                normal = 1.
            incidence.append(PortIncidence(
                f"port-{pair}", layout.kernel_ids[owner], f"surface-{pair}", "common-axes",
                f"orientation-{pair}", side, tuple(f"mode-{i}" for i in range(rank)), boundary,
                native_rows=addresses, normal=(normal, 0., 0.), tangent=(0., 1., 0.),
            ))
            trace_rows.extend(addresses)
            offsets.append(len(trace_rows))
    selectors = sparse.coo_matrix((np.ones(len(trace_rows)), (np.arange(len(trace_rows)), trace_rows)),
                                  shape=(len(trace_rows), n))
    ports = PackedPhysicalPorts(selectors, offsets, incidence, carrier_id="manufactured-physical-chain")
    sign = -1. if negate else 1.
    direction = np.where(np.arange(n) % 2 == 0, 1., -1.)
    displacement = sign * direction
    effort = ports.gather(direction)
    packet = ports.sample(displacement, fields={
        "memory_trace": PortField.available(ports.gather(displacement * 0.3), "m"),
        "effort": PortField.available(effort, "N"),
        "strain": PortField.unknown(2 * len(incidence), "1", offsets=2 * np.arange(len(incidence) + 1),
                                    row_labels=("xx", "xy") * len(incidence)),
    }, dt_s=8.)
    specs = tuple(FieldSpec(name, "port", "port", unit, 2.) for name, unit in PORT_UNITS.items()) + (
        FieldSpec("u_basis", "mechanical", "kinematic", "m", 1.),
        FieldSpec("q_branch", "memory", "hereditary", "1", 0.5),
        FieldSpec("storage", "kernel", "energy", "J", 4.),
        FieldSpec("material_a", "kernel", "operator", "1", 1.),
        FieldSpec("goal_dual", "mechanical", "goal", "1", 2.),
    )
    fields = {
        "u_basis": SignedValues(displacement[:d_ptr[-1]], np.ones(d_ptr[-1], dtype=bool)),
        "q_branch": SignedValues(np.sin(np.arange(layout.m_ptr[-1])), np.ones(layout.m_ptr[-1], dtype=bool)),
        "storage": SignedValues.unknown(len(sizes)),
        "material_a": SignedValues(np.arange(len(sizes)) % 2, np.ones(len(sizes), dtype=bool)),
        "goal_dual": SignedValues.unknown(d_ptr[-1]),
    }
    return decoder, PhysicalFeatures(layout, packet, fields, specs)


def test_pse_preserves_raw_signs_independent_widths_and_physics_scales():
    decoder, frame = fixture()
    _, opposite = fixture(negate=True)
    assert len({tuple(frame.p_i), tuple(frame.layout.d_i), tuple(frame.layout.m_i)}) == 3
    assert frame.p_ptr[-1] == frame.packet.offsets[-1]
    assert frame.layout.d_ptr[-1] == decoder.lift.shape[1]
    assert frame.layout.m_ptr[-1] == len(frame.rows["q_branch"].source.values)
    assert frame.rows["strain"].source.values.size != frame.rows["displacement"].source.values.size
    assert not frame.rows["strain"].source.valid.any()
    np.testing.assert_array_equal(frame.rows["strain"].model_inputs()[:, :2], 0.)
    assert np.isnan(frame.rows["strain"].source.values).all()
    disp = frame.packet.fields["displacement"].values
    rev = opposite.packet.fields["displacement"].values
    np.testing.assert_array_equal(disp, -rev)
    np.testing.assert_array_equal(disp**2, rev**2)
    np.testing.assert_array_equal(frame.rows["displacement"].model_inputs()[:, 0], disp / 2.)
    effort = frame.packet.fields["effort"].values
    assert effort @ disp == -(effort @ rev)
    assert effort @ disp > 0.
    with pytest.raises(ValueError):
        frame.rows["displacement"].source.values[0] = 0.
    with pytest.raises(ValueError, match="precision"):
        SignedValues([1e-150], [True]).scaled(1.)
    with pytest.raises(ValueError, match="precision"):
        SignedValues([1e300], [True]).scaled(1.)


def test_multiple_mechanical_coordinates_and_protected_energy_pairing():
    decoder, _ = fixture()
    count = decoder.lift.shape[1]
    eye = np.eye(count)
    assert np.linalg.matrix_rank(np.column_stack([decoder.lift_motion(x) for x in eye[:2]])) == 2
    r = np.linspace(-2., 1., decoder.matrix.shape[0])
    coefficients = np.cos(np.arange(count))
    seed = np.sin(np.arange(r.size))
    actual = decoder.components(r, coefficients, seed)
    np.testing.assert_array_equal(actual.global_seed, seed)
    np.testing.assert_allclose(decoder.protected.T @ (decoder.matrix @ actual.learned_complement), 0., atol=3e-15)
    np.testing.assert_allclose(decoder.protected.T @ (decoder.matrix @ actual.value),
                               decoder.protected.T @ r, rtol=2e-15, atol=3e-15)
    assert actual.protected_defect < 1e-14
    np.testing.assert_allclose(coefficients @ decoder.restrict_effort(r), decoder.lift_motion(coefficients) @ r)
    zero = decoder.components(np.zeros_like(r), coefficients, seed)
    np.testing.assert_array_equal(zero.value, 0.)


def test_equivalent_basis_rotation_reproduces_native_correction_and_dual_pairing():
    decoder, _ = fixture()
    width = decoder.layout.d_i
    rng = np.random.default_rng(20261205)
    rotations = tuple(np.linalg.qr(rng.normal(size=(k, k)))[0] for k in width)
    block_rotation = sparse.block_diag(rotations, format="csr")
    raw_lift = decoder.lift @ block_rotation
    new = canonical_lift(raw_lift, decoder.layout, rotations)
    np.testing.assert_allclose(new.toarray(), decoder.lift.toarray(), atol=1e-15)
    r = rng.normal(size=decoder.matrix.shape[0])
    x = rng.normal(size=decoder.lift.shape[1])
    q = decoder.restrict_effort(r)
    a = canonical_fiber_values(SignedValues(block_rotation.T @ x, np.ones(x.size, dtype=bool)),
                               decoder.layout.d_ptr, rotations)
    cov = canonical_fiber_values(SignedValues(block_rotation.T @ q, np.ones(q.size, dtype=bool)),
                                 decoder.layout.d_ptr, rotations, covector=True)
    np.testing.assert_allclose(a.values, x, atol=8e-16)
    np.testing.assert_allclose(cov.values, q, atol=8e-16)
    rebuilt = PhysicalDecoder(decoder.matrix, decoder.operator_sha256, decoder.layout, new, decoder.protected)
    np.testing.assert_allclose(rebuilt.components(r, a.values).value, decoder.components(r, x).value, atol=2e-15)
    raw_invalid = SignedValues([1., np.nan], [True, False])
    mixed = canonical_fiber_values(raw_invalid, np.array([0, 2]), [np.array([[1., 1.], [1., -1.]])])
    assert not mixed.valid.any()


def test_invalid_rank_and_wrong_original_operator_fail_closed():
    decoder, _ = fixture()
    lift = decoder.lift.tolil(copy=True)
    lift[:, 1] = lift[:, 0]
    with pytest.raises(ValueError, match="rank"):
        PhysicalDecoder(decoder.matrix, decoder.operator_sha256, decoder.layout, lift, decoder.protected)
    with pytest.raises(ValueError, match="exact original"):
        PhysicalDecoder(decoder.matrix, "a" * 64, decoder.layout, decoder.lift, decoder.protected)
