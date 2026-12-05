import numpy as np
import pytest
from scipy import sparse

from vkm_world.representations.world0.physical_ports import (
    PackedPhysicalPorts,
    PortBoundary,
    PortField,
    PortIncidence,
)


def incidence(side, boundary=PortBoundary.TIED, *, orientation="common", port="p"):
    return PortIncidence(
        port, f"k{side}", "shared", f"basis{side}", orientation, side,
        ("n", "s1"), boundary, normal=(float(side), 0., 0.), tangent=(0., 1., 0.),
        quadrature_m2=(0.5, 2.),
    )


def test_signed_ragged_gather_dual_scatter_and_immutable_masked_fields():
    # The first common column is intentionally repeated in different incidences.
    R = sparse.csr_matrix([[1., 0., 0.], [0., -2., 0.], [0.5, 0., 1.]])
    one = incidence(1, PortBoundary.OPAQUE, port="a")
    two = PortIncidence("b", "k+", "boundary", "native", "axis", 1, ("trace",), PortBoundary.OPAQUE)
    ports = PackedPhysicalPorts(R, [0, 2, 3], [one, two], carrier_id="original")
    u = np.array([4., 5., -2.])
    f = np.array([-1., 2., 3.])
    packet = ports.sample(u, fields={"effort": PortField(f, [True, False, True], "N")})
    np.testing.assert_array_equal(packet.fields["displacement"].values, [4., -10., 0.])
    assert np.isnan(packet.fields["effort"].values[1])
    assert not packet.fields["stress"].valid.any()
    np.testing.assert_array_equal(ports.scatter_dual(f), [0.5, -4., 3.])
    assert f @ ports.gather(u) == ports.scatter_dual(f) @ u
    assert ports.offsets.dtype == np.int64
    with pytest.raises(ValueError):
        packet.fields["displacement"].values[0] = 0.
    with pytest.raises(ValueError, match="quadrature"):
        ports.integrate_traction([1., 1., 1.])
    other = PackedPhysicalPorts(-R, [0, 2, 3], [one, two], carrier_id="original")
    assert ports.map_id != other.map_id


def test_common_force_uses_dual_per_side_and_contact_refuses_a_tie():
    R = np.array([[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 0., -2.], [0., 0., .5, 0.]])
    u = np.array([1., -1., 4., 2.])
    force = np.array([.5, 2.])
    ports = PackedPhysicalPorts(R, [0, 2, 4], [incidence(1), incidence(-1)], carrier_id="operator")
    np.testing.assert_allclose(ports.tied_jump(u, 0, 1), [5., -3.])
    assert ports.pullback_common_effort(force, 0, 1) @ u == force @ ports.tied_jump(u, 0, 1)
    np.testing.assert_allclose(ports.integrate_traction([2., 4., 5., 6.]), [1., 8., 2.5, 12.])
    contact = PackedPhysicalPorts(R, [0, 2, 4], [incidence(1, PortBoundary.CONTACT), incidence(-1, PortBoundary.CONTACT)],
                                  carrier_id="operator")
    with pytest.raises(ValueError, match="boundary law"):
        contact.tied_jump(u, 0, 1)
    np.testing.assert_array_equal(contact.pullback_common_effort(force, 0, 1),
                                  ports.pullback_common_effort(force, 0, 1))
    stale = PackedPhysicalPorts(R, [0, 2, 4], [incidence(1), incidence(-1, orientation="other")],
                                carrier_id="operator")
    with pytest.raises(ValueError, match="oriented"):
        stale.pullback_common_effort(force, 0, 1)


def test_packet_preserves_optional_component_axes_and_rejects_nonphysical_velocity():
    R = sparse.eye(4)
    ports = PackedPhysicalPorts(R, [0, 2, 4], [incidence(1), incidence(-1)], carrier_id="operator")
    strain = PortField.available([2., 3., 4.], "1", offsets=[0, 3, 3], row_labels=("xx", "xy", "yy"))
    packet = ports.sample(np.ones(4), fields={"strain": strain})
    np.testing.assert_array_equal(packet.fields["strain"].offsets, [0, 3, 3])
    with pytest.raises(ValueError, match="positive physical interval"):
        ports.sample(np.ones(4), fields={"velocity": PortField.available(np.ones(4), "m/s")}, dt_s=0.)
    with pytest.raises(ValueError, match="units"):
        ports.sample(np.ones(4), fields={"effort": PortField.available(np.ones(4), "Pa")})


def test_complete_packet_round_trip_keeps_ragged_metadata_and_masks(tmp_path):
    from vkm_world.representations.world0.physical_port_io import read_signed_packet, write_signed_packet

    R = sparse.eye(4)
    ports = PackedPhysicalPorts(R, [0, 2, 4], [incidence(1), incidence(-1)], carrier_id="operator")
    strain = PortField([2., 3., 4.], [True, False, True], "1",
                       offsets=[0, 3, 3], row_labels=("xx", "xy", "yy"))
    packet = ports.sample(np.arange(4), fields={"strain": strain})
    path = tmp_path / "packet.npz"
    write_signed_packet(path, packet)
    result = read_signed_packet(path)
    assert result.map_id == packet.map_id
    assert result.ports.incidences == packet.ports.incidences
    for name in packet.fields:
        np.testing.assert_array_equal(result.fields[name].values, packet.fields[name].values)
        np.testing.assert_array_equal(result.fields[name].valid, packet.fields[name].valid)
    with pytest.raises(FileExistsError):
        write_signed_packet(path, packet)


def test_public_pair_slices_validate_orientation_without_applying_the_map():
    R = sparse.eye(4)
    port = PackedPhysicalPorts(R, [0, 2, 4], [incidence(1), incidence(-1)], carrier_id="operator")
    assert port.aligned_incidence_slices(0, 1) == (slice(0, 2), slice(2, 4))
    with pytest.raises(ValueError, match="oriented"):
        port.aligned_incidence_slices(1, 0)
    with pytest.raises(IndexError):
        port.aligned_incidence_slices(-1, 1)
