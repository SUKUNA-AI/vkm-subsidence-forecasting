import numpy as np
import pytest
from scipy import sparse

from vkm_world.representations.world0.pse_full_domain import NativeMaterialContext, build_full_domain


def _carriers():
    n = 48
    a = sparse.diags((-np.ones(n - 1), np.full(n, 4.), -np.ones(n - 1)), (-1, 0, 1), format="csr")
    protected = sparse.eye(n, 1, format="csr")
    addresses = 3 * np.arange(n) + 1
    opts = dict(protected=protected, partition_size=6)
    return a, addresses, opts, build_full_domain(a, addresses, **opts)


def test_context_masks_active_absent_and_unknown_in_original_native_order():
    a, addresses, opts, legacy = _carriers()
    order, ptr = legacy.permuted_rows, legacy.binding.decoder.layout.d_ptr
    active = np.zeros(len(order), dtype=bool)
    active[order[0]] = active[order[ptr[2]]] = True
    known = np.ones_like(active)
    known[order[ptr[2] + 1]] = False
    shear = np.full(len(order), 100.e6)
    shear[order[ptr[1]]] = 200.e6
    shear[order[ptr[3]]] = np.nan
    rate = np.full(len(order), np.nan)
    rate[active] = 2.e-8
    context = NativeMaterialContext(active, known, shear, rate)
    carrier = build_full_domain(a, addresses, material_context=context, **opts)
    original_q = np.arange(len(order), dtype=float) * -0.02
    original_q[order[0]] = 0.
    original_q[~active] = np.nan
    frame = carrier.frame(np.zeros_like(original_q), original_q, dt_s=600)
    fields = frame.physical.rows
    for key in ("local_Q", "memory_trace"):
        np.testing.assert_array_equal(fields[key].source.valid, active[order])
        np.testing.assert_array_equal(frame.structural_absent[key], (known & ~active)[order])
        np.testing.assert_array_equal(fields[key].source.values, original_q[order])
    assert fields["local_Q"].source.valid[0] and fields["local_Q"].source.values[0] == 0.
    assert fields["shear_modulus"].source.values[0] == 100.e6
    assert not fields["shear_modulus"].source.valid[1]
    assert not fields["shear_modulus"].source.valid[3]
    assert fields["maxwell_rate"].source.values[0] == 2.e-8
    assert frame.structural_absent["maxwell_rate"][1]
    assert not (fields["maxwell_rate"].source.valid[2] or frame.structural_absent["maxwell_rate"][2])
    np.testing.assert_array_equal(carrier.binding.graph.row_masks["has_history"][:4], [True, False, True, False])
    unavailable = carrier.frame(np.zeros_like(original_q), None)
    assert not unavailable.physical.rows["local_Q"].source.valid.any()
    assert unavailable.structural_absent["local_Q"].sum() == np.count_nonzero(known & ~active)
    assert legacy.frame(np.zeros_like(original_q), np.ones_like(original_q)).physical.rows["local_Q"].source.valid.all()


def test_context_rejects_nonphysical_scalar_and_conflicting_history():
    a, raw, opts, _ = _carriers()
    active = np.zeros(len(raw), dtype=bool)
    known = ~active
    unknown = np.full(len(raw), np.nan)
    with pytest.raises(ValueError, match="active native history"):
        NativeMaterialContext(active, known, unknown, np.ones(len(raw)))
    with pytest.raises(ValueError, match="positive SI"):
        NativeMaterialContext(active, known, -np.ones(len(raw)), unknown)
    with pytest.raises(ValueError, match="conflicts"):
        context = NativeMaterialContext(active, known, unknown, unknown)
        build_full_domain(a, raw, material_context=context, history_mask=known, **opts)
