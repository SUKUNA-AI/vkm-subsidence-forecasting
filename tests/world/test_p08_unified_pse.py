from pathlib import Path

import numpy as np
import pytest


pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def structured():
    pytest.importorskip("torch")
    pytest.importorskip("physicsnemo")
    from vkm_world.representations.world0.structured_pse import UnifiedPhysicsPSE

    return UnifiedPhysicsPSE()


def physical_case(monkeypatch, source=1):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts/amhf_p08"))
    from pse_elastic_fixture import make_elastic_case

    return make_elastic_case(dict(carrier=f"test-3d-{source}", family="skew", shape=(2, 2, 2),
                                  contrast=11., seed=200812 + source))


def test_schema_strict_model_checkpoint_and_physical_masks(structured, monkeypatch):
    from vkm_world.representations.world0.pse_schema import load_schema_checkpoint

    fixture = physical_case(monkeypatch)
    frame, _, _ = fixture.sample(72)
    current = frame.physical
    assert current.rows["displacement"].source.valid.all()
    assert not current.rows["damage"].source.valid.any()
    assert frame.structural_absent["damage"].all()
    assert not frame.structural_absent["displacement"].any()
    artifact = dict(schema=structured.schema.manifest(), signature=structured.signature, model=structured.state_dict())
    load_schema_checkpoint(structured, artifact)
    artifact["schema"]["fields"][0], artifact["schema"]["fields"][1] = (
        artifact["schema"]["fields"][1], artifact["schema"]["fields"][0],
    )
    with pytest.raises(ValueError, match="order"):
        load_schema_checkpoint(structured, artifact)
    artifact["schema"] = structured.schema.manifest()
    artifact["schema"]["fields"][0]["field"]["unit"] = "mm"
    with pytest.raises(ValueError, match="units"):
        load_schema_checkpoint(structured, artifact)
    artifact["schema"] = structured.schema.manifest()
    artifact["signature"] = dict(structured.signature, width=8)
    with pytest.raises(ValueError, match="architecture"):
        load_schema_checkpoint(structured, artifact)
    fields = {spec.name: current.rows[spec.name].source for spec in current.specs if spec.carrier != "port"}
    with pytest.raises(ValueError, match="available value"):
        structured.schema.frame(current.layout, current.packet, fields,
                                structural_absent={"displacement": np.ones(current.packet.offsets[-1], dtype=bool)})


def test_real_3d_signed_block_action_and_resident_packing(structured, monkeypatch):
    import torch

    from vkm_world.representations.world0.structured_pse import ResidentPSECarrier

    fixture = physical_case(monkeypatch)
    decoder = fixture.binding.decoder
    matrix = decoder.matrix
    blocks = fixture.mechanics
    assert fixture.tetra.shape[1] == 4 and len(fixture.tetra) == 48
    assert np.linalg.eigvalsh(matrix.toarray())[0] > 0.
    assert blocks.matrix.nnz > len(decoder.layout.kernel_ids)
    p = decoder.layout.d_ptr
    rich = np.flatnonzero(np.diff(p) >= 3)
    assert len(rich) > 0
    i = rich[0]
    v = np.zeros(len(blocks.diagonal))
    v[p[i]:p[i] + 3] = [1., -1., 0.]
    assert v[p[i]:p[i + 1]].sum() == 0.
    assert np.linalg.norm(blocks.matrix @ v) > 0.
    np.testing.assert_allclose(blocks.matrix @ v, decoder.lift.T @ (matrix @ (decoder.lift @ v)), rtol=2e-15)
    frame, rhs, target = fixture.sample(177)
    np.testing.assert_allclose(matrix @ target, rhs)
    raw_u = np.zeros(3 * len(fixture.vertices))
    raw_u[fixture.free] = target
    strains = np.einsum("ijk,ik->ij", fixture.B, raw_u[fixture.tet_dofs])
    elements = fixture.vertices[fixture.tetra]
    reference = (elements[:, 1:] - elements[:, :1]).transpose(0, 2, 1)
    volume = np.abs(np.linalg.det(reference)) / 6.
    integrated = np.einsum("i,ij,ijk,ik->", volume, strains, fixture.C, strains)
    np.testing.assert_allclose(integrated, target @ rhs, rtol=2e-14)
    base, remaining = blocks.complement_rhs(rhs)
    assert np.linalg.norm(decoder.protected.T @ remaining) / np.linalg.norm(rhs) < 1e-14
    resident = ResidentPSECarrier(structured.schema, fixture.binding, blocks, device="cpu")
    one = resident.pack([frame], [remaining])
    two = resident.pack([frame, frame], [remaining, remaining])
    single = structured(resident, one)
    batch = structured(resident, two)
    torch.testing.assert_close(batch[0], single[0], atol=1e-6, rtol=2e-5)
    torch.testing.assert_close(batch[0], batch[1], atol=1e-6, rtol=2e-5)
    structured.zero_grad(set_to_none=True)
    batch.square().mean().backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max() > 0
               for p in structured.decode.parameters())
    pxe = structured.propose(resident, frame, rhs, operator_sha256=decoder.operator_sha256)
    assert pxe.protected_defect < 1e-12
    zero = structured.propose(resident, frame, np.zeros_like(rhs), operator_sha256=decoder.operator_sha256)
    np.testing.assert_array_equal(zero.value, 0.)
    with pytest.raises(ValueError, match="Original operator"):
        structured.propose(resident, frame, rhs, operator_sha256="0" * 64)


def test_same_geometry_with_opposite_signed_memory_produces_different_raw_output(structured, monkeypatch):
    from vkm_world.representations.world0.step_context import StepContext
    from vkm_world.representations.world0.structured_pse import ResidentPSECarrier

    fixture = physical_case(monkeypatch, source=8)
    decoder = fixture.binding.decoder
    n = decoder.matrix.shape[0]
    rng = np.random.default_rng(576)
    u = rng.normal(size=n) * 0.001
    q = rng.normal(size=n) * 0.001
    rhs = decoder.matrix @ rng.normal(size=n) * 0.001
    frames = []
    for sign in (1., -1.):
        context = StepContext("FULL", 0, 100, decoder.operator_sha256, decoder.operator_sha256, 0,
                              {"U": u, "Q": sign * q, "D": np.ones(n)})
        frames.append(fixture.frame(context, np.zeros(n)))
    resident = ResidentPSECarrier(structured.schema, fixture.binding, fixture.mechanics, device="cpu")
    a, b = [structured.propose(resident, frame, rhs, operator_sha256=decoder.operator_sha256) for frame in frames]
    np.testing.assert_array_equal(frames[0].physical.rows["local_Q"].source.values**2,
                                  frames[1].physical.rows["local_Q"].source.values**2)
    assert np.linalg.norm(a.learned_complement - b.learned_complement) > 1e-8


def test_original_comparator_routes_and_replayable_vectors(structured, monkeypatch, tmp_path):
    from types import SimpleNamespace

    physical_case(monkeypatch)
    from pse_independent import evaluate_group

    source = dict(carrier="test-other-carrier", family="slope", shape=(2, 2, 2), contrast=21., seed=500,
                  samples=[501, 502])
    result = evaluate_group(source, structured.eval(), SimpleNamespace(device="cpu", out=tmp_path), set())
    paths = {"same_ready_direct", "cold_jacobi", "global_only", "pse_local", "pse_old3", "pse_exact_global"}
    assert len(result["samples"]) == 2
    assert set(result["samples"][0]["arms"]) == paths
    for row in result["samples"]:
        candidate = row["arms"]["pse_exact_global"]
        assert candidate["attempts"]["raw"]["route"] == "RAW_REJECTED"
        assert candidate["selected_assessment"]["relative_residual"] <= 1e-10
        assert candidate["route"] in {"WARM_ITERATIVE", "COLD_ITERATIVE", "EXACT_RESIDUAL_SOLVE", "FULL_EXACT_FALLBACK"}
    with np.load(tmp_path / result["raw_shard"], allow_pickle=False) as data:
        assert data["pse_exact_global_raw"].shape == data["rhs"].shape == (2, 54)
        assert np.isfinite(data["pse_exact_global_selected"]).all()
