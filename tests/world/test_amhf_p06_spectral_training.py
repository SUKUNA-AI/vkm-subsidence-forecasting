"""Regression guards for the opt-in P06 spectral continuation."""

import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest
from scipy import sparse

torch = pytest.importorskip("torch")

_scripts = Path(__file__).resolve().parents[2] / "scripts"
with patch.object(sys, "path", [str(_scripts / "amhf_p05"), str(_scripts / "amhf_p04"), *sys.path]):
    from learned_coarse import FixedCoarseBasis
    from train_fixed_coarse import SpectralSupportBank
from vkm_world.representations.world0.p03_neural import SparseOperatorGraph


def manifest_ref(path, document):
    path.write_text(json.dumps(document), encoding="utf-8")
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def test_prepared_bank_keeps_training_before_origin_and_split_ids_disjoint(tmp_path):
    train = dict(operator="B20_DT_1", source_kind="native", available_from_s=8,
                 support_hash="a", sample_ids=["opaque-train-id"], count=1)
    dev = dict(operator="synthetic_dev", source_kind="manufactured", available_from_s=None,
               support_hash="b", sample_ids=["opaque-dev-id"], count=1)
    manifest = dict(rank=4, origin_clock_s=10, splits={"train": [train], "dev": [dev]},
                    field_observation_payloads_opened=False, native_state_payloads_opened=False)
    path = tmp_path / "manifest.json"
    recipe = {"rank": 4, "origin_clock_s": 10, "spectral_dataset": manifest_ref(path, manifest)}
    assert SpectralSupportBank(recipe, "cpu").manifest["splits"]["train"][0]["operator"] == "B20_DT_1"
    for illicit in (dict(available_from_s=None), dict(available_from_s=10), dict(operator="B24_DT_1")):
        manifest["splits"]["train"] = [{**train, **illicit}]
        recipe["spectral_dataset"] = manifest_ref(path, manifest)
        with pytest.raises(ValueError, match="pre-origin scope"):
            SpectralSupportBank(recipe, "cpu")
    manifest["splits"]["train"] = [train]
    manifest["splits"]["dev"] = [{**dev, "sample_ids": train["sample_ids"]}]
    recipe["spectral_dataset"] = manifest_ref(path, manifest)
    with pytest.raises(ValueError, match="sample IDs"):
        SpectralSupportBank(recipe, "cpu")


def test_spectral_protected_prefix_preserves_anchors_with_same_model_parameters():
    pytest.importorskip("physicsnemo")
    torch.manual_seed(61)
    n = 16
    matrix = sparse.diags((-np.ones(n - 1), 3 * np.ones(n), -np.ones(n - 1)), [-1, 0, 1], format="csr")
    graph = SparseOperatorGraph(matrix, np.zeros((n, 3))).tensors()
    initial = torch.randn(n, 4)
    original = FixedCoarseBasis(width=8).eval()
    continued = FixedCoarseBasis(width=8, protected_prefix=1).eval()
    continued.load_state_dict(original.state_dict(), strict=True)
    with torch.no_grad():
        learned = continued(graph, initial)
        baseline = original(graph, initial)
    torch.testing.assert_close(learned[:, :1], initial[:, :1], rtol=0, atol=0)
    torch.testing.assert_close(learned[:, 1:], baseline[:, 1:], rtol=0, atol=0)
