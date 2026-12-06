import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
scipy = pytest.importorskip("scipy")


def _read_script(name):
    root = Path(__file__).resolve().parents[2] / "scripts/amhf_p11"
    spec = importlib.util.spec_from_file_location(name, root / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(name)
    return module


def test_training_plan_separates_entire_operator_families_and_reassessment():
    training = _read_script("train_residual_pse")
    first = training.register("full")
    second = training.register("full", independent_round=1)
    keys, seats = set(), set()
    sizes = {}
    for role, operators in first["sources"].items():
        sizes[role] = sum(len(source["samples"]) for source in operators)
        for source in operators:
            assert source["carrier"] not in keys
            assert not seats.intersection(source["samples"])
            keys.add(source["carrier"])
            seats.update(source["samples"])
    assert sizes == {"train": 4096, "dev": 768, "independent": 768}
    for role in ("train", "dev"):
        assert first["sources"][role] == second["sources"][role]
    assert all(not seats.intersection(operator["samples"]) for operator in second["sources"]["independent"])


def test_pcg_accepts_already_solved_rows_without_counting_a_false_iteration():
    training = _read_script("train_residual_pse")
    matrix = torch.tensor([[2., .4], [.4, 3.]], dtype=torch.float64)
    direct = torch.tensor([[2., 3.], [1., -3.]], dtype=torch.float64)
    rhs = direct @ matrix
    initial = torch.stack([direct[0], torch.zeros(2,dtype=torch.float64)])
    result, steps = training.fixed_pcg(matrix,rhs,initial,1./matrix.diagonal(),12,1.e-12)
    torch.testing.assert_close(result,direct,atol=1.e-12,rtol=0.)
    assert steps.tolist() == [0,2]


def test_exact_xyz_node_locator_excludes_nonunit_and_incomplete_rows():
    from scipy import sparse

    source = _read_script("train_native_teachers")
    rows = np.array([3,4,5,0,1,2,6,6])
    columns = np.array([0,1,2,3,4,5,6,7])
    trace = sparse.csc_matrix((np.array([1.,1.,1.,1.,.5,1.,1.,-.2]),(rows,columns)),shape=(9,8))
    vertices, mapped = source.real_nodes(trace,np.arange(7),np.ones(7))
    assert vertices.tolist() == [1]
    assert mapped.tolist() == [[0,1,2]]
