import pytest

torch = pytest.importorskip("torch")

from scripts.amhf_p12.hp_gradient_preflight import audit_vjp


@pytest.mark.parametrize("dtype, expected_defect", [(torch.float32, 2.), (torch.float64, 0.)])
def test_one_graph_localizes_fp32_cotangent_cancellation(dtype, expected_defect):
    parameter = torch.nn.Parameter(torch.zeros((), dtype=dtype))
    auxiliary = torch.nn.Parameter(torch.zeros((), dtype=dtype))
    neural = (parameter.expand(4), auxiliary.expand(1))
    modal = tuple(head.to(torch.float64).clone() for head in neural)
    remainder = torch.tensor([1e8, -1e8, 1., 0.], dtype=torch.float64)
    additional = torch.tensor([1., 1., 0., 0.], dtype=torch.float64)
    terms = {"first": modal[0] @ remainder, "second": modal[0] @ additional + modal[1].sum()}
    names = (("network.scale", parameter), ("decode.weight", auxiliary))
    result = audit_vjp(sum(terms.values()), terms, modal, neural, names, ("scaling", "decode"))
    assert result["modal_closure"]["exactly_equal"]
    assert result["head_replay_repeat"]["exactly_equal"]
    assert result["full_graph_to_head_replay"]["exactly_equal"]
    assert result["parameter_closure"]["absolute"] == pytest.approx(expected_defect)
    assert result["role_diagnostics"]["scaling"]["term_closure_absolute"] == pytest.approx(expected_defect)
    assert result["role_diagnostics"]["decode"]["term_closure_absolute"] == 0.
    assert (result["neural_sum_cast"]["absolute"] > 0.) is (dtype == torch.float32)
    assert parameter.grad is None and auxiliary.grad is None


def test_replay_detects_wrong_reduction_instead_of_accepting_fixed_graph():
    parameter = torch.nn.Parameter(torch.tensor([2., 3.], dtype=torch.float64))
    neural = (parameter[:1] * 2., parameter[1:] * 3.)
    modal = tuple(head.clone() for head in neural)
    terms = {"first": modal[0].square().sum(), "second": modal[1].sum()}
    result = audit_vjp(sum(terms.values()) / 2., terms, modal, neural, (("weight", parameter),), ("main",))
    assert result["modal_closure"]["relative"] > .3
    assert result["term_identity_absolute"] > 1.
    assert result["head_replay_repeat"]["exactly_equal"]


def test_decoder_contraction_matches_an_independent_double_reference():
    hidden = torch.tensor([[2., 1.], [1., -4.], [3., 1.]], dtype=torch.float64)
    layer = torch.nn.Linear(2, 1, bias=False, dtype=torch.float64)
    weight = layer.weight
    fine = layer(hidden).squeeze(-1)
    neural = (fine, weight.flatten()[:1] * 2.)
    modal = tuple(head.clone() for head in neural)
    first = modal[0] @ hidden.new_tensor([1., 0., 1.])
    second = modal[0][1] + modal[1].sum()
    result = audit_vjp(first + second, {"first": first, "second": second}, modal, neural,
                       (("decode.2.weight", weight),), ("decoder",), decoder_input=hidden)
    contraction = result["decoder_contraction"]
    # The extra direct term changes this parameter without entering the
    # fine-head contraction; the diagnostic exposes the discrepancy.
    assert contraction["rows"] == 3
    assert contraction["direct_fp32_vs_fp64"]["absolute"] == 2.
    assert contraction["fp64_contraction_closure_with_fp32_heads"] == 0.
