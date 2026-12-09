from types import SimpleNamespace

import torch

from scripts.amhf_p12.trace_b08_repeat import ReductionTrace, compare_reductions, describe, diagnose_repeat


def trace_sum(values):
    trace = ReductionTrace()
    with trace:
        result = torch.zeros(2)
        result.index_add_(0, torch.tensor([0, 0, 1]), torch.tensor(values))
    return trace, result


def test_reducer_detects_output_change_at_fixed_inputs_and_snapshots_before_mutation():
    first, live_output = trace_sum([1., 2., 3.])
    second, _ = trace_sum([1., 2., 3.])
    live_output.fill_(10)
    repeated = compare_reductions(first, second)
    assert repeated["first_changed_output"] is None
    assert repeated["events"][0]["op"] == "aten.index_add_.default"
    assert repeated["events"][0]["inputs"]["0"]["bitwise_equal"]
    second.events[0]["output"][0] += 1
    changed = compare_reductions(first, second)
    assert changed["first_changed_output"] == 0
    assert changed["fixed_input_changed_outputs"] == [0]


def test_reducer_distinguishes_changed_source_and_changed_reduction_output():
    first, _ = trace_sum([1., 2., 3.])
    second, _ = trace_sum([1., 2., 4.])
    changed = compare_reductions(first, second)
    assert changed["first_changed_output"] == 0
    assert changed["fixed_input_changed_outputs"] == []


def test_tensor_repeat_reports_bits_and_case_local_numeric_error():
    left = torch.tensor([[0., 1.], [2., 3.]])
    right = torch.tensor([[-0., 1.], [2., 5.]])
    assert not describe(left, right, physical_rows=True)["bitwise_equal"]
    result = describe(left, right, physical_rows=True)
    assert result["row_max_abs"] == [0., 2.]


def test_full_trace_reuses_exact_batch_for_mechanical_repeat():
    class Model(torch.nn.Module):
        schema = SimpleNamespace(residual_conditioned=True)
        odd_gated = False
        full_domain = True

        def _coordinates(self, efforts):
            result = torch.zeros_like(efforts)
            result.index_add_(1, torch.tensor([0, 0]), efforts)
            return result, result * .5

        def forward(self, packed):
            signs = torch.cat((packed.effort, -packed.effort))
            return tuple((mode[:2] - mode[2:]).double() * .5 for mode in self._coordinates(signs))

    class TinyBatch:
        scope = {"carrier": "B08"}
        n = 32
        execution_policy = "synthetic-cpu"

        def prepare(self, model, ids):
            assert ids.tolist() == [24, 25]
            value = torch.tensor([[2., 3.], [7., 8.]])
            packed = SimpleNamespace(effort=value, temporal=value, residual_amplitude=value, fields=(value,))
            return None, packed, value, value, value, value, None

        def _decoded_modes(self, model, carrier, packed, physics):
            return model(packed)

        def selection_rows(self, model, ids):
            carrier, packed, _, _, base, _, physics = self.prepare(model, ids)
            fine, coarse = self._decoded_modes(model, carrier, packed, physics)
            return {"raw_residual": torch.linalg.vector_norm(base + fine + coarse, dim=1)}

    receipt = diagnose_repeat(TinyBatch(), Model())
    assert receipt["rows_zero_based"] == [24, 25]
    assert receipt["fixed_proposal_metric_repeat"]["raw_residual"]["bitwise_equal"]
    assert receipt["signed_proposal_trace"]["odd_coordinates_fine"]["shape"] == [2, 2]
    assert receipt["graph_reduction_trace"]["events"][0]["shape"] == [4, 2]
