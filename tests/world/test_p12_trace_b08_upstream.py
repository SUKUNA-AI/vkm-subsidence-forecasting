from types import SimpleNamespace

import torch

from scripts.amhf_p12.trace_b08_upstream import UpstreamTrace, compare_stages, partition_coverage, trace_forward
from vkm_world.representations.world0 import structured_pse


def test_upstream_exact_input_replay_distinguishes_changed_output():
    def evaluated(offset):
        trace = UpstreamTrace()
        trace.wrap("action", lambda x: x + offset, replay=True)(torch.tensor([1., 2.]))
        return trace.receipts(replay=True)

    first, second = evaluated(1.), evaluated(2.)
    assert compare_stages(first, second) == {"action": {"input_equal": True, "output_equal": False}}
    assert first["action"]["replay_bitwise_equal"]


def test_partition_coverage_counts_duplicate_and_unwritten_columns():
    partitions = [(torch.tensor([[0, 0], [2, 4]]), None)]
    assert partition_coverage(partitions, 4) == {
        "columns": 4, "writes": 4, "unwritten": 2, "repeated": 1, "invalid": 1,
    }


def test_upstream_trace_separates_overlap_routes_at_fixed_batch_shape():
    class Carrier:
        action = torch.eye(2).to_sparse()
        overlap_dual = torch.eye(2).to_sparse()
        overlap_action = torch.eye(2).to_sparse()
        overlap_basis = torch.eye(2).to_sparse()

        def partition_solve(self, effort):
            return effort * 2.

        def pooled_overlap(self, encoded):
            return encoded

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.overlap_encoder = torch.nn.Identity()
            self.overlap_decoder = torch.nn.Linear(2, 1)
            self.residual_encoder = torch.nn.Sequential(torch.nn.Linear(4, 2), torch.nn.SiLU(), torch.nn.Linear(2, 2))

        def forward(self, carrier, packed, *, separate_overlap, fast_graph):
            assert separate_overlap
            spmm = structured_pse._graph_spmm
            effort = torch.cat((packed.effort, -packed.effort))
            action = spmm(carrier.action, effort.T).T
            partition = carrier.partition_solve(effort)
            dual = spmm(carrier.overlap_dual, effort.T).T
            coarse = spmm(carrier.overlap_action, dual.T).T
            encoded = self.overlap_encoder(torch.stack((dual, coarse), dim=-1))
            weights = self.overlap_decoder(encoded).squeeze(-1)
            decoded = spmm(carrier.overlap_basis, weights.T).T
            if fast_graph:
                carrier.pooled_overlap(encoded)
            else:
                aligned = spmm(carrier.overlap_basis, encoded.transpose(0, 1).reshape(2, 8))
                aligned = aligned.reshape(2, 4, 2).transpose(0, 1)
                structured_pse.pooled_rows(aligned, torch.arange(2), torch.ones_like(effort, dtype=torch.bool), 2)
            fine = self.residual_encoder(torch.stack((effort, action, torch.ones_like(effort), partition), dim=-1))
            return fine, decoded

    packed = SimpleNamespace(effort=torch.tensor([[1., 2.], [3., 4.]]))
    model, carrier = Model(), Carrier()
    with torch.no_grad():
        fast = trace_forward(model, carrier, packed, fast_graph=True, replay=True)
        default = trace_forward(model, carrier, packed, fast_graph=False, replay=True)
    assert "pooled_overlap" in fast and "csr.overlap_align" not in fast
    assert "overlap_pool" in default and "csr.overlap_align" in default
    assert fast["residual_input.partition"]["input"]["shape"] == [4, 2]
    assert fast["residual_encoder.0.linear_in"]["replay_bitwise_equal"]
    assert fast["residual_encoder.2.linear_out"]["output"] == default["residual_encoder.2.linear_out"]["output"]
