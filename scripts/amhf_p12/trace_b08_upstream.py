"""Locate repeat drift before B08's first residual-encoder owner reduction."""

from contextlib import ExitStack
from functools import partial
from unittest.mock import patch

import torch

from scripts.amhf_p12.trace_b08_repeat import ROWS, cpu_copy, digest
from vkm_world.representations.world0 import structured_pse


def fingerprint(tensor):
    return dict(shape=list(tensor.shape), strides=list(tensor.stride()), dtype=str(tensor.dtype),
                sha256=digest(cpu_copy(tensor)))


class UpstreamTrace:
    def __init__(self):
        self.stages = {}

    def record(self, name, source, output, replay=None):
        if name in self.stages:
            raise RuntimeError(f"Upstream diagnostic stage {name} repeated unexpectedly")
        self.stages[name] = (source, output, replay)

    def wrap(self, name, function, *, replay=False):
        def measured(source):
            result = function(source)
            self.record(name, source, result, partial(function, source) if replay else None)
            return result
        return measured

    def receipts(self, *, replay):
        results = {}
        for name, (source, output, run) in self.stages.items():
            item = dict(input=fingerprint(source), output=fingerprint(output))
            if replay and run is not None:
                item["replay_output"] = fingerprint(run())
                item["replay_bitwise_equal"] = item["output"] == item["replay_output"]
            results[name] = item
        return results


def compare_stages(first, second):
    if list(first) != list(second):
        raise RuntimeError("Two upstream traces took different routes")
    return {
        name: dict(input_equal=first[name]["input"] == second[name]["input"],
                   output_equal=first[name]["output"] == second[name]["output"])
        for name in first
    }


def partition_coverage(partition_inverses, width):
    owners = torch.cat([rows.detach().reshape(-1).cpu() for rows, _ in partition_inverses])
    valid = (owners >= 0) & (owners < width)
    counts = torch.bincount(owners[valid], minlength=width)
    return dict(columns=width, writes=int(owners.numel()), unwritten=int((counts == 0).sum()),
                repeated=int((counts > 1).sum()), invalid=int((~valid).sum()))


def trace_forward(model, carrier, packed, *, fast_graph, replay):
    trace = UpstreamTrace()
    spmm = structured_pse._graph_spmm
    pooled_rows = structured_pse.pooled_rows
    sparse_actions = {id(getattr(carrier, name)): name for name in
                      ("action", "overlap_dual", "overlap_action", "overlap_basis")}
    basis_calls = 0

    def sparse_action(matrix, source):
        nonlocal basis_calls
        operation = sparse_actions.get(id(matrix))
        if operation is None:
            return spmm(matrix, source)
        if operation == "overlap_basis":
            basis_calls += 1
            operation = "overlap_decode" if basis_calls == 1 else "overlap_align"
        return trace.wrap("csr." + operation, partial(spmm, matrix), replay=True)(source)

    def pool(values, owner, mask, count):
        # The default overlap branch pools its aligned output before residual encoding.
        if not fast_graph and "csr.overlap_align" in trace.stages and "overlap_pool" not in trace.stages:
            return trace.wrap("overlap_pool", lambda x: pooled_rows(x, owner, mask, count))(values)
        return pooled_rows(values, owner, mask, count)

    def encode(source):
        # Four features arrive in the exact order used by _coordinates.
        names = ("effort", "block_action", "slot", "partition")
        for label, feature in zip(names, source.unbind(dim=-1), strict=True):
            trace.record("residual_input." + label, feature, feature)
        return original_encoder(source)

    with ExitStack() as stack:
        stack.enter_context(patch.object(structured_pse, "_graph_spmm", new=sparse_action))
        stack.enter_context(patch.object(structured_pse, "pooled_rows", new=pool))
        for name in ("partition_solve", "pooled_overlap"):
            method = getattr(carrier, name)
            stack.enter_context(patch.object(carrier, name, new=trace.wrap(name, method, replay=name == "partition_solve")))
        for name in ("overlap_encoder", "overlap_decoder"):
            module = getattr(model, name)
            stack.enter_context(patch.object(module, "forward", new=trace.wrap(name, module.forward)))
        original_encoder = model.residual_encoder.forward
        stack.enter_context(patch.object(model.residual_encoder, "forward", new=encode))
        for index, (label, layer) in enumerate(zip(("linear_in", "silu", "linear_out"), model.residual_encoder,
                                                  strict=True)):
            stage = f"residual_encoder.{index}.{label}"
            stack.enter_context(patch.object(layer, "forward", new=trace.wrap(stage, layer.forward, replay=True)))
        fine, coarse = model(carrier, packed, separate_overlap=True, fast_graph=fast_graph)
    trace.record("unwhitened.fine", fine, fine)
    trace.record("unwhitened.coarse", coarse, coarse)
    return trace.receipts(replay=replay)


@torch.no_grad()
def diagnose_upstream(batch, model):
    if batch.scope["carrier"] != "B08" or batch.n != 32:
        raise ValueError("This diagnostic requires the frozen 32-task B08 development carrier")
    if not model.schema.residual_conditioned or model.odd_gated or not model.full_domain:
        raise ValueError("This diagnostic requires the signed, full-domain frozen incumbent")
    model.eval()
    carrier, packed, *_ = batch.prepare(model, torch.tensor(ROWS))
    routes = {}
    for route, fast_graph in (("fast", True), ("default", False)):
        first = trace_forward(model, carrier, packed, fast_graph=fast_graph, replay=True)
        second = trace_forward(model, carrier, packed, fast_graph=fast_graph, replay=False)
        comparisons = compare_stages(first, second)
        routes[route] = dict(first=first, second=second, comparisons=comparisons,
                             first_changed_output=next((name for name, row in comparisons.items()
                                                        if not row["output_equal"]), None))
    return dict(rows_zero_based=list(ROWS), partition_write_coverage=partition_coverage(
                    carrier.partition_inverses, packed.effort.shape[1]), routes=routes)
