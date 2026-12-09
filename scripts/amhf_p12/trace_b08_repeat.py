"""Read-only repeatability diagnostic for one frozen B08 development microbatch."""

from hashlib import sha256
from pathlib import Path
import traceback
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode


ROWS = (24, 25)
REDUCERS = {
    "aten.index_add_.default",
    "aten.index_add.default",
    "aten.scatter_add_.default",
    "aten.scatter_add.default",
    "aten.scatter_reduce_.two",
    "aten._segment_reduce.default",
    "aten.segment_reduce.default",
}
TRACE_LIMIT_BYTES = 192 * 1024**2  # Each of two traced passes.


def cpu_copy(tensor):
    return tensor.detach().to(device="cpu", copy=True).contiguous()


def digest(tensor):
    raw = tensor.reshape(-1).view(torch.uint8).numpy()
    return sha256(raw).hexdigest()


def describe(left, right, *, physical_rows=False):
    left, right = cpu_copy(left), cpu_copy(right)
    a, b = digest(left), digest(right)
    if left.shape != right.shape or left.dtype != right.dtype:
        raise ValueError("Repeated tensor changed shape or dtype")
    delta = (left.double() - right.double()).abs()
    finite = bool(delta.isfinite().all())
    result = dict(shape=list(left.shape), dtype=str(left.dtype), sha256=[a, b],
                  bitwise_equal=a == b, max_abs=float(delta.max()) if finite and delta.numel() else None)
    if physical_rows:
        result["row_max_abs"] = [
            float(row.max()) if row.numel() and bool(row.isfinite().all()) else None for row in delta
        ]
    return result


class ReductionTrace(TorchDispatchMode):
    """Keep ordered byte snapshots around many-to-one ops within a memory bound."""

    def __init__(self):
        self.events = []
        self.bytes = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        options = kwargs or {}
        name = str(func)
        if name not in REDUCERS:
            return func(*args, **options)
        tensors = {str(i): value for i, value in enumerate(args) if isinstance(value, torch.Tensor)}
        tensors.update({key: value for key, value in options.items() if isinstance(value, torch.Tensor)})
        size = sum(tensor.numel() * tensor.element_size() for tensor in tensors.values())
        # These ops preserve the destination's shape. Segment reduction can grow it,
        # so check its actual output size before taking the result snapshot.
        keep_inputs = size + self.bytes <= TRACE_LIMIT_BYTES
        inputs = {key: value.detach().clone() for key, value in tensors.items()} if keep_inputs else None
        result = func(*args, **options)
        total = size + result.numel() * result.element_size()
        stored = keep_inputs and total + self.bytes <= TRACE_LIMIT_BYTES
        if stored:
            self.bytes += total
        frame = next((frame for frame in reversed(traceback.extract_stack(limit=16)[:-1])
                      if Path(frame.filename).name in ("structured_pse.py", "bsms.py")), None)
        site = f"{Path(frame.filename).name}:{frame.lineno}:{frame.name}" if frame else None
        self.events.append(dict(op=name, site=site, shape=list(result.shape), dtype=str(result.dtype),
                                inputs=inputs if stored else None,
                                output=result.detach().clone() if stored else None))
        return result


def compare_reductions(first, second):
    if len(first.events) != len(second.events):
        return dict(sequence_matches=False, event_counts=[len(first.events), len(second.events)])
    rows = []
    first_changed = None
    isolated_changes = []
    for index, (left, right) in enumerate(zip(first.events, second.events, strict=True)):
        signature = tuple(left[key] for key in ("op", "site", "shape", "dtype"))
        if signature != tuple(right[key] for key in ("op", "site", "shape", "dtype")):
            return dict(sequence_matches=False, mismatched_event=index)
        row = dict(zip(("op", "site", "shape", "dtype"), signature, strict=True))
        if left["output"] is None or right["output"] is None:
            row["snapshots"] = "MEMORY_BOUND"
        else:
            row["output"] = describe(left["output"], right["output"])
            row["inputs"] = {key: describe(value, right["inputs"][key])
                             for key, value in left["inputs"].items()}
            if not row["output"]["bitwise_equal"]:
                if first_changed is None:
                    first_changed = index
                if all(value["bitwise_equal"] for value in row["inputs"].values()):
                    isolated_changes.append(index)
        rows.append(row)
    return dict(sequence_matches=True, first_changed_output=first_changed, fixed_input_changed_outputs=isolated_changes,
                snapshots_bytes=[first.bytes, second.bytes], events=rows)


def prepared_tensors(prepared):
    _, packed, target, rhs, base, residual, _ = prepared
    return dict(target=target, rhs=rhs, base=base, residual=residual, effort=packed.effort,
                temporal=packed.temporal, amplitude=packed.residual_amplitude,
                **{f"field_{i}": field for i, field in enumerate(packed.fields)})


def maps_difference(first, second, *, physical_rows=False):
    if first.keys() != second.keys():
        raise ValueError("Repeated diagnostic changed tensor names")
    return {key: describe(first[key], second[key], physical_rows=physical_rows) for key in first}


def mode_tensors(modes, prefix):
    return {f"{prefix}_{name}": tensor for name, tensor in zip(("fine", "coarse"), modes, strict=True)}


def traced_proposal(batch, model, carrier, packed, physics):
    trace = ReductionTrace()
    original = model._coordinates
    values = []
    neural = []

    def capture(*args, **kwargs):
        output = original(*args, **kwargs)
        values.append(output)
        return output

    hook = model.register_forward_hook(lambda _model, _inputs, output: neural.append(output))
    try:
        with patch.object(model, "_coordinates", new=capture), trace:
            corrected = batch._decoded_modes(model, carrier, packed, physics)
    finally:
        hook.remove()
    both, = values
    pos, neg = zip(*(mode.chunk(2) for mode in both), strict=True)
    odd = tuple((positive - negative) * .5 for positive, negative in zip(pos, neg, strict=True))
    return trace, dict(**mode_tensors(pos, "positive"), **mode_tensors(neg, "negative"),
                       **mode_tensors(odd, "odd_coordinates"),
                       **mode_tensors(neural[0], "unwhitened"), **mode_tensors(corrected, "corrected"))


def fixed_metrics(batch, model, ids, prepared, modes):
    with patch.object(batch, "prepare", return_value=prepared), patch.object(batch, "_decoded_modes", return_value=modes):
        return batch.selection_rows(model, ids)


@torch.no_grad()
def diagnose_repeat(batch, model):
    if batch.scope["carrier"] != "B08" or batch.n != 32:
        raise ValueError("This diagnostic requires the frozen 32-task B08 development carrier")
    if not model.schema.residual_conditioned or model.odd_gated or not model.full_domain:
        raise ValueError("This diagnostic requires the signed, full-domain frozen incumbent")
    model.eval()
    ids = torch.tensor(ROWS)
    prepared = batch.prepare(model, ids)
    carrier, packed, _, _, _, _, physics = prepared
    initial = {key: cpu_copy(value) for key, value in prepared_tensors(prepared).items()}
    first = batch._decoded_modes(model, carrier, packed, physics)
    # Snapshot before the next proposal to expose storage reuse or mutation.
    first_snapshot = tuple(mode.detach().clone() for mode in first)
    second = batch._decoded_modes(model, carrier, packed, physics)
    ambient = maps_difference(mode_tensors(first_snapshot, "corrected"),
                              mode_tensors(second, "corrected"), physical_rows=True)
    metric_first = fixed_metrics(batch, model, ids, prepared, first_snapshot)
    metric_second = fixed_metrics(batch, model, ids, prepared, first_snapshot)
    evaluated_modes = fixed_metrics(batch, model, ids, prepared, second)
    initial_after = maps_difference(initial, prepared_tensors(prepared))
    repacked = batch.prepare(model, ids)
    input_repeat = maps_difference(initial, prepared_tensors(repacked), physical_rows=True)
    trace_a, tapped_a = traced_proposal(batch, model, carrier, packed, physics)
    trace_b, tapped_b = traced_proposal(batch, model, carrier, packed, physics)
    return dict(rows_zero_based=list(ROWS), precision=batch.execution_policy,
                prepared_tensor_mutation=initial_after,
                prepared_tensor_repacking=input_repeat, fixed_prepared_proposals=ambient,
                fixed_proposal_metric_repeat=maps_difference(metric_first, metric_second, physical_rows=True),
                metrics_by_proposal_repeat=maps_difference(metric_first, evaluated_modes, physical_rows=True),
                raw_residual_by_proposal=[metric_first["raw_residual"].tolist(),
                                          evaluated_modes["raw_residual"].tolist()],
                signed_proposal_trace=maps_difference(tapped_a, tapped_b, physical_rows=True),
                graph_reduction_trace=compare_reductions(trace_a, trace_b))
