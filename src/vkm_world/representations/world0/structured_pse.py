"""PhysicsNeMo graph proposal on signed physical fibers and an original tangent."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations

import numpy as np
import torch
from torch import nn

from .p03_neural import _torch_sparse
from .pse_decoder import finite_vector
from .pse_features import readonly, slots


TRACE_CHANNELS = ("displacement", "increment", "velocity", "effort", "memory_trace")


class PhysicalGraphBinding:
    """Keep the existing typed graph as messaging topology and bind a separate native lift."""

    def __init__(self, graph, decoder, ports, *, effort_scale, coefficient_scale):
        size = len(decoder.layout.kernel_ids)
        if graph.system.shape != (size, size) or ports.trace.shape[1] != decoder.matrix.shape[0]:
            raise ValueError("Graph nodes, physical fibers and original coordinates disagree")
        self.graph = graph
        self.decoder = decoder
        self.ports = ports
        widths = decoder.layout.d_i
        self.coefficient_owners = readonly(np.repeat(np.arange(size), widths), np.int64)
        self.coefficient_slots = readonly(slots(decoder.layout.d_ptr))
        p_count = len(self.coefficient_owners)
        self.effort_scale = readonly(finite_vector(effort_scale, p_count, "Canonical effort scales"))
        self.coefficient_scale = readonly(finite_vector(coefficient_scale, p_count, "Mechanical output scales"))
        if np.any(self.effort_scale <= 0.) or np.any(self.coefficient_scale <= 0.):
            raise ValueError("Use positive fixed scales on every represented coordinate")
        self.port_feature_map = (ports.trace @ decoder.lift).T.tocsr()
        self.port_alignment = self._alignment()
        self._port_tensors = {}

    def _alignment(self):
        """Only explicitly compatible tied/contact incidences create physical pair messages."""
        graph = self.graph
        support = graph.system if graph.message_support is None else graph.message_support
        coo = support.tocoo()
        row, col = coo.row, coo.col
        kind = graph.edge_kinds.get("shared_physical_port")
        edge_ids = {} if kind is None else {
            (int(row[i]), int(col[i])): i
            for i in np.flatnonzero(np.asarray(kind[row, col]).ravel())
        }
        by_port = defaultdict(list)
        kernel = {value: index for index, value in enumerate(self.decoder.layout.kernel_ids)}
        for index, incidence in enumerate(self.ports.incidences):
            if incidence.kernel_id not in kernel:
                raise ValueError("Port ownership does not use this graph's declared kernel scope")
            by_port[incidence.port_id].append(index)
        i_left, i_right, i_edge, tags = [], [], [], []
        seen = set()
        for incidences in by_port.values():
            for first, second in combinations(incidences, 2):
                a, b = self.ports.incidences[first], self.ports.incidences[second]
                src, dst = kernel[a.kernel_id], kernel[b.kernel_id]
                if (src, dst) not in edge_ids and (dst, src) not in edge_ids:
                    continue
                first, second = (first, second) if a.side == 1 else (second, first)
                plus, minus = self.ports.incidences[first], self.ports.incidences[second]
                first_slice = self.ports.incidence_slice(first)
                second_slice = self.ports.incidence_slice(second)
                count = first_slice.stop - first_slice.start
                # This delegates orientation, labels, opposing sides and frame checks
                # to the same B-layer operation that proves the force pullback.
                self.ports.pullback_common_effort(np.zeros(count), first, second)
                left = np.arange(first_slice.start, first_slice.stop)
                right = np.arange(second_slice.start, second_slice.stop)
                oriented = slots(np.array([0, count]))
                boundary = float(plus.boundary.value == "CONTACT")
                for ii, jj, source, target in (
                    (left, right, plus, minus), (right, left, minus, plus),
                ):
                    pair = (kernel[source.kernel_id], kernel[target.kernel_id])
                    if pair not in edge_ids:
                        raise ValueError("Qualified physical edge requires both message directions")
                    i_edge.extend([edge_ids[pair]] * count)
                    i_left.extend(ii)
                    i_right.extend(jj)
                    tags.extend(zip(oriented, np.full(count, boundary), np.full(count, source.side), strict=True))
                    seen.add(pair)
        if seen != set(edge_ids):
            raise ValueError("An asserted physical message edge lacks a qualified common port frame")
        return (readonly(i_left, np.int64), readonly(i_right, np.int64), readonly(i_edge, np.int64),
                readonly(np.asarray(tags, dtype=np.float32).reshape(-1, 3)))

    def port_tensors(self, device, dtype):
        key = (device, dtype)
        if key not in self._port_tensors:
            left, right, edges, metadata = self.port_alignment
            self._port_tensors[key] = (
                _torch_sparse(self.port_feature_map, device=device, dtype=dtype),
                torch.tensor(left, device=device), torch.tensor(right, device=device), torch.tensor(edges, device=device),
                torch.tensor(metadata, device=device, dtype=dtype),
            )
        return self._port_tensors[key]

    def validate(self, features):
        d = self.decoder.layout
        p = features.layout
        if (d.kernel_ids != p.kernel_ids or not np.array_equal(d.d_ptr, p.d_ptr)
                or not np.array_equal(d.m_ptr, p.m_ptr) or features.packet.map_id != self.ports.map_id):
            raise ValueError("PSE data addresses differ from the bound original carrier")


def mean_by_owner(values, owner, active, groups):
    weight = active.reshape(-1, 1).to(values.dtype)
    sum_by_owner = values.new_zeros((groups, values.shape[1])).index_add_(0, owner, values * weight)
    counts = weight.new_zeros((groups, 1)).index_add_(0, owner, weight)
    return sum_by_owner / counts.clamp_min(1.)


def mlp(inputs, width, outputs):
    return nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, outputs))


class PhysicsStructuredEncoder(nn.Module):
    """Encode variable-width fields, run MeshGraphNet/BiStride, decode one value per native basis column."""

    def __init__(self, feature_specs, *, row_mask_names=(), edge_kind_names=(), coarse_levels=2, width=16,
                 processor_size=1):
        super().__init__()
        from physicsnemo.models.meshgraphnet.bsms_mgn import BiStrideMeshGraphNet

        self.specs = tuple(feature_specs)
        self.row_mask_names = tuple(row_mask_names)
        self.edge_kind_names = tuple(edge_kind_names)
        self.coarse_levels = coarse_levels
        self.field_encoders = nn.ModuleList(mlp(3, width, width) for _ in self.specs)
        self.kernel_encoder = mlp(width * len(self.specs) + 5 + len(self.row_mask_names), width, width)
        self.port_edge_encoder = mlp(5 * len(TRACE_CHANNELS) + 3, width, width)
        self.network = BiStrideMeshGraphNet(
            input_dim_nodes=width, input_dim_edges=4 + len(self.edge_kind_names) + width, output_dim=width,
            processor_size=processor_size, num_mesh_levels=coarse_levels, num_layers_bistride=1,
            hidden_dim_processor=width, hidden_dim_node_encoder=width,
            hidden_dim_edge_encoder=width, hidden_dim_node_decoder=width,
        )
        n_mechanical = sum(spec.carrier == "mechanical" for spec in self.specs)
        self.coordinate_decoder = mlp(width + 3 + 2 * len(TRACE_CHANNELS) + 2 * n_mechanical, width, 1)

    def forward(self, binding, features, residual, *, global_seed=None):
        binding.validate(features)
        if self.specs != features.specs:
            raise ValueError("PSE field specifications and fixed physics scales differ")
        parameter = next(self.parameters())
        device, dtype = parameter.device, parameter.dtype
        tensor = lambda value: torch.tensor(np.asarray(value), device=device, dtype=dtype)
        decoder = binding.decoder
        r = finite_vector(residual, decoder.matrix.shape[0], "Original residual")
        if not np.any(r):
            return parameter.new_zeros(decoder.lift.shape[1])
        view = binding.graph.tensors(device, dtype)
        if (len(view.mesh_ids) != self.coarse_levels or view.row_mask_names != self.row_mask_names
                or view.edge_kind_names != self.edge_kind_names):
            raise ValueError("PSE topology schema differs from the verified graph")
        shape = len(binding.decoder.layout.kernel_ids)
        model_rows = {}
        latents = []
        for spec, encode in zip(self.specs, self.field_encoders, strict=True):
            rows = features.rows[spec.name]
            local = tensor(rows.model_inputs())
            valid = local[:, 1] > 0.
            owner = torch.tensor(rows.owners, device=device)
            latents.append(mean_by_owner(encode(local), owner, valid, shape))
            model_rows[spec.name] = local
        kernels = self.kernel_encoder(torch.cat((view.static_features, *latents), dim=1))
        trace_map, left, right, edge_id, ports = binding.port_tensors(device, dtype)
        channels = [model_rows[name] for name in TRACE_CHANNELS]
        aligned = []
        for source in channels:
            a, b = source[left, :2], source[right, :2]
            jump = (a[:, :1] - b[:, :1]) * a[:, 1:] * b[:, 1:]
            aligned.extend((a, b, jump))
        pair = torch.cat((*aligned, ports), dim=1)
        known = torch.stack([((source[left, 1] + source[right, 1]) > 0) for source in channels]).any(dim=0)
        edge_latents = mean_by_owner(self.port_edge_encoder(pair), edge_id, known, view.edges.shape[1])
        message = self.network(kernels, torch.cat((view.edge_features, edge_latents), dim=1),
                               view.graph, view.mesh_edges, view.mesh_ids)
        owner = torch.tensor(binding.coefficient_owners, device=device)
        physical_r = decoder.restrict_effort(r) / binding.effort_scale
        seed_r = np.zeros_like(physical_r) if global_seed is None else (
            decoder.restrict_effort(decoder.matrix @ global_seed) / binding.effort_scale
        )
        # Numerical component features use the same canonical support. The
        # authoritative effort pullback remains the separate B-layer operation.
        projected = [torch.sparse.mm(trace_map, array[:, :2]) for array in channels]
        local_fields = [model_rows[spec.name][:, :2] for spec in self.specs if spec.carrier == "mechanical"]
        rows = torch.cat((message[owner], tensor(physical_r[:, None]), tensor(seed_r[:, None]),
                          tensor(binding.coefficient_slots[:, None]), *local_fields, *projected), dim=1)
        return self.coordinate_decoder(rows).flatten() * tensor(binding.coefficient_scale)

    @torch.no_grad()
    def propose(self, binding, features, residual, *, operator_sha256, global_action=None):
        if operator_sha256 != binding.decoder.operator_sha256:
            raise ValueError("PSE proposal would use a stale or mismatched original operator")
        binding.validate(features)
        r = finite_vector(residual, binding.decoder.matrix.shape[0], "Original residual")
        seed = None
        if global_action is not None:
            if global_action.operator_sha256 != operator_sha256:
                raise ValueError("Global action spans a different original correction operator")
            if np.any(r):
                seed = finite_vector(global_action(r.copy(), operator_sha256=operator_sha256),
                                     len(r), "Array from the whole-operator global action")
        learned = self(binding, features, r, global_seed=seed).detach().cpu().double().numpy()
        return binding.decoder.components(r, learned, global_seed=seed)
