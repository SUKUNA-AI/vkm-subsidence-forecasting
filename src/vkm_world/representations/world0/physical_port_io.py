"""Portable readback of a complete signed packet with its sparse physical map."""
from __future__ import annotations

from dataclasses import asdict
import json

import numpy as np
from scipy import sparse

from .physical_ports import (
    FIELD_UNITS, PackedPhysicalPorts, PortBoundary, PortField, PortIncidence, SignedPortPacket,
)


def write_signed_packet(path, packet):
    """Write FP64 authority, masks and original incidence metadata to a new file."""
    ports = packet.ports
    trace = ports.trace
    metadata = dict(
        schema=packet.schema, carrier_id=ports.carrier_id, map_id=ports.map_id,
        dt_s=packet.dt_s, incidences=[asdict(item) for item in ports.incidences],
        custom_labels={key: item.row_labels for key, item in packet.fields.items()
                       if item.row_labels is not None},
    )
    fields = {}
    for key, item in packet.fields.items():
        fields[f"{key}_values"] = item.values
        fields[f"{key}_valid"] = item.valid
        if item.offsets is not None:
            fields[f"{key}_offsets"] = item.offsets
    with open(path, "xb") as stream:
        np.savez_compressed(
            stream, metadata_json=json.dumps(metadata, allow_nan=False),
            trace_data=trace.data, trace_indices=trace.indices, trace_indptr=trace.indptr,
            trace_shape=np.asarray(trace.shape, dtype=np.int64), offsets=ports.offsets, **fields,
        )


def read_signed_packet(path):
    """Revalidate the physical map identity and every field on readback."""
    with np.load(path, allow_pickle=False) as arrays:
        metadata = json.loads(str(arrays["metadata_json"]))
        if metadata["schema"] != SignedPortPacket.schema:
            raise ValueError("Unsupported signed port packet schema")
        shape = tuple(arrays["trace_shape"])
        if arrays["trace_data"].dtype != np.dtype("float64") or arrays["offsets"].dtype != np.dtype("int64"):
            raise ValueError("Signed port packet lost FP64 values or int64 offsets")
        trace = sparse.csr_matrix((arrays["trace_data"], arrays["trace_indices"], arrays["trace_indptr"]),
                                  shape=shape)
        trace.check_format(full_check=True)
        ports = PackedPhysicalPorts(
            trace, arrays["offsets"],
            [PortIncidence(**{**row, "boundary": PortBoundary(row["boundary"])})
             for row in metadata["incidences"]],
            carrier_id=metadata["carrier_id"],
        )
        if metadata["map_id"] != ports.map_id:
            raise ValueError("Stored signed port map differs from its declared identity")
        fields = {}
        for key, unit in FIELD_UNITS.items():
            axes = {}
            if key in metadata["custom_labels"]:
                axes = dict(offsets=arrays[f"{key}_offsets"], row_labels=metadata["custom_labels"][key])
            data = arrays[f"{key}_values"]
            if data.dtype != np.dtype("float64"):
                raise ValueError("Signed port packet lost FP64 field values")
            fields[key] = PortField(data, arrays[f"{key}_valid"], unit, **axes)
        return SignedPortPacket(ports, fields, metadata["dt_s"])
