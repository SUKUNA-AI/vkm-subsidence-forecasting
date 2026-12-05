"""Bounded forward-only scale test on the unified 3D tetrahedral physical graph."""

import argparse
import gc
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from pse_batch_train import put, sha, synchronized
from pse_elastic_fixture import make_elastic_case
from vkm_world.representations.world0.p03_neural import _torch_sparse
from vkm_world.representations.world0.pse_schema import load_schema_checkpoint
from vkm_world.representations.world0.structured_pse import ResidentPSECarrier, UnifiedPhysicsPSE


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--axis", required=True, type=int, nargs="+")
    p.add_argument("--backward", action="store_true")
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--checkpoint-sha", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", required=True, choices=("cpu", "cuda"))
    args = p.parse_args()
    if sha(args.checkpoint) != args.checkpoint_sha or any(not 6 <= size <= 26 for size in args.axis):
        raise ValueError("Wrong checkpoint or scale outside this bounded 3D probe")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = UnifiedPhysicsPSE().to(args.device).eval()
    load_schema_checkpoint(model, saved)
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(status="RUNNING", device=args.device, checkpoint=args.checkpoint_sha,
                  scope="separate 3D carriers, fixed model, no parameter updates or selection", cases=[])
    for axis in args.axis:
        if args.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        case = make_elastic_case(dict(carrier=f"p08:scale:{axis}", family="laminated", shape=(axis,) * 3,
                                      contrast=12., seed=728000 + axis))
        resident = ResidentPSECarrier(model.schema, case.binding, case.mechanics, device=args.device)
        frame, r, _ = case.sample(729000 + axis)
        base, r_c = case.mechanics.complement_rhs(r)
        payload = resident.pack([frame], [r_c])
        synchronized(args.device)
        setup = perf_counter() - start
        measurements = []
        with torch.no_grad():
            for repeat in range(6):
                start = perf_counter()
                w = model(resident, payload)
                synchronized(args.device)
                if repeat:
                    measurements.append(perf_counter() - start)
        decoder = case.binding.decoder
        value = decoder.components(r, w[0].cpu().double().numpy())
        relative = np.linalg.norm(r - decoder.matrix @ value.value) / np.linalg.norm(r)
        backward = []
        derivative_norm = None
        if args.backward:
            a, v, z, zt = (_torch_sparse(matrix, device=args.device, dtype=torch.float64) for matrix in (
                decoder.matrix, decoder.lift, decoder.protected, decoder.protected.T.tocsr(),
            ))
            lower = torch.tensor(decoder.lower, device=args.device, dtype=torch.float64)
            reference = torch.tensor(r[:, None], device=args.device, dtype=torch.float64)
            initial = torch.tensor(base[:, None], device=args.device, dtype=torch.float64)
            scale = reference.square().sum()
            for attempt in range(4):
                model.zero_grad(set_to_none=True)
                start = perf_counter()
                learned = torch.sparse.mm(v, model(resident, payload).T.to(torch.float64))
                projected = torch.cholesky_solve(torch.sparse.mm(zt, torch.sparse.mm(a, learned)), lower)
                update = initial + learned - torch.sparse.mm(z, projected)
                defect = reference - torch.sparse.mm(a, update)
                loss = defect.square().sum() / scale
                loss.backward()
                synchronized(args.device)
                if attempt:
                    backward.append(perf_counter() - start)
            derivative_norm = float(torch.linalg.vector_norm(torch.cat([p.grad.flatten() for p in model.parameters()
                                                                       if p.grad is not None])).cpu())
            if not np.isfinite(derivative_norm) or derivative_norm <= 0.:
                raise ValueError("Fixed-model differentiable original mechanical scale check failed")
            native = update.detach().cpu().numpy()[:, 0]
            if np.linalg.norm(native - value.value) / np.linalg.norm(value.value) > 2e-6:
                raise ValueError("FP64 sparse protected lift and original authority disagree")
            del a, v, z, zt, lower, reference, initial, update, learned, projected, defect, loss
        report["cases"].append(dict(axis=axis, mesh_nodes=len(case.vertices), tetrahedral_kernels=len(case.tetra),
                                    original_dofs=len(case.free), typed_edges=resident.view.edges.shape[1],
                                    port_incidences=len(case.binding.ports.incidences),
                                    physical_rows=int(frame.physical.p_ptr[-1]),
                                    memory_rows=int(decoder.layout.m_ptr[-1]), block_nnz=case.mechanics.matrix.nnz,
                                    levels=list(resident.level_sizes), setup_s=setup, warm_forward_s=measurements,
                                    forward_original_loss_backward_s=backward, derivative_norm=derivative_norm,
                                    raw_relative_residual=float(relative), protected_defect=value.protected_defect,
                                    device_peak_reserved=torch.cuda.max_memory_reserved() if args.device == "cuda" else None))
        put(args.out / "C01_SCALE_3D.json", report)
        del case, resident, frame, payload, w, decoder, value
        model.zero_grad(set_to_none=True)
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()
    report["status"] = "SCOPED_PASS"
    put(args.out / "C01_SCALE_3D.json", report)


if __name__ == "__main__":
    main()
