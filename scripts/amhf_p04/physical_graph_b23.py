"""Bind physical B20 substructures to the exact constrained B23 operator."""

import argparse
import itertools
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz,save_npz

from replay_physical_contributions import checked,pin,read,write


def require(condition,reason):
    if not condition:
        raise ValueError(reason)


def run(args):
    args.out.mkdir(exist_ok=False)
    closure=read(args.step)
    found=read(checked(closure['ownership']))
    native=read(args.binding)
    matrix_ref=native['outputs']['A_NATIVE_CSR']
    matrix=load_npz(checked(matrix_ref)).tocsr()
    model_ref=next(row for row in read(args.p03_ownership)['verified'] if row['name']=='base TET connectivity and material-related arrays')
    with np.load(checked(model_ref),allow_pickle=False) as g:
        xyz,vertices,law,creep=(g[key] for key in ('xyz','cells','layer','creep_cell_mask'))
    with np.load(checked(found['ownership']),allow_pickle=False) as capsule:
        raw_i=capsule['raw_0']
        inner=capsule['free_0']
    with np.load(checked(native['outputs']['ALGB_VECTORS']),allow_pickle=False) as fields:
        free_raw,independent_nonlin=fields['free_raw'],fields['interface_free']
    require(len(inner)==closure['eliminated_physical_bubbles'] and len(np.unique(inner))==len(inner)
            and np.array_equal(free_raw[inner],raw_i) and not np.intersect1d(inner,independent_nonlin).size,
            'Interior overlaps a nonlinear port or lost its raw/free identity')
    n=len(free_raw)
    kept=np.setdiff1d(np.arange(n),inner)
    room=matrix[inner,:][:,kept].tocsr()
    room.eliminate_zeros()
    owner_to_component={int(key):i for i,key in enumerate(inner)}
    blocks=[]
    assigned=[]
    old_port_count=0
    for component,row in enumerate(found['owned_prisms']):
        node=row['prism_0']
        local=np.array([owner_to_component[key] for key in row['eliminated_free']],dtype=int)
        assigned.extend(local.tolist())
        ports=kept[np.unique(room[local,:].indices)]
        old_port_count+=len(ports)
        corners=xyz[vertices[node]]
        require(corners.shape==(6,3), 'Expected original six-node WEDGE supports')
        blocks.append(dict(prism_0=node,physical_wedge_vertex_ids_0=vertices[node].tolist(),
                           parent_centroid_m=corners.mean(axis=0).tolist(),coords_role='physical parent prism centroid',
                           material_card_index_0=int(law[node]),has_hereditary_storage=bool(creep[node]),
                           interior_raw=row['eliminated_raw'],interior_free=row['eliminated_free'],
                           original_layout_trace_raw=row['trace_raw'],retained_coupling_ports_free=ports.tolist(),
                           retained_coupling_ports_raw=free_raw[ports].tolist(),basis_independent=True))
    require(sorted(assigned)==list(range(len(inner))), 'Incomplete non-overlapping physical ownership')
    shared={}
    for i, block in enumerate(blocks):
        for p in block['retained_coupling_ports_free']:
            shared.setdefault(p,[]).append(i)
    edges={}
    for coordinate, participants in sorted(shared.items()):
        for i,j in itertools.combinations(participants,2):
            edges.setdefault((i,j),[]).append(coordinate)
    # Verify both directions of the exact native physical coupling before
    # serializing it. An adjoint probe alone would be a tautology otherwise.
    reverse=matrix[kept,:][:,inner].tocsc()
    delta=(room.T-reverse).tocoo()
    diag=np.sqrt(matrix.diagonal())
    scaled_asym=np.max(np.abs(delta.data)/diag[kept[delta.row]]/diag[inner[delta.col]],initial=0.)
    require(scaled_asym<=1e-13,'Exact opaque-root and physical interior couplings are not transpose-compatible')
    rng=np.random.default_rng(20261204)
    vals=[]
    for _ in range(3):
        du=rng.normal(size=len(kept))/diag[kept]
        v=rng.normal(size=len(inner))/diag[inner]
        left=float(v@(room@du)); right=float(du@(reverse@v))
        e=abs(left-right)/max(abs(left),abs(right),1.)
        require(e<=1e-12,'Physical old/inside virtual work is inconsistent')
        vals.append(e)
    save_npz(args.out/'B23_OWNED_INTERIOR_FROM_OPAQUE.npz',room)
    save_npz(args.out/'B23_OPAQUE_FROM_OWNED_INTERIOR.npz',reverse)
    np.savez_compressed(args.out/'B23_GRAPH_PARTITION.npz',interior=inner,retained=kept,retained_port=np.array(sorted(shared)),
                        source_raw=free_raw,model_shape=np.asarray(matrix.shape))
    result=dict(status='PASS_SCOPED_B23_PHYSICAL_KERNEL_GRAPH_WITH_OPAQUE_EXTERIOR',
                task='D05',scope='actual preorigin B23 B20-prism interiors only; all remaining old support retained exactly',
                source_date_clock_s=native['clock_s'],source_step_dt_s=native['dt_s'],
                native_operator=matrix_ref,operator_identity=native['full_operator_sha256'],
                physical_graph_source=closure['ownership'],physical_geometry_source=model_ref,
                n_physical_microkernels=len(blocks),n_physical_interiors=len(inner),n_opaque_exterior=len(kept),
                n_shared_exterior_ports=len(shared),n_port_incidences=old_port_count,
                n_prism_pairs_with_shared_coupling=len(edges),max_normalized_cross_asymmetry=float(scaled_asym),
                virtual_work_relative_max=max(vals),actual_native_ssm_parity=pin(args.step),
                graphs=dict(blocks=blocks,edges=[dict(source=i,target=j,shared_free=ports) for (i,j),ports in sorted(edges.items())]),
                outputs=[pin(path) for path in sorted(args.out.glob('*.npz'))],
                remaining_old_internal_ownership='HOLD non-overlapping attribution for old whole-mine K/S/F and all local constitutive/active contact terms not complete',
                structural_assumption='no invented physical ownership for retained opaque operator; existing local nonlinear interface and cohort laws are distinct',
                latent_alignment='not exercised by this route; no learned cross-basis claims',
                geometry_changed=False,whole_mine_port_qualification=False,field_forecast=False)
    print(write(args.out/'D05_B23_PHYSICAL_GRAPH.json',result))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('step','binding','p03-ownership','out'):
        cli.add_argument(f'--{key}',type=Path,required=True)
    run(cli.parse_args())
