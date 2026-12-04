"""B24 scoped exact mechanical condensation and work-conjugate physical traces."""
from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import sys
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import hstack, load_npz, save_npz
from scipy.sparse.linalg import LinearOperator, cg

from replay_physical_contributions import bind, checked, pin, read, sparse_metrics, write


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


class ExactInteriorSchur:
    """Eliminate a small audited interior, keeping the inherited old global solve as a preconditioner."""

    def __init__(self, full, old, size, tolerance):
        self.split = size
        self.full = full
        self.old = old
        self.tolerance = tolerance
        self.old_matrix = full[:size, :size].tocsc()
        require((self.old_matrix != old['A']).nnz == 0, 'Inherited cached step operator changed')
        self.cross = full[:size, size:].tocsc()
        self.ports = np.unique(self.cross.nonzero()[0])
        reverse = full[size:, :size].tocsc()
        asymmetry = self.cross.T - reverse
        require(np.max(np.abs(asymmetry.data), initial=0.) <= 1e-13, 'Augmented rock cross block is asymmetric')
        self.reverse = reverse
        interior = full[size:, size:].toarray()
        require(np.allclose(interior, interior.T, rtol=0., atol=1e-13), 'Interior block is asymmetric')
        self.minimum_interior_eigenvalue = float(np.linalg.eigvalsh(interior)[0])
        self.interior = cho_factor(interior, lower=True, check_finite=True)
        self.action = LinearOperator(self.old_matrix.shape, matvec=self._action, dtype=float)
        self.preconditioner = LinearOperator(self.old_matrix.shape, matvec=old['solve'], dtype=float)
        self.calls = []

    def _action(self, x):
        return self.old_matrix @ x - self.cross @ cho_solve(self.interior, self.reverse @ x)

    def solve(self, rhs):
        started = time.perf_counter()
        split = self.split
        rhs_old, rhs_tail = rhs[:split], rhs[split:]
        interior_source = cho_solve(self.interior, rhs_tail)
        reduced_rhs = rhs_old - self.cross @ interior_source
        iterations = 0

        def count(_):
            nonlocal iterations
            iterations += 1

        old_solution, status = cg(self.action, reduced_rhs, M=self.preconditioner, rtol=self.tolerance,
                                  atol=0., maxiter=150, callback=count)
        tail = cho_solve(self.interior, rhs_tail - self.reverse @ old_solution)
        recovered = np.r_[old_solution, tail]
        defect = (self.full @ recovered) - rhs
        relative = float(np.linalg.norm(defect) / max(np.linalg.norm(rhs), 1.))
        require(status == 0 and np.isfinite(relative) and relative <= 8 * self.tolerance,
                f'Augmented rock Schur full residual failed: status={status}, relative={relative}')
        self.calls.append({'iterations':iterations,'unreduced_relative_l2':relative,'seconds':time.perf_counter()-started})
        return recovered


def front_and_contact(geometry, edges, corrected, integrated, variant, out):
    """Publish old/P2 physical traces and an actual two-sided contact pullback witness."""
    from vkm_world.representations.world0.kernel_alignment import PhysicalAlignment
    from vkm_world.representations.world0.ports import PortKind

    front = sorted(variant['ports'])
    actual = geometry['mesh']
    front_ids = np.unique(np.array(front).ravel())
    raw_width = len(corrected['D'])
    free_width = len(corrected['free'])
    rows = (3 * front_ids[:,None] + np.arange(3)).ravel()
    ext = actual['T'][rows].tocsc()
    from scipy.sparse import csc_matrix
    trace = hstack((ext,csc_matrix((len(rows),raw_width-ext.shape[1]))),format='csr')
    common = (trace.multiply(corrected['D']) @ corrected['P']).tocsr()
    save_npz(out/'B24_FRONT_TRACE_FREE.npz', common)
    front_edge_set={tuple(sorted((int(face[i]),int(face[j])))) for face in front for i,j in ((0,1),(0,2),(1,2))}
    active = {tuple(edge) for edge in edges}
    require(not front_edge_set.intersection(active), 'Active P2 edge can alter the inherited shared trace')
    np.savez_compressed(out/'B24_FRONT_GRAPH.npz',vertices_0=front_ids, xyz_m=actual['X'][front_ids],
                        face_nodes_0=np.array(front), inner_tet_0=np.array([variant['ports'][face][0] for face in front]),
                        outer_tet_offsets=np.r_[0,np.cumsum([len([x for x in geometry['neighbors'][face]
                                                        if x not in variant['ports'][face][:1]]) for face in front])],
                        outer_tet_0=np.array([x for face in front for x in geometry['neighbors'][face]
                                              if x not in variant['ports'][face][:1]]),
                        active_p2_edges_0=np.array(edges), free_raw=corrected['free'], D=corrected['D'])
    rng=np.random.default_rng(20261204)
    u=rng.normal(size=free_width)
    force=rng.normal(size=common.shape[0])
    np.testing.assert_allclose(force @ (common@u),u @ (common.T@force),atol=1e-11,rtol=1e-12)
    b22=next(item for item in integrated if item['tag']=='B22')
    contact=b22['geometry']
    matrices={}
    for side in ('floor','roof'):
        for quantity, group in zip(('values','dx','dy'),contact['ports'][side],strict=True):
            for k,raw in enumerate(group):
                constraint=(raw.multiply(corrected['D'])@corrected['P']).tocsr()
                path=out/f'B22_{side}_{quantity}_{k}_FREE.npz'
                save_npz(path,constraint)
                matrices[f'{side}_{quantity}_{k}']=pin(path)
                if quantity=='values' and k==2:
                    if side=='floor':
                        floor=constraint
                    else:
                        roof=constraint
    index=int(np.unique(floor[:, -len(edges)*3:].nonzero()[0])[0])
    axes={side:[load_npz(Path(matrices[f'{side}_values_{i}']['path'])) for i in range(3)] for side in ('roof','floor')}
    from scipy.sparse import vstack
    raw={side:vstack([axis[index] for axis in axis_values]).tocsr() for side,axis_values in axes.items()}
    dof=np.unique(np.r_[raw['roof'].indices,raw['floor'].indices])
    sample={key:row[:,dof].toarray() for key,row in raw.items()}
    g=contact['base']
    tangent=g['floor_reference_tangents'][index]
    normal=np.cross(*tangent); normal/=np.linalg.norm(normal)
    unit_tangent=tangent[0]/np.linalg.norm(tangent[0])
    pose=PhysicalAlignment.from_oriented_vectors(sample['floor'],sample['roof'],np.eye(len(dof)),np.eye(len(dof)),np.eye(3),
                                               f'B22-paired-quadrature-{index}',normal,unit_tangent,-normal,kind=PortKind.CONTACT)
    local=u[dof]
    oriented_force=rng.normal(size=3)
    jump=pose.jump(local,local)
    lf, rf=pose.pullback(oriented_force)
    work1, work2=float(oriented_force@jump),float(local@lf+local@rf)
    require(abs(work1-work2)<=1e-12*max(abs(work1),abs(work2),1.),'Native floor/roof contact port loses dual work')
    return dict(front_faces=len(front),front_vertices=len(front_ids),front_operator=pin(out/'B24_FRONT_TRACE_FREE.npz'),
                trace_graph=pin(out/'B24_FRONT_GRAPH.npz'), active_tail_dofs=3*len(edges),
                generated_gradient_and_trace_files=matrices, contact_quadrature_count=int(floor.shape[0]),
                contact_owned_by='B22 installed kernel, original law and open roof guard retained',
                contact_rebind=b22['coupling'], dual_work_absolute_error_J=abs(work1-work2),
                work_conjugacy_scope='active B22 quadrature row on the exact B24 L2 constrained trace, no roof/floor tie',
                latent_alignment='not executed in original physical L2 operator',
                global_physical_ownership='retained B19/B20 root opaque; no whole-mine graph admission')


def cold_pre(readback, engine):
    return engine.birth.b14.reopened(readback['projection_receipt'])


def run(args):
    args.out.mkdir(exist_ok=False)
    args.deadline=time.monotonic()+args.wall
    program=write(args.out/'PROGRAM.json',dict(scope='one isolated actual diagnostic positive B24 L2 interval from frozen P03 projection',
                dt_s=3944700, original_guard='advance_late_research.substep', max_wall_s=args.wall,
                schur_rtol=args.tolerance, verification_goal_m=2e-8, future_training=False, fields_saved_as_forecast=False))
    solver, _=bind(args)
    sys.path[:0]=[str(args.archive/'b24_retained_tet_143798'),str(args.archive/'b20_research_ready'),
                str(args.archive/'b21_b24_birth_ready')]
    core=importlib.import_module('coupled_retained_p2')
    provider=importlib.import_module('b24_corrected_provider')
    base=solver.model
    level=2
    root=args.p03/'a1/p0_b24_02'
    readback=read(root/'L2/OWN_LEVEL_RECEIPT.json')
    info=read(root/'P0_B24_PROGRAM.json')['operators'][str(level)]
    frozen_state=cold_pre(readback,solver.engine)
    geometry=core.scoped_geometry()
    variant=core.capsule(geometry,base['D'],level)
    corrected=provider.load_b24_corrected_model(solver.store,base,frozen_state,info)
    integrated=provider.load_b24_installed(base,corrected,solver.cohorts,info)
    ports=front_and_contact(geometry,variant['edges'],corrected,integrated,variant,args.out)
    ports.update(status='PASS_SCOPED_NATIVE_FRONT_AND_CONTACT_PORTS',program=program)
    port_ref=write(args.out/'D05_SCOPED_PORT_WITNESS.json',ports)
    print('D05',port_ref,flush=True)
    dt=solver.engine.DT
    factors={}
    for step in (dt,dt//2):
        refs=readback['factor_bindings'][f'BE_{step}']
        location=checked(refs['MATRIX.mat']).parent
        for ref in refs.values():
            checked(ref)
        factors[step]=solver.engine.reopen_factor(corrected,step,location)
    baseline, baseline_error, baseline_receipt=solver.engine.paired(corrected,integrated,frozen_state,dt,factors.__getitem__,solver.remaining)
    setup=time.perf_counter()
    split=len(base['free'])
    schurs={step:ExactInteriorSchur(value['A'],solver.factor(step),split,args.tolerance) for step,value in factors.items()}
    setup_s=time.perf_counter()-setup
    altered={step:{**factor,'solve':schurs[step].solve} for step,factor in factors.items()}
    result,error,receipt=solver.engine.paired(corrected,integrated,frozen_state,dt,altered.__getitem__,solver.remaining)
    direct_status, direct_desc=solver.engine.adjudicate(baseline_receipt,baseline_error,solver.tally)
    status, desc=solver.engine.adjudicate(receipt,error,solver.tally)
    require(status==direct_status=='PASS',f'Original paired positive-step gate: {status}, {desc}; baseline {direct_status}, {direct_desc}')
    from run_coupled_b24_probe import metrics
    objective=np.abs(metrics(corrected,result,baseline))
    require(np.max(objective) <= 2e-8,'Scoped static condensation perturbed original protected objectives')
    native_diff={key:dict(shape=list(arr.shape),dtype=str(arr.dtype),unchanged=bool(np.array_equal(result[key],arr)),
                      max_abs=float(np.max(np.abs(result[key].astype(float)-arr.astype(float)),initial=0.)))
                 for key,arr in baseline.items()}
    require(set(result)==set(baseline)==set(frozen_state),'Native state fields lost through alternate solve')
    for key in ('D','active_global'):
        require(native_diff[key]['unchanged'],f'Invariant native field changed: {key}')
    require(not np.array_equal(frozen_state['Q'],result['Q']),'Native memory did not evolve')
    final=dict(status='PASS_SCOPED_EXACT_L2_CONDENSED_DIAGNOSTIC',dt_s=dt,program=program,ports=port_ref,
               native_baseline=baseline_receipt,native_candidate=receipt,qualification='two half steps and one full step through original native guards',
               sealed_forecast_or_training_use=False, prior_projected_state=readback['projection_receipt'],
               factor_setup_s=setup_s, old_independent_dofs=split, eliminated_new_p2_dofs=len(corrected['D'])-len(base['D']),
               schur={str(step):{'actual_old_coupling_ports':len(schurs[step].ports),
                                 'minimum_interior_eigenvalue':schurs[step].minimum_interior_eigenvalue,
                                 'elastic_global_calls':schurs[step].calls} for step in factors},
               target_error_m=objective.tolist(), reference_and_candidate_time_pair_m=[baseline_error.tolist(),error.tolist()],
               complete_native_state_comparison=native_diff,changed_physical_model=False,
               full_microkernel_reduction='HOLD until independently admitted ownership for retained root and local laws')
    print('D04',write(args.out/'D04_SCOPED_CONDENSATION_WITNESS.json',final),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for flag in ('archive','public','p03','out'):
        cli.add_argument(f'--{flag}',type=Path,required=True)
    cli.add_argument('--wall',type=float,default=1200.)
    cli.add_argument('--tolerance',type=float,default=2e-11)
    run(cli.parse_args())
