"""Exact B23 partial condensation of proven B20 bubble interiors, with physical readback."""
from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import sys
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import coo_matrix, load_npz, save_npz
from scipy.sparse.linalg import LinearOperator, cg

from replay_physical_contributions import bind, checked, pin, read, sparse_metrics, vector_metrics, write


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def bubble_ownership(args, solver):
    provider = importlib.import_module('mixed_native')
    source = provider.engine.source
    identity = read(Path(solver.entry['interval_program']['path']))['operator']
    recipe = identity['accepted_rock_recipe']
    b20 = read(checked(recipe['retained_rock_recipe']))
    signed = read(checked(b20['signed_delta']))
    layout_ref = source.pin(*source.SEALED['layout'])
    layout = read(checked(layout_ref))
    raw_model = solver.model
    with np.load(checked(signed['basis']),allow_pickle=False) as files:
        raw = files['compact_to_raw']
        d = files['D']
    np.testing.assert_array_equal(raw_model['D'][raw],d)
    free = raw_model['free']
    free_index = {int(key):i for i,key in enumerate(free)}
    nonlinear_ports = set(free[np.asarray(raw_model['interface'],dtype=int)].tolist())
    cut = read(checked(recipe['signed_delta']))
    affected = {row['prism'] for row in cut['cells']}
    owners, rows = {}, []
    for row in layout:
        ids = np.asarray(row['dofs'],dtype=int) - 1
        keys = raw[ids]
        require(np.all(keys[18:] >= source.RAW_OLD), 'B20 bubble is not new relative to B19')
        for key in keys[18:]:
            require(int(key) not in owners, 'Native B20 bubble has repeated physical owner')
            owners[int(key)] = row['cell']
        if not args.all_b20 and row['cell'] not in affected:
            continue
        candidate = [int(key) for key in keys[18:] if int(key) in free_index and int(key) not in nonlinear_ports]
        selected = np.array(candidate,dtype=int)
        position = np.array([free_index[key] for key in selected],dtype=int)
        trace = sorted(set(keys.tolist()).difference(candidate))
        record = dict(prism_0=row['cell'],local_raw_dofs=keys.tolist(),degree_level=row['level'],
                      eliminated_raw=selected.tolist(),eliminated_free=position.tolist(),trace_raw=trace)
        if len(selected):
            rows.append(record)
    require(rows, 'No physically owned free bubble remains in the targeted B22-cut B20 prisms')
    raw_i = np.array(sorted(key for row in rows for key in row['eliminated_raw']),dtype=int)
    free_i = np.array([free_index[key] for key in raw_i],dtype=int)
    require(len(np.unique(raw_i))==len(raw_i), 'A physical bubble was selected twice')
    test = raw_model['P'][:,free_i].tocoo()
    require(test.nnz==len(raw_i) and np.all(test.data==1.) and np.array_equal(test.row,raw_i[test.col]),
            'Eliminated interior is tied into a nonlocal P1 constraint')
    n = len(raw_model['D'])
    compact_lookup = np.full(n, -1, dtype=int)
    compact_lookup[raw] = np.arange(len(raw))
    compact_i = compact_lookup[raw_i]
    require(np.all(compact_i >= 0), 'Owned raw coordinate disappeared from compact scatter')
    verified = {}
    for name in ('K','S'):
        ins = load_npz(checked(signed['forms'][name]['insertion'])).tocsr()[compact_i]
        removed = load_npz(checked(signed['forms'][name]['removal'])).tocsr()[compact_i]
        first = (ins-removed).tocoo()
        selected = coo_matrix((first.data,(first.row,raw[first.col])),shape=(len(raw_i),n)).tocsr()
        late = load_npz(checked(cut['forms'][f'Delta{name}'])).tocsr()[raw_i,:]
        expected = (selected-late).tocsr()
        accepted = raw_model['raw_forms'][name].tocsr()[raw_i]
        diff = expected - accepted
        rel=float(np.linalg.norm(diff.data)/max(np.linalg.norm(accepted.data),1.))
        require(rel<=1e-12,f'B20+B22 raw bubble row mismatch for {name}: {rel}')
        verified[name]=dict(rows=len(raw_i),nnz=int(accepted.nnz),difference_nnz=int(diff.nnz),relative_l2=rel,
                            max_abs=float(np.max(np.abs(diff.data),initial=0.)))
        save_npz(args.out/f'OWNED_RAW_ROWS_{name}.npz',expected)
    with np.load(checked(signed['forms']['F']['vector']),allow_pickle=False) as initial, np.load(checked(cut['forms']['DeltaF']),allow_pickle=False) as late:
        expected=initial['insertion'][compact_i]-initial['removal'][compact_i]-late['DeltaF'][raw_i]
    actual=raw_model['raw_forms']['F'][raw_i]
    np.testing.assert_allclose(expected,actual,rtol=1e-12,atol=1e-12)
    verified['F']=dict(rows=len(raw_i),max_abs=float(np.max(abs(expected-actual),initial=0.)))
    np.savez_compressed(args.out/'B23_OWNED_BUBBLE_INTERIORS.npz',raw_0=raw_i, free_0=free_i, D=raw_model['D'][raw_i], F=expected)
    result=dict(status='PASS_SCOPED_B20_B22_PHYSICALLY_OWNED_BUBBLE_ROWS',sources=dict(layout=layout_ref,b20=recipe['retained_rock_recipe'],
                  b20_delta=b20['signed_delta'],b22_delta=recipe['signed_delta']), verified_rows=verified, owned_prisms=rows,
                n_owned_raw= len(raw_i), physical_admission='exact signed bubble rows only; parent carrier and remaining old blocks stay opaque',
                b20_raw_modes_with_unique_owner=len(owners), inherited_local_nonlinear_ports_kept=True,
                linear_forms=[pin(args.out/f'OWNED_RAW_ROWS_{key}.npz') for key in ('K','S')],
                authority_operators=dict(raw=recipe['raw_KSF'],reduced=recipe['reduced_KSF']),
                ownership=pin(args.out/'B23_OWNED_BUBBLE_INTERIORS.npz'))
    inner_lookup = {int(key): i for i,key in enumerate(free_i)}
    by_prism = [np.array([inner_lookup[key] for key in row['eliminated_free']],dtype=int) for row in rows]
    return provider, recipe, free_i, by_prism, write(args.out/'B23_PHYSICAL_BUBBLE_OWNERSHIP.json',result)


class BubbleSchur:
    def __init__(self, matrix, internal, prior_preconditioner, rtol, groups=None):
        self.full=matrix
        self.internal=np.array(internal,dtype=int)
        self.exterior=np.setdiff1d(np.arange(matrix.shape[0]),self.internal)
        self.prior_preconditioner=prior_preconditioner
        self.rtol=rtol
        self.calls=[]
        blocks = [np.arange(len(internal))] if groups is None else groups
        ownership=np.full(len(internal),-1,dtype=int)
        ii=matrix[self.internal,:][:,self.internal].tocsr()
        self.ii=[]
        eigenvalues=[]
        asymmetries=[]
        for owner, block in enumerate(blocks):
            require(len(block)>0 and np.all(ownership[block]<0), 'Physical interiors repeat or lack a declared owner')
            ownership[block]=owner
            actual=ii[block,:][:,block].toarray()
            require(np.all(actual.diagonal()>0.),'Expected a positive adopted-SPD interior diagonal')
            # K coefficients span decades of physical basis scales. Use a
            # congruence for the local factor check and keep the original A
            # for the final native residual.
            scale=1./np.sqrt(actual.diagonal())
            balanced=scale[:,None]*actual*scale[None,:]
            asymmetry=float(np.max(np.abs(balanced-balanced.T)))
            require(asymmetry<=1e-13,'Balanced material interior block is asymmetric')
            symmetric=.5*(balanced+balanced.T)
            self.ii.append((block,scale,cho_factor(symmetric,lower=True,check_finite=True)))
            eigenvalues.append(float(np.linalg.eigvalsh(symmetric)[0]))
            asymmetries.append(asymmetry)
        coordinates=ii.tocoo()
        cross=coordinates.data[ownership[coordinates.row]!=ownership[coordinates.col]]
        require(np.all(ownership>=0) and np.count_nonzero(cross)==0,'Claimed independent physical interiors are coupled')
        self.smallest_interior_eigenvalue=min(eigenvalues)
        self.largest_bubble_block=max(len(block) for block in blocks)
        self.balanced_asymmetry_max=max(asymmetries)
        self.cross=matrix[self.exterior,:][:,self.internal].tocsc()
        self.old=matrix[self.exterior,:][:,self.exterior].tocsc()
        self.port_indices=self.exterior[np.unique(self.cross.nonzero()[0])]
        self.operator=LinearOperator(self.old.shape,matvec=self.apply,dtype=np.float64)
        self.preconditioner=LinearOperator(self.old.shape,matvec=self.precondition,dtype=np.float64)

    def apply(self,x):
        return self.old@x - self.cross@self.solve_interior(self.cross.T@x)

    def solve_interior(self,rhs):
        solved=np.empty_like(rhs)
        for indices,scale,factor in self.ii:
            solved[indices]=scale*cho_solve(factor,scale*rhs[indices],check_finite=False)
        return solved

    def precondition(self,x):
        rhs=np.zeros(self.full.shape[0])
        rhs[self.exterior]=x
        return self.prior_preconditioner(rhs)[self.exterior]

    def solve(self,rhs):
        start=time.perf_counter()
        local=self.solve_interior(rhs[self.internal])
        reduced_rhs=rhs[self.exterior]-self.cross@local
        iterations=0

        def count(_):
            nonlocal iterations
            iterations+=1

        outer,status=cg(self.operator,reduced_rhs,M=self.preconditioner,rtol=self.rtol,atol=0.,maxiter=160,callback=count)
        inside=self.solve_interior(rhs[self.internal]-self.cross.T@outer)
        result=np.empty_like(rhs)
        result[self.exterior]=outer
        result[self.internal]=inside
        residual=self.full@result-rhs
        loss=float(np.linalg.norm(residual)/max(np.linalg.norm(rhs),1.))
        row=dict(status=int(status),iterations=iterations,seconds=time.perf_counter()-start,relative_l2=loss)
        self.calls.append(row)
        require(status==0 and loss<=1e-10 and np.isfinite(result).all(),f'Schur solve rejected on full native residual: {row}')
        return result


def diagnose(args):
    args.out.mkdir(exist_ok=False)
    args.deadline=time.monotonic()+args.wall
    reg=write(args.out/'PROGRAM.json',dict(scope='one actual native R0-style test; exact local Schur with unchanged far-field action',
              candidate_rel_residual=1e-10, protected_goals_m=1e-8, native_b01_trace_difference_m=1e-7, max_clock_span_s=3524220,
              pcg_control=args.tol, all_b20=args.all_b20, no_calendar_mutation=True, max_wall_s=args.wall,
              replay_code=pin(__file__)))
    solver, _ = bind(args)
    sys.path.insert(0,str(args.a1))
    from native_hook import LinearCandidate, advance_bound, compare_states, matrix_digest
    import native_forward as adopted

    provider,recipe,interior,groups,ownership=bubble_ownership(args,solver)
    print('Owned',len(interior),'bubbles in',len(groups),'physical prisms',flush=True)
    b20=provider.engine.load_post_context(solver.store,recipe['retained_rock_recipe'])
    legacy=args.archive/'b20_research_ready/B20_cut_retained_01/SUCCESSOR_3944700_FACTORS'
    prior=solver.engine.reopen_factor(b20,3944700,legacy)
    b20_refs={n:pin(legacy/n) for n in solver.engine.FACTORS}
    origin=adopted.read(args.p03/'a1/origin_2004_01/ORIGIN_2004_RECEIPT.json')
    fields=solver.engine.birth.b14.reopened(origin['native'])
    begin=origin['clock_s']; dt=3524220
    # Bind factors before both peer routes. Step timings exclude factor reopening.
    for step in (dt,dt//2):
        solver.factor(step)
    before_time=time.perf_counter()
    safe, safe_record, safe_route=advance_bound(adopted,solver,fields,begin,begin+dt,args.out/'AUTHORITATIVE',{})
    full_s=time.perf_counter()-before_time
    solvers={}
    candidates={}
    setup=time.perf_counter()
    for step in (dt,dt//2):
        factor=solver.factor(step)
        rank=BubbleSchur(factor['A'],interior,prior['solve'],args.tol,groups)
        solvers[step]=rank
        candidates[step]=LinearCandidate('P04 exact B20-bubble Schur, B20 factor preconditioner',matrix_digest(factor['A']),rank.solve)
    setup_s=time.perf_counter()-setup
    goal=load_npz(args.goal).tocsr()
    require(goal.shape==(31,len(solver.model['free'])),'Expected frozen exact B23 31-reper goal operator')
    comparisons={}

    def accept(candidate, _record):
        comparisons.update(compare_states(solver.model,safe,candidate))
        displacement=candidate['U']-safe['U']
        memory=candidate['Q']-safe['Q']
        for key in ('raw_displacement_max_abs_m','raw_memory_max_abs_m'):
            if key in comparisons:
                # The hook's initial diagnostic divided raw coefficients by D,
                # producing solver coordinates rather than physical metres.
                comparisons[key.removesuffix('_m')+'_normalized_solver_basis']=comparisons.pop(key)
        z=displacement[solver.model['free']]/solver.model['reduced_D']
        target=np.asarray(goal@z).ravel()
        model_trace=solver.model['raw_mesh'][0]['T']
        comparisons['native_B01_trace_max_abs_m']=float(np.max(np.abs(model_trace@displacement)))
        comparisons['native_B01_memory_coefficient_trace_max_abs']=float(np.max(np.abs(model_trace@memory)))
        comparisons['native_U_coefficient_max_abs']=float(np.max(np.abs(displacement)))
        comparisons['native_Q_coefficient_max_abs']=float(np.max(np.abs(memory)))
        comparisons['goal_PL12_relative_shape_max_abs_m']=float(np.max(np.abs(target)))
        comparisons['goal_PL12_relative_shape_rms_m']=float(np.sqrt(np.mean(target**2)))
        return (max(comparisons['protected_goals_abs_m']+[comparisons['goal_PL12_relative_shape_max_abs_m']])<=1e-8
                and comparisons['native_B01_trace_max_abs_m']<=1e-7)

    started=time.perf_counter()
    result, candidate_record, route=advance_bound(adopted,solver,fields,begin,begin+dt,args.out/'REDUCED',candidates,accept=accept)
    candidate_s=time.perf_counter()-started
    accepted=route['route']=='TRIAL_PASSED' and all(item['kind']=='CANDIDATE_ACCEPTED' for item in route['linear_calls'])
    require(accepted,'Candidate used fallback or was not accepted at all three calls')
    require(len(route['linear_calls'])==3,'Rock reduction did not reach actual full and two half steps')
    require(set(fields)==set(result) and not np.array_equal(result['Q'],fields['Q']), 'Native memory not evolved by production solver')
    for key in ('D','active_global','active_cut_fractions'):
        np.testing.assert_array_equal(result[key],fields[key])
    native=solver.engine.detached(args.out,'B23_SCOPED_R0_SUCCESSOR.npz',result,begin+dt,'P04 B23 one native accepted step / local exact Schur',reg)
    native_fields=solver.engine.birth.b14.reopened(native)
    require(solver.engine.fields_sha(native_fields)==solver.engine.fields_sha(result),'Cold readback changed R0 local trial result')
    print(write(args.out/'D04_D13_SCOPED_NATIVE_R0.json',dict(status='PASS_SCOPED_OWN_B23_NATIVE_R0_STEP',
        scope='actual local exact Schur condensation with retained opaque continuum; not full reduced trajectory',
        program=reg,origin=origin['native'],ownership=ownership,goal_operator=pin(args.goal),
        initial_clock_s=begin,final_clock_s=begin+dt,predecessor_preconditioner=dict(source='qualified earlier B20 rock',factor=b20_refs,dt_s=3944700),
        eliminated_physical_bubbles=len(interior),independent_full_dofs=len(solver.model['free']),
        schur={str(step):dict(port_count=len(item.port_indices),port_free=item.port_indices.tolist(),
                              minimum_scaled_interior_eigenvalue=item.smallest_interior_eigenvalue,
                              largest_scaled_interior_asymmetry=item.balanced_asymmetry_max,
                              independent_prism_blocks=len(item.ii),largest_independent_block=item.largest_bubble_block,solver_calls=item.calls)
               for step,item in solvers.items()},setup_seconds=setup_s,full_paired_seconds=full_s,reduced_paired_seconds=candidate_s,
        direct=safe_record,candidate=candidate_record,direct_route=safe_route,route=route,parity=comparisons,
        native_result=native,cold_readback=True,full_native_fallback='D07 original authoritative direct trial')),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for flag in ('archive','public','p03','a1','goal','out'):
        cli.add_argument(f'--{flag}',type=Path,required=True)
    cli.add_argument('--wall',type=float,default=1200.)
    cli.add_argument('--tol',type=float,default=1e-12)
    cli.add_argument('--all-b20',action='store_true')
    diagnose(cli.parse_args())
