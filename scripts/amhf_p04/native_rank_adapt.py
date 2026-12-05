"""One goal-directed local response-rank adaptation on an accepted B23 linear substep."""

import argparse
from pathlib import Path
import time

import numpy as np
from scipy.linalg import solve_triangular
from scipy.sparse import load_npz
from scipy.sparse.linalg import LinearOperator, cg

from b23_bubble_schur import BubbleSchur, require
from replay_physical_contributions import bind, checked, pin, read, write


NATIVE_RESIDUAL = 1e-10
GOAL_BUDGET_M = 1e-8
SVD_RELATIVE_ROUNDING = 1e-12


def physical_responses(solver):
    n = len(solver.exterior)
    terms = []
    checks = []
    for inner, scale, factor in solver.ii:
        cross = solver.cross[:,inner].tocsr()
        cross.eliminate_zeros()
        ports = np.unique(cross.nonzero()[0])
        if not len(ports):
            continue
        B = cross[ports,:].toarray()
        lower, lower_flag = factor
        W = solve_triangular(lower,scale[:,None]*B.T,lower=lower_flag,check_finite=False)
        _, sigma, v = np.linalg.svd(W,full_matrices=False)
        R = sigma[:,None]*v
        model = R.T@R
        exact = W.T@W
        error = float(np.linalg.norm(model-exact)/max(np.linalg.norm(exact),np.finfo(float).tiny))
        require(error<=SVD_RELATIVE_ROUNDING,'Physical port response Gram did not survive SVD')
        terms.append((ports,R,sigma))
        checks.append(error)
    return terms,max(checks)


def solve_rank(solver, terms, chosen, rhs):
    x_i=solver.solve_interior(rhs[solver.internal])
    ui=rhs[solver.exterior]-solver.cross@x_i

    def apply(x):
        y = solver.old @ x
        for (port,modes,_),use in zip(terms,chosen,strict=True):
            w=modes[use,:]
            y[port]-=w.T@(w@x[port])
        return y

    op=LinearOperator(solver.old.shape,matvec=apply,dtype=float)
    iterations=0

    def count(_):
        nonlocal iterations
        iterations+=1

    start=time.perf_counter()
    u,code=cg(op,ui,M=solver.preconditioner,rtol=1.e-12,atol=0.,maxiter=160,callback=count)
    x=np.empty_like(rhs)
    x[solver.exterior]=u
    x[solver.internal]=solver.solve_interior(rhs[solver.internal]-solver.cross.T@u)
    return x, code, iterations, time.perf_counter()-start


def all_goal_adjoint(factor, A, goals):
    basis=[]
    worst=0.
    refinements=[]
    start=time.perf_counter()
    for goal in goals:
        z=factor['solve'](goal)
        norm=max(np.linalg.norm(goal),np.finfo(float).tiny)
        residual=goal-A.T@z
        defect=float(np.linalg.norm(residual)/norm)
        require(np.isfinite(defect),'Authoritative transpose action returned a nonfinite residual')
        before=defect
        # Use the same admitted factor for one bounded refinement session.
        # Keep the original FP64 criterion on the authoritative transpose.
        for _ in range(3):
            if defect<=1e-8:
                break
            trial=z+factor['solve'](residual)
            new_residual=goal-A.T@trial
            new_defect=float(np.linalg.norm(new_residual)/norm)
            if not np.isfinite(new_defect) or new_defect>=defect:
                break
            defect,residual,z=new_defect,new_residual,trial
        refinements.append(dict(original=before,after=defect))
        basis.append(z)
        worst=max(worst,defect)
    valid=np.isfinite(worst) and worst<=1e-8
    return (np.array(basis) if valid else None), worst, time.perf_counter()-start,refinements


def emphasize_goals(solver, terms, active, estimate, adjoints):
    rank_scores=[]
    for n,((port,W,_),included) in enumerate(zip(terms,active,strict=True)):
        mask=~included
        if np.any(mask):
            actual_port=solver.exterior[port]
            w=W[mask]
            mode=w@estimate[actual_port]
            dual=adjoints[:,actual_port]@w.T
            for i,score in zip(np.flatnonzero(mask),np.max(np.abs(dual)*abs(mode)[None,:],axis=0),strict=True):
                rank_scores.append((float(score),n,int(i)))
    total=sum(item[0] for item in rank_scores)
    left=total
    count=0
    applied=[flag.copy() for flag in active]
    for score,n,i in sorted(rank_scores,key=lambda item:(-item[0],item[1],item[2])):
        if left <= GOAL_BUDGET_M*.5:
            break
        applied[n][i]=True
        left-=score
        count+=1
    return applied,total,left,count


def run(args):
    args.out.mkdir(exist_ok=False)
    args.deadline=time.monotonic()+args.wall
    reg=write(args.out/'PROGRAM.json',dict(scope='one actual B23 preorigin global-tangent linear RHS and certified physical local interiors',
               preregistered=dict(initial_top_modes_per_prism=1,enrich_by_goal_priority_once_if_adjoint_qualified=True,
                                  goal_budget_m=GOAL_BUDGET_M,linear_original_relative_residual=NATIVE_RESIDUAL,
                                  independent_final_choice='exact scoped Schur or authoritative direct factor'),
               no_native_state_transition=True, no_training_or_field_evaluation=True, replay_source=pin(__file__)))
    bound,entry=bind(args)
    reference=read(args.binding)
    factors=bound.factor(reference['dt_s'])
    matrix=factors['A']
    accepted=load_npz(checked(reference['outputs']['A_NATIVE_CSR']))
    require((matrix != accepted).nnz==0,'Native operator differs from D01 factor binding')
    from scipy.sparse import vstack
    with np.load(checked(reference['outputs']['ALGB_VECTORS']),allow_pickle=False) as vectors:
        rhs,x_ref,physical=vectors['rhs'],vectors['x_ref'],vectors['goals_free'].T
    profile=load_npz(args.goal).tocsr()
    from scipy.sparse import csr_matrix
    goals=vstack((csr_matrix(physical),profile),format='csr').toarray()
    graph=read(args.graph)
    with np.load(checked(next(ref for ref in graph['outputs'] if ref['path'].endswith('GRAPH_PARTITION.npz'))),allow_pickle=False) as part:
        inside=part['interior']
    internal_lookup={int(i):n for n,i in enumerate(inside)}
    groups=[np.array([internal_lookup[j] for j in block['interior_free']]) for block in graph['graphs']['blocks']]
    import importlib
    sys_path=args.archive/'b22_b25_mixed_ready'
    import sys
    sys.path.insert(0,str(sys_path))
    provider=importlib.import_module('mixed_native')
    recipe=read(checked(entry['interval_program']))['operator']['accepted_rock_recipe']
    b20=provider.engine.load_post_context(bound.store,recipe['retained_rock_recipe'])
    old=bound.engine.reopen_factor(b20,3944700,args.archive/'b20_research_ready/B20_cut_retained_01/SUCCESSOR_3944700_FACTORS')
    start=time.perf_counter()
    exact=BubbleSchur(matrix,inside,old['solve'],rtol=1e-12,groups=groups)
    terms,gram=physical_responses(exact)
    setup=time.perf_counter()-start
    adjoint,defect,adjoint_seconds,adjoint_trials=all_goal_adjoint(factors,matrix,goals)
    candidates=[]

    def metrics(x,pcg_status,iterations,seconds,active,stage):
        residual=matrix@x-rhs
        true=goals@(x-x_ref)
        predicted=None if adjoint is None else adjoint@residual
        loss=float(np.linalg.norm(residual)/max(np.linalg.norm(rhs),1.))
        observation=max(abs(true[2:]),default=0.)
        goal_error=float(np.max(abs(true)))
        value=dict(stage=stage,rank_modes=int(sum(np.count_nonzero(k) for k in active)),rank_by_prism=[int(np.count_nonzero(k)) for k in active],
                   pcg_status=int(pcg_status),iterations=iterations,seconds=seconds,original_relative_residual=loss,
                   max_protected_goal_error_m=float(np.max(abs(true[:2]))),max_PL12_goal_error_m=float(observation),
                   max_linear_DWR_mismatch_m=None if predicted is None else float(np.max(abs(true-predicted))),
                   admissible=bool(pcg_status==0 and loss<=NATIVE_RESIDUAL and goal_error<=GOAL_BUDGET_M))
        candidates.append(value)
        return value

    chosen=[np.arange(len(sigma))<1 for _,_,sigma in terms]
    a,pcg,it,seconds=solve_rank(exact,terms,chosen,rhs)
    first=metrics(a,pcg,it,seconds,chosen,'one coherent response mode per prism')
    updated,initial,tail,count=(chosen,None,None,0) if adjoint is None else emphasize_goals(exact,terms,chosen,a,adjoint)
    if count:
        a,pcg,it,seconds=solve_rank(exact,terms,updated,rhs)
        grown=metrics(a,pcg,it,seconds,updated,'goal-weighted rank enrichment')
    else:
        grown=first
    complete=[np.ones(len(sigma),dtype=bool) for _,_,sigma in terms]
    if grown['admissible']:
        chosen_disposition=('GOAL_ADAPT_RANK_NUMERICALLY_ELIGIBLE_FOR_THIS_LINEAR_RHS' if adjoint is not None
                            else 'UNENRICHED_RANK_NUMERICALLY_ELIGIBLE_FOR_THIS_LINEAR_RHS')
    else:
        x=exact.solve(rhs)
        info=exact.calls[-1]
        final=metrics(x,info['status'],info['iterations'],info['seconds'],complete,'exact native per-prism Schur fallback')
        require(final['admissible'],'Exact scoped reference is no longer equivalent to native assembly')
        chosen_disposition='EXACT_SCOPED_SCHUR_FALLBACK'
    result=dict(task_id='D04',
                status='PASS_SCOPED_NATIVE_LINEAR_GOAL_ADAPTATION' if adjoint is not None else 'SCOPED_PHYSICAL_RANK_CHECK_WITH_ADJOINT_HOLD',
                program=reg,
                original_operator=reference['outputs']['A_NATIVE_CSR'],source_ownership=pin(args.graph),
                modes_by_prism_available=[len(k) for k in complete],full_response_modes=sum(len(k) for k in complete),
                true_eliminated_interior_dofs=len(inside),max_SVD_response_gram_relative_error=gram,
                setup_seconds=setup,adjoint_seconds=adjoint_seconds,max_relative_adjoint_residual=defect,
                adjoint_refinement=adjoint_trials,adjoint_qualification='PASS' if adjoint is not None else 'HOLD_AUTHORITATIVE_TRANSPOSE_RESIDUAL',
                goal_rank_increment=count,initial_omitted_goal_proxy_sum_m=initial,final_omitted_goal_proxy_sum_m=tail,
                proxy_not_a_nonlinear_trajectory_bound=True,checked_after_solve=True,
                attempts=candidates,decision=chosen_disposition,native_state_written=False,no_contact_assimilation=True)
    print(write(args.out/'D04_NATIVE_GOAL_ADAPTATION.json',result),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for flag in ('archive','public','p03','binding','goal','graph','out'):
        cli.add_argument(f'--{flag}',type=Path,required=True)
    cli.add_argument('--wall',type=float,default=1200.)
    run(cli.parse_args())
