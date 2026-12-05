"""One cached-transpose repair of the frozen B23 goal-rank test."""

import argparse
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
from scipy.io import loadmat

import native_rank_adapt as rank
from replay_physical_contributions import checked,pin,read,write


LIMIT=1e-8


def bind_adjoint(args):
    import sys
    sys.path.insert(0,str(args.public/'src'))
    from vkm_world.representations.world0.native_factor_batch import NativeFactorBatch
    import inspect

    data=read(args.binding)
    if data['classification']!='SPD_QUALIFIED_ADOPTED_CHOLESKY_SCOPE':
        raise ValueError('D01 qualified Cholesky witness is required')
    factor_pin=data['authoritative_factor_file']
    header=read(checked(data['factors'][str(data['dt_s'])]))
    if not any(row['sha256']==factor_pin['sha256'] for row in header['factors']):
        raise ValueError('The selected Cholesky factor is missing from its native binding')
    mat=loadmat(checked(factor_pin),squeeze_me=True,variable_names=('L','p','d'))
    solver=NativeFactorBatch(mat['L'],mat['p']-1,mat['d'])
    locators=dict(binding=pin(args.binding),transposed_factor=factor_pin,
                  batched_solver=pin(inspect.getsourcefile(NativeFactorBatch)),
                  frozen_rank_adaptation=pin(rank.__file__),adapter=pin(__file__),
                  method='same pinned symmetric Cholesky, cached batched application, sparse exact A.T verification',
                  n_goals=33, fixed_transpose_residual=LIMIT,
                  bounded_defect_corrections=3,other_acceptance_unchanged=True,physical_replay=False)
    return solver,locators


def adjunct(solver, details, _prior, A, goals):
    if goals.shape!=(33,A.shape[0]) or len(A.shape)!=2 or A.shape[0]!=A.shape[1]:
        raise ValueError('Both protected and all 31 PL12 goals are required')
    started=time.perf_counter()
    z=solver.solve(goals.T)
    target=A.T.tocsr()
    before=[]; events=[]
    for i,goal in enumerate(goals):
        scale=float(np.linalg.norm(goal))
        if not np.isfinite(scale) or scale<=0.:
            raise ValueError('Original goal norm must be strictly positive')
        residual=goal-target@z[:,i]
        defect=float(np.linalg.norm(residual)/scale)
        before.append(defect)
        accepted=0
        for _ in range(3):
            if defect<=LIMIT:
                break
            correction=solver.solve(residual)
            change=target@correction
            magnitude=float(change@change)
            if not np.isfinite(magnitude) or magnitude==0.:
                break
            alpha=float((residual@change)/magnitude)
            possible=[(defect,None,residual)]
            for coefficient in (1.,alpha,.5*alpha):
                if not np.isfinite(coefficient):
                    continue
                trial=z[:,i]+coefficient*correction
                current=goal-target@trial
                loss=float(np.linalg.norm(current)/scale)
                if np.isfinite(loss) and loss<possible[0][0]:
                    possible=[(loss,trial,current)]
            reduced,selected,fresh=possible[0]
            if selected is None:
                break
            defect,z[:,i],residual=reduced,selected,fresh
            accepted+=1
        events.append(dict(goal_index=i,goal_role='PROTECTED' if i<2 else 'PL12_SHAPE',
                           original=before[-1],after=defect,accepted_defect_corrections=accepted))
    worst=max(row['after'] for row in events)
    if not np.isfinite(worst):
        raise ValueError('Invalid native transpose residual')
    elapsed=time.perf_counter()-started
    details.update(max_relative_residual=worst,seconds=elapsed,all_33_qualified=bool(worst<=LIMIT),goals=events)
    return (z.T if worst<=LIMIT else None),worst,elapsed,events


def run(args):
    folder=args.out
    if folder.exists():
        raise FileExistsError(folder)
    solver,program=bind_adjoint(args)
    captured={}
    with patch.object(rank,'all_goal_adjoint',lambda *bind:adjunct(solver,captured,*bind)):
        rank.run(args)
    proof=folder/'D04_NATIVE_GOAL_ADAPTATION.json'
    values=read(proof)
    print(write(folder/'D04_EXACT_BATCH_ADJOINT_SUPPLEMENT.json',dict(task_id='D04',
        status='SCOPED_PASS' if captured['all_33_qualified'] else 'HOLD_TRANSPOSE_RESIDUAL', program=program,
        observation=captured,rank_result=pin(proof),rank_decision=values['decision'],
        candidate_rank_attempts=[{k:v for k,v in row.items() if k!='rank_by_prism'} for row in values['attempts']],
        replaced_old_receipt=False,physical_rollout_changed=False)),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for flag in ('archive','public','p03','binding','goal','graph','out'):
        cli.add_argument(f'--{flag}',type=Path,required=True)
    cli.add_argument('--wall',type=float,default=1200.)
    run(cli.parse_args())
