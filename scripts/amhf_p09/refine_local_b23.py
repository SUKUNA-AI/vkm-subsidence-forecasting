"""Run one detached B23 coupled surface-patch projection and guarded native step pair."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import importlib
import json
import math
import os
import subprocess
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.linalg import cholesky
from scipy.sparse import block_diag, coo_matrix, csc_matrix, eye


REPO = Path(__file__).resolve().parents[2]
for module_path in ('src', 'scripts/amhf_p03', 'scripts/amhf_p04'):
    sys.path.insert(0, str(REPO / module_path))

from native_binding import bind_origin, matrix_digest
from vkm_world.representations.world0.checkpoint_generation import commit_generation, resolve_generation
from vkm_world.representations.world0.event_state_io import load_native_fields, save_native_fields, signature
from vkm_world.representations.world0.local_refinement_solver import DirectSPDBorder
from vkm_world.representations.world0.local_tet_refinement import VerticalWedgeEnrichment


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def pin(path):
    path = Path(path).resolve()
    with path.open('rb') as stream:
        return {'path': str(path), 'sha256': hashlib.file_digest(stream, 'sha256').hexdigest(),
                'bytes': path.stat().st_size}


def checked(ref):
    path = Path(ref['path'])
    require(pin(path)['sha256'] == ref['sha256'], f"Source changed: {path.name}")
    return path


def put(path, data):
    with Path(path).open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    return pin(path)


def sparse_block(local, ids, dim):
    n = ids.shape[1]
    return coo_matrix((local.ravel(), (np.repeat(ids, n, axis=1).ravel(), np.tile(ids, (1, n)).ravel())),
                      shape=(dim, dim)).tocsc()


def scale_and_assemble(data, previous, fields, contract):
    old_size = len(fields['D'])
    coarse, tail = data['coarse_raw_dof_0'], data['tail_raw_dof_0']
    require(np.array_equal(tail.ravel(), np.arange(old_size, old_size + tail.size)) and
            len(np.unique(data['parent_prisms_0'])) == len(tail) and np.isin(coarse, previous['free']).all(),
            'Duplicate ownership, unresolved constraint or stale B23 raw layout')
    np.testing.assert_array_equal(fields['D'][coarse], data['coarse_raw_D'])
    require(np.count_nonzero(data['S']) == 0, 'This transfer only qualifies memory-inactive surface owners')
    tail_global = tail.ravel()
    dim = old_size + len(tail_global)
    width = old_size + tail_global.size
    Ks, Ss, Fs = (previous['raw_forms'][k] for k in ('K', 'S', 'F'))
    tail_D = 1.0 / np.sqrt(np.diagonal(data['K'][:, 18:, 18:], axis1=1, axis2=2)).ravel()
    diag = np.r_[fields['D'], tail_D]
    ids = np.column_stack((coarse, tail))
    units = diag[ids]
    scaled_K = data['K'] * units[:, :, None] * units[:, None, :]
    scaled_F = data['F'] * units
    old_owned = sparse_block(scaled_K[:, :18, :18], coarse, old_size)
    whole_owned = sparse_block(scaled_K, ids, width)
    old_owned_f = np.zeros(old_size)
    np.add.at(old_owned_f, coarse.ravel(), scaled_F[:, :18].ravel())
    new_owned_f = np.zeros(width)
    np.add.at(new_owned_f, ids.ravel(), scaled_F.ravel())
    opaque_K, opaque_F = Ks - old_owned, Fs - old_owned_f
    # The source-owned block is subdivided once. Exact nesting makes its old coefficients
    # unchanged. Retain the source old-old entries exactly to avoid subtraction roundoff.
    cross = whole_owned[:old_size, old_size:]
    bottom = whole_owned[old_size:, old_size:]
    zero = csc_matrix((tail_global.size, tail_global.size))
    raw_K = block_diag((Ks, zero), format='csc') + sparse_block(
        scaled_K - np.pad(scaled_K[:, :18, :18], ((0, 0), (0, 3), (0, 3))), ids, dim)
    raw_F = np.r_[Fs, new_owned_f[old_size:]]
    require((raw_K[:old_size,:old_size] != Ks).nnz == 0 and np.array_equal(raw_F[:old_size], Fs),
            'Opaque exterior inherited block or gravity changed')
    local_coarse_roundoff = whole_owned[:old_size, :old_size] - old_owned
    local_coarse_relative = np.linalg.norm(local_coarse_roundoff.data) / np.linalg.norm(old_owned.data)
    require(np.array_equal(new_owned_f[:old_size], old_owned_f) and local_coarse_relative <= 4*np.finfo(float).eps,
            'Nested coarse physical forms differ beyond summing the same physical incidence in a different COO order')
    gen = np.random.default_rng(contract['probe_seed'])
    probes = np.column_stack((gen.standard_normal(old_size), gen.standard_normal(old_size), previous['raw_goals']))
    old_balance = np.linalg.norm((opaque_K@probes+old_owned@probes)-Ks@probes) / np.linalg.norm(Ks@probes)
    inherited = np.pad(probes, ((0, len(tail_D)), (0, 0)))
    full = gen.standard_normal((dim, 2))
    owner_action = whole_owned@full
    assembled = owner_action + np.pad(opaque_K@full[:old_size], ((0, len(tail_D)), (0, 0)))
    full_balance = np.linalg.norm(assembled - raw_K@full)/np.linalg.norm(raw_K@full)
    nested = np.linalg.norm((raw_K @ inherited)[:old_size] - Ks@probes)/np.linalg.norm(Ks@probes)
    asym = raw_K - raw_K.T
    symmetry = np.max(np.abs(asym.data), initial=0.) / np.max(np.abs(raw_K.data))
    require(max(old_balance, full_balance, nested, symmetry) <= contract['operator_rtol'] and cross.nnz > 0
            and np.min(bottom.diagonal()) > 0 and
            np.max(np.abs(opaque_F + old_owned_f - Fs)) <= contract['old_f_atol'],
            'Old+owned/opaque action, Hessian symmetry or inherited force census failed')
    force_duplicate_delta = np.linalg.norm(old_owned_f)/np.linalg.norm(Fs)
    missing_cross = float(np.linalg.norm(cross.data))
    require(force_duplicate_delta > 0 and missing_cross > 0, 'Duplicate-force and uncoupled boundary controls insensitive')
    source = {'K': raw_K, 'S': block_diag((Ss, zero), format='csc'), 'F': raw_F}
    new = {**fields, 'D':diag,'U':np.r_[fields['U'],np.zeros(len(tail_D))],
           'Q':np.r_[fields['Q'],np.zeros(len(tail_D))], 'active_global':np.r_[fields['active_global'],np.ones(len(tail_D))]}
    lift=block_diag((previous['P'],eye(len(tail_D),format='csc')),format='csc')
    free=np.r_[previous['free'],tail_global]
    report=dict(old_owned_action_relative=float(old_balance), new_owned_and_opaque_action_relative=float(full_balance),
                inherited_action_relative=float(nested),scaled_symmetry_relative=float(symmetry),
                raw_K=[old_size,dim],independent_added_dofs=len(tail_D),old_inherited_K_bitwise=True,
                old_F_bitwise=True, owned_coarse_incidence_roundoff_relative=float(local_coarse_relative),
                S_tail_exactly_inactive=True,duplicate_force_control_relative=float(force_duplicate_delta),
                omitted_coupling_control_frobenius=missing_cross)
    return {'pre':source,'P':lift,'free':free},new,report


def owner_patches(data):
    for i, points in enumerate(data['points_m']):
        yield VerticalWedgeEnrichment(points,data['children'][i],data['parent_tets'][i],np.empty((0,3)),
                    data['K'][i], data['S'][i],data['F'][i],data['M'][i],data['volume_m3'][i],
                    data['child_volumes_m3'][i],np.empty(0),False)


def make_observer(old_model, data):
    old = old_model['observer']
    old_n = len(old_model['D'])
    activated = list(owner_patches(data))
    ids = np.column_stack((data['coarse_raw_dof_0'],data['tail_raw_dof_0']))

    def observe(U, mechanics):
        previous = old(U[:old_n], mechanics)
        sigma = [spec.max_tet_strain(U[row]) for spec,row in zip(activated,ids,strict=True)]
        peak = max(*sigma,previous['peak'])
        require(peak <= .05, 'Existing retained material strain gate failed on enriched TET')
        return {**previous,'peak':float(peak),'new_surface_tet_peak_strain':float(max(sigma)),
                'new_surface_tet_per_parent_strain':sigma}

    return observe


def crc_state(out, fields, engine, clock, parent, author):
    layout = {key: list(v.shape) for key,v in fields.items()}
    scope = 'P09_B23_DETACHED_LOCAL_REFINEMENT'
    identity = signature({'program':author,'parent':parent,'clock':clock,'scope':scope,'layout':layout})
    expected=engine.fields_sha(fields)

    def writer(destination, notify):
        save_native_fields(destination,fields,layout=layout,clock_s=clock,identity=identity,scope=scope)

    def validate(destination):
        got=load_native_fields(destination,layout=layout,clock_s=clock,identity=identity,scope=scope)
        require(engine.fields_sha(got)==expected, 'Refined native codec failed complete 116-field readback')
        return {'layout':layout,'clock_s':clock,'identity':identity,'scope':scope,'fields_sha256':expected}

    gen=commit_generation(out,expected_parent=parent,kind='native',write_payload=writer,validate_payload=validate)
    rec=resolve_generation(out)
    require(gen.generation==rec.generation and gen.manifest_sha256==rec.manifest_sha256,'P09 generation pointer mismatch')
    return rec,{'generation':rec.generation,'manifest_sha256':rec.manifest_sha256,'fields':expected,
                'payload':pin(rec.payload),'layout':layout,'clock_s':clock,'identity':identity,'scope':scope}


def cohort_maps(engine, older, raw_size):
    fixed=[]
    for item in older:
        original_size=len(item['force'])

        def evaluate(fields, cohort=item, dim=original_size):
            inherited = {**fields,**{key:fields[key][:dim] for key in ('U','Q','D','active_global')}}
            return engine.birth.observe_installed(cohort,inherited)

        force=np.pad(item['force'],(0,raw_size-original_size))
        fixed.append({**item,'force':force,'evaluate_fields':evaluate})
    return tuple(fixed)


def held_origin(model, injected, installed, engine, out):
    stable=importlib.import_module('compute_b20_cut_stable')
    p=stable.base
    fixed=sum((x['force'] for x in installed),start=np.zeros_like(injected['D']))
    factor_module=importlib.import_module('advance_b02_pre')
    with patch.object(factor_module, 'solve_matrix', single_thread_matlab):
        form=stable.StableHeldForm(model,injected['Q'],out/'K0_DIRECT_FACTORS')
    reduced=p.cut.pack(injected)
    i=model['free']
    reduced.update(U=injected['U'][i], Q=injected['Q'][i])
    np.testing.assert_array_equal(model['expand'](reduced['U']),injected['U'])
    load=np.asarray(model['P'].T@fixed).ravel()
    solved,metrics=stable.stable_equilibration(model,form,reduced,load)
    projected={**injected,**{target:solved[src] for src,target in p.b05.CODEC_FIELDS.items() if src!='Q'}}
    projected['U']=model['expand'](solved['U'])
    old_contact,_,_=p.b19.retained(model['context'],injected,injected['U'][:p.source.RAW_OLD])
    moving,early,forces=p.b19.retained(model['context'],projected,projected['U'][:p.source.RAW_OLD])
    late=[engine.birth.observe_installed(item,projected) for item in installed]
    contacts={**early,**{item['tag']: proof for item,(_,proof) in zip(installed,late,strict=True)}}
    engine.birth.verify_prior_contacts(injected,list(late))
    for fields,_ in late:
        moving.update(fields)
    projected.update(moving)
    pose_work=[]
    motion=(projected['U']-injected['U'])/model['D']
    for tag in contacts:
        f=forces[tag] if tag in forces else next(x['force'] for x in installed if x['tag']==tag)
        n=len(f)
        w=float(f@motion[:n])
        m=injected[tag+'_active_mass_kg']
        prev=injected[tag+'_floor_z_m'] if tag not in old_contact else old_contact[tag+'_floor_z_m']
        curr=projected[tag+'_floor_z_m']
        d=9.80665*float(m@(curr-prev))
        rounding=16*np.finfo(np.float64).eps*max(1.,np.max(np.abs(prev)),np.max(np.abs(curr)))*9.80665*float(m.sum())
        require(abs(w+d)<=max(rounding,1e-7*max(1.,abs(w),abs(d))), 'Zero-time inherited cohort port work mismatch')
        pose_work.append({'tag':tag,'force_work_J':w,'fill_potential_change_J':d,'absolute_roundoff_bound_J':rounding})
    max_tension=float(metrics['mechanics']['tension_Pa'])
    require(max_tension<=1.83e6+1e-3,'Projection changed the original Rankine branch')
    stable_fields=set(injected)-set(moving)-{'U','epsilon','sigma','local_displacement'}
    require(all(injected[k].tobytes()==projected[k].tobytes() for k in stable_fields) and
            (injected['Q'].tobytes()==projected['Q'].tobytes()),'Captured origin corrupted full memory, cohorts or state')
    metrics['ledger']['constant_installed_cohort_virtual_work_J']=metrics['ledger'].pop('actuator_work_J')
    metrics['ledger']['actuator_work_J']=0.
    return projected,{**metrics,'raw_named_fields':len(projected),'exact_inherited_field_names':sorted(stable_fields),
          'old_fill_contacts_checked':list(early),'fixed_contact_count':len(contacts),'actual_cohort_contacts':contacts,
          'fixed_cohort_mass':True,'derived_old_motion_fields':sorted(moving),'cohort_work':pose_work}


def direct_timed_factor(bound, new_model, dt, cfg):
    old=bound.factor(dt)
    engine=bound.engine
    r=engine.physics.RATE*dt
    K,S=(new_model['forms'][k] for k in ('K','S'))
    A=K-r/(1.+r)*S
    n=old['A'].shape[0]
    require((A[:n,:n]!=old['A']).nnz==0,'Timed refinement changed the exact original exterior block')
    bridge=DirectSPDBorder.factor(old['solve'],A[:n,n:].toarray(),A[n:,n:].toarray())
    V=bridge.complete(old['V'],np.zeros((A.shape[0]-n,old['V'].shape[1])))
    J, D = new_model['interface'], new_model['reduced_D']
    H=cholesky(.5*(V[J]+V[J].T),lower=True)
    terms=engine.physics.model_terms(new_model['mesh'],engine.physics.mechanical_data(new_model['mesh']),D,J,H)
    residuals=[]
    def solve(rhs):
        x=bridge.solve(rhs)
        error=float(np.linalg.norm(A@x-rhs)/max(1.,np.linalg.norm(rhs)))
        require(error<=cfg['factor_rtol'],'Bordered Cholesky failed the original full-operator algebraic gate')
        residuals.append(error)
        return x
    probes=np.random.default_rng(cfg['probe_seed']+dt).standard_normal((2,A.shape[0]))
    for v in probes:
        solve(A@v)
    return dict(dt_s=dt,A=A,V=V,H=H,local=terms,raw_local=engine.physics.raw_local(terms,new_model['raw_mesh']),solve=solve),residuals


def single_thread_matlab(out, gpu):
    require(not gpu,'P09 CPU direct preparation only')
    source=importlib.import_module('global_stage21')
    call="addpath('"+out.as_posix().replace("'", "''")+"'); patch_compliance(0)"
    tree=source.ProcessTree()
    try:
        with source.LicenceLock('matlab',label='AMHF P09 detached exact K0').hold(timeout_s=0):
            with (out/'MATLAB.log').open('xb') as log:
                proc=tree.start(['matlab','-singleCompThread','-batch',call],cwd=out, env=os.environ.copy(),
                                stdout=log,stderr=subprocess.STDOUT)
                code=proc.wait(timeout=240)
                require(code==0,f'MATLAB CPU factor error: {code}')
    except subprocess.TimeoutExpired:
        tree.kill()
        raise
    finally:
        tree.close()


def weak_port_ledger(data, model, prior, after, applied, inner=None):
    """Signed consistent nodal force on each owned support from its exterior."""
    field_scatter=np.column_stack((data['coarse_raw_dof_0'],data['tail_raw_dof_0']))
    u,q,du=after['U'][field_scatter],after['Q'][field_scatter],(after['U']-prior['U'])[field_scatter]
    local_force=np.einsum('eij,ej->ei',data['K'],u)-np.einsum('eij,ej->ei',data['S'],q)-data['F']
    scaled_force=np.zeros_like(after['D'])
    np.add.at(scaled_force,field_scatter.ravel(),(local_force*after['D'][field_scatter]).ravel())
    z_move=(after['U']-prior['U'])/after['D']
    fwork=float(math.fsum((local_force*du).ravel()))
    gwork=float(math.fsum(scaled_force*z_move))
    err=abs(gwork-fwork)/max(1.,abs(fwork),abs(gwork))
    raw=model['raw_forms']
    total=raw['K']@(after['U']/after['D'])-raw['S']@(after['Q']/after['D'])-raw['F']-applied
    projected=np.asarray(model['P'].T@total).ravel()
    if inner is not None:
        projected[model['interface']]+=inner
    n=len(after['D']); cols=np.arange(n-local_force[:,18:].size,n)
    tail_force=float(np.linalg.norm(local_force[:,18:]))
    reactions=dict(signed_endpoint_virtual_work_J=fwork,assembled_endpoint_virtual_work_J=gwork,relative_work_duality=err,
                   interior_new_surface_force_residual_norm_N=tail_force,
                   relative_independent_free_mode_residual=tail_force/max(1.,float(np.linalg.norm(data['F'][:,18:]))),
                   full_force_equilibrium_relative=float(np.linalg.norm(projected/model['reduced_D'])/
                       max(1.,np.linalg.norm(np.asarray(model['P'].T@(raw['F']+applied)).ravel()/model['reduced_D']))),
                   no_applied_force_on_new_surface=not bool(np.any(applied[cols])),
                   sign='Positive local residual is force from exterior on owned support, on source physical upward XYZ',
                   temporal_scope='Endpoint virtual work of an admissible displacement increment; no claim about continuous traction impulse',
                   traction_scope='Owned weak nodal reaction unique for this FE decomposition; individual face tractions and opaque exterior attribution unresolved')
    return reactions,dict(actual_u_m=u,actual_Q_m=q,physical_displacement_increment_m=du,
                          integrated_nodal_force_N=local_force,old_and_new_raw_dof=field_scatter,
                          scaled_reaction=scaled_force,original_full_projected_residual=projected)


def physical_step(engine, model, cohorts, fields, dt, factor, data):
    actual=[]
    native_inner=engine.physics.mechanics
    def observe(*args):
        result=native_inner(*args)
        actual.append(result[0].copy())
        return result
    with patch.object(engine.physics,'mechanics',observe):
        state,summary=engine.substep(model,cohorts,fields,dt,factor)
    require(len(actual)==1,'Original local Rankine correction was not executed')
    load=sum((x['force'] for x in cohorts),start=np.zeros_like(fields['D']))
    work,arrays=weak_port_ledger(data,model,fields,state,load,actual[0])
    require(work['relative_work_duality']<=1e-12 and work['full_force_equilibrium_relative']<=5e-8
            and work['relative_independent_free_mode_residual']<=5e-8,'Actual signed scoped port reaction failed')
    return state,summary,work,arrays


def execute(program, out):
    cfg=read(program)
    paths={key:checked(ref) for key,ref in cfg['pins'].items()}
    require(paths['launcher']==Path(__file__).resolve(),'Different launched implementation')
    grant=read(paths['grant'])
    now=datetime.now().astimezone()
    require(grant['status']=='EFFECTIVE' and datetime.fromisoformat(grant['started_at'])<=now<datetime.fromisoformat(grant['heavy_stop_at']),
            'Detached refinement needs current P09 authorization')
    require(Path(cfg['output_root']).resolve() in out.parents and not out.exists(),'Use a new private attempt directory')
    out.mkdir()
    start=time.monotonic()
    elapsed=lambda:time.monotonic()-start
    args=SimpleNamespace(public=REPO,p03=paths['origin'].parents[2],history=Path(cfg['history']),max_wall_s=cfg['max_wall_s'])
    adopted,bound,fields,origin_ref,index_ref,origin=bind_origin(args)
    calendar=pin(bound.store/'checkpoint.json')
    engine=bound.engine
    before=engine.fields_sha(fields)
    require(len(fields)==116 and origin['clock_s']==cfg['clock_s'] and bound.window.finish_s>cfg['clock_s']+cfg['dt_s'],
            'B23 origin or original field count changed')
    require(origin_ref['sha256']==cfg['pins']['origin']['sha256'] and index_ref['sha256']==cfg['pins']['origin_index']['sha256'],
            'Unexpected P03 parent authority')
    data=dict(np.load(paths['owned_forms'],allow_pickle=False))
    trace=dict(np.load(paths['trace'],allow_pickle=False))
    require(np.array_equal(trace['parent_prisms_0'],data['parent_prisms_0']),'Trace and 3D material volumes disagree')
    contract=cfg['criteria']
    previous=bound.model
    ref,injected,assembly=scale_and_assemble(data,previous,fields,contract)
    native_variant=importlib.import_module('project_b25_pre').model_variant
    model=native_variant(previous,ref,injected,'pre',make_observer(previous,data),cfg['pins']['ownership'])
    require(np.array_equal(model['free'],trace['free_raw_0']),'Live accepted B23 constraints differ from owned native trace')
    installed=cohort_maps(engine,bound.cohorts,len(injected['D']))
    assembly['original_reduced_dimension']=len(previous['free'])
    assembly['refined_reduced_dimension']=len(model['free'])
    assembly['topology_source']=cfg['pins']['ownership']
    matrices={}
    for dt in (cfg['dt_s'],cfg['dt_s']//2):
        rate=engine.physics.RATE*dt
        old_A=previous['forms']['K']-rate/(1+rate)*previous['forms']['S']
        A=model['forms']['K']-rate/(1+rate)*model['forms']['S']
        require((A[:len(previous['free']),:len(previous['free'])]!=old_A).nnz==0,'Old coupled rock block changed')
        expected=cfg['original_A_sha256'][str(dt)]
        require(matrix_digest(old_A)==expected,'Actual B23 original live matrix changed')
        digest=matrix_digest(A)
        n=old_A.shape[0]
        # Delta columns and tail are sufficient to reopen the new exact matrix with its original native base.
        B=A[:n,n:].tocoo()
        artifact=out/f'DIRECT_BORDER_{dt}.npz'
        np.savez_compressed(artifact, row=B.row, column=B.col, cross_scaled=B.data,tail_scaled=A[n:,n:].toarray(),
                            unscaled_to_stored_D=injected['D'][-(A.shape[0]-n):],full_shape=A.shape)
        matrices[str(dt)]=dict(original_sha256=expected,new_sha256=digest,border=pin(artifact))
    assembly_path=put(out/'ASSEMBLY.json',{**assembly,'dt_bindings':matrices,'elapsed_s':elapsed()})
    print('ASSEMBLY COMPLETE',elapsed(),flush=True)
    if 'refined_restart' in cfg:
        reuse=cfg['refined_restart']
        earlier=read(checked(reuse['assembly']))
        record=read(checked(reuse['origin']))
        projection=read(checked(reuse['projection']))
        require(projection['protected_transfer_budget_admitted'] and
                all(earlier['dt_bindings'][dt]['new_sha256']==matrices[dt]['new_sha256'] for dt in matrices),
                'Restored refined origin is different from the rebuilt exact live operator')
        projected=load_native_fields(checked(record['payload']),layout=record['layout'],clock_s=record['clock_s'],
              identity=record['identity'],scope=record['scope'])
        require(engine.fields_sha(projected)==record['fields'] and record['clock_s']==cfg['clock_s'] and
                np.array_equal(projected['D'],injected['D']) and np.array_equal(projected['Q'],injected['Q']),
                'Fresh readback changed the admitted 116-field refined state')
        projection['fresh_refined_restore']=reuse['origin']
    else:
        projected,projection=held_origin(model,injected,installed,engine,out)
    motion1=trace['old_W']@((projected['U']-injected['U'])[trace['old_raw_dof']])
    motion2=trace['hat_W']@projected['U'][trace['new_vertical_raw_dof']]
    changed=motion1+motion2
    center=changed-changed.mean()
    require(np.linalg.norm(motion2)>0.0,'New surface modes did not exercise independent physical DOFs')
    projection.update(common_protected_goal_change_m=projection['target_change_m'],nominal_sh1_refinement_shift_m=changed.tolist(),
                      nominal_sh1_centered_shift_max_abs_m=float(np.max(abs(center))),
                      independent_surface_mode_values_m=projected['U'][trace['new_vertical_raw_dof']].tolist(),
                      assigned_tail_Q_storage='Exact inject old U/Q, zero added coefficients under the nested chart. New Q modes in zero S action.',
                      origin_memory_Q_bytes_preserved=True, local_Maxwell_ep_chi_bytes_preserved=True,
                      injected_and_relaxed_same_epoch_s=cfg['clock_s'])
    transfer_error=max(abs(x) for x in projection['target_change_m'])
    tally=bound.tally.copy()
    qualified=transfer_error+tally['transfer']<=engine.LIMITS['transfer'] and sum(tally.values())+transfer_error<=engine.LIMITS['surface_total']
    projection['protected_transfer_budget_admitted']=qualified
    projection['tally_before']=tally.copy()
    projection_path=put(out/'PROJECTION.json',projection)
    if not qualified:
        put(out/'RESUME.json',dict(status='HOLD_TRANSFER_BUDGET',program=pin(program),assembly=assembly_path,projection=projection_path,
                                  release='Physical zero-time state only, no positive-time execution; registered protected target margin exceeded.'))
        return
    tally['transfer']+=transfer_error
    gen_dir=out/'generations'; gen_dir.mkdir()
    head,origin_state=crc_state(gen_dir,projected,engine,cfg['clock_s'],None,pin(program))
    put(out/'REFINED_ORIGIN.json',origin_state)
    print('ORIGIN QUALIFIED',elapsed(),flush=True)
    dt=cfg['dt_s']
    factors={}; factor_errors={}; times={}
    for step in (dt,dt//2):
        bound.remaining()
        mark=elapsed()
        factors[step],factor_errors[step]=direct_timed_factor(bound,model,step,contract)
        times[str(step)]=elapsed()-mark
    states=[]; summary=[]; phase_outputs={}; signed_arrays={}
    for idx,(phase,step) in enumerate((('FULL',dt),('HALF1',dt//2),('HALF2',dt//2))):
        bound.remaining()
        prior=projected if idx < 2 else states[1]
        state,row,work,arrays=physical_step(engine,model,installed,prior,step,factors[step],data)
        states.append(state)
        summary.append(row)
        signed_arrays.update({f'{phase}__{k}':v for k,v in arrays.items()})
        phase_outputs[phase]={'dt_s':step,'native':row,'port':work,'parent_Q_sha256':engine.fields_sha(prior)['Q'],
                              'result_Q_sha256':engine.fields_sha(state)['Q']}
    full,half1,half2=states
    require(phase_outputs['HALF2']['parent_Q_sha256']==phase_outputs['HALF1']['result_Q_sha256'] and
            phase_outputs['HALF2']['parent_Q_sha256']!=phase_outputs['FULL']['parent_Q_sha256'],'Half2 has stale own memory')
    signed_path=out/'SIGNED_PORTS.npz'
    np.savez_compressed(signed_path,**signed_arrays)
    tied=np.abs(model['raw_goals'].T@((full['U']-half2['U'])/model['D']))
    tally['time']+=float(tied[0])
    status,why=engine.adjudicate(summary,tied,tally)
    require(status=='PASS',f'Original B23 cumulative refinement gates rejected: {why}')
    mark=elapsed()
    _,end=crc_state(gen_dir,half2,engine,cfg['clock_s']+dt,head.generation,pin(program))
    require(engine.fields_sha(fields)==before and pin(bound.store/'checkpoint.json')==calendar,
            'Original read-only native state or calendar changed')
    report=dict(status='ready_for_review',original_guard_status=status,program=pin(program),source_origin=origin_ref,
                assembly=assembly_path,projection=projection_path,origin_generation=origin_state,own_endpoint_generation=end,
                original_calendar=calendar,exact_original_parent_bytes_unchanged=True,original_factor_bound=bound.factor_refs,
                full_half_phase=phase_outputs,timed_target_error_m=tied.tolist(),spent_budget_m=tally,
                dt_boundaries_s=[cfg['clock_s'],cfg['clock_s']+dt//2,cfg['clock_s']+dt],signed_ports=pin(signed_path),
                bordered_factor_seconds=times,bordered_solve_relative_residuals=factor_errors,detach_end_write_s=elapsed()-mark,
                no_field_controls_opened=True,b24_not_used=True,physical_activation=False,wall_s=elapsed())
    put(out/'RESUME.json',report)
    print('ACTUAL ORIGINAL GUARDED REFINED PAIR',elapsed(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--program',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    try:
        execute(a.program.resolve(),a.output.resolve())
    except Exception as exc:
        if a.output.is_dir() and not (a.output/'RESUME.json').exists():
            put(a.output/'RESUME.json',{'status':'STOPPED','reason':str(exc),'program':pin(a.program)})
        raise
