"""Continue a qualified P09 origin on its own state and original fixed B23 event window."""
from __future__ import annotations

import argparse
from datetime import datetime
import importlib
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from refine_local_b23 import (
    REPO, bind_origin, checked, cohort_maps, crc_state, direct_timed_factor, load_native_fields,
    make_observer, matrix_digest, physical_step, pin, put, read, require, scale_and_assemble,
)
from native_forward import clock
from vkm_world.representations.world0.checkpoint_generation import resolve_generation


def load_state(record, engine):
    fields=load_native_fields(checked(record['payload']),layout=record['layout'],clock_s=record['clock_s'],
                              identity=record['identity'],scope=record['scope'])
    require(engine.fields_sha(fields)==record['fields'],'Cold refined restart changed native U/Q or one of its full state fields')
    return fields


def surface_u(trace, state):
    return trace['old_W']@state['U'][trace['old_raw_dof']] + trace['hat_W']@state['U'][trace['new_vertical_raw_dof']]


def paired(engine, model, installed, prior, dt, factors, data):
    full,a,wa,_=physical_step(engine,model,installed,prior,dt,factors[dt],data)
    half,b,wb,_=physical_step(engine,model,installed,prior,dt//2,factors[dt//2],data)
    fine,c,wc,_=physical_step(engine,model,installed,half,dt//2,factors[dt//2],data)
    full_state=engine.fields_sha(full)
    half_state=engine.fields_sha(half)
    next_state=engine.fields_sha(fine)
    require(next_state['Q']!=half_state['Q'] and full_state['Q']!=half_state['Q'],'Refined forecasting did not evolve actual hereditary state')
    return full,fine,(a,b,c),(wa,wb,wc),half_state


def run(program, output, resume):
    cfg=read(program)
    sources={key:checked(ref) for key,ref in cfg['pins'].items()}
    require(sources['launcher']==Path(__file__).resolve(),'Forecast launcher bytes changed')
    confirm=read(sources['qualification'])
    require(confirm['status']=='ready_for_review' and confirm['original_guard_status']=='PASS' and
            confirm['projection']==cfg['pins']['origin_projection'] and confirm['origin_generation']==read(sources['origin_generation']),
            'Forecast requires the qualified refined I/O generation and passing own FULL/HALF probe')
    original=read(sources['initial_program'])
    initial_paths={key:checked(ref) for key,ref in original['pins'].items()}
    grant=read(initial_paths['grant'])
    now=datetime.now().astimezone()
    require(grant['status']=='EFFECTIVE' and datetime.fromisoformat(grant['started_at'])<=now<datetime.fromisoformat(grant['heavy_stop_at']),
            'Current detached forecast owner permission expired')
    require(Path(original['output_root']).resolve() in output.parents,'Wrong forecast output scope')
    started=time.monotonic()
    override=SimpleNamespace(public=REPO,p03=initial_paths['origin'].parents[2],history=Path(original['history']),
                             max_wall_s=cfg['segment_wall_s'])
    _,bound,source_fields,_,_,origin=bind_origin(override)
    engine=bound.engine
    initial_hashes=engine.fields_sha(source_fields)
    calendar=pin(bound.store/'checkpoint.json')
    data=dict(np.load(initial_paths['owned_forms'],allow_pickle=False))
    trace=dict(np.load(initial_paths['trace'],allow_pickle=False))
    modification,injected,_=scale_and_assemble(data,bound.model,source_fields,original['criteria'])
    variant=importlib.import_module('project_b25_pre').model_variant
    model=variant(bound.model,modification,injected,'pre',make_observer(bound.model,data),original['pins']['ownership'])
    installed=cohort_maps(engine,bound.cohorts,len(injected['D']))
    original_record=confirm['origin_generation']
    refined_origin=load_state(original_record,engine)
    require(len(refined_origin)==116 and np.array_equal(refined_origin['D'],model['D']) and
            original_record['clock_s']==origin['clock_s']==clock(2004),'Refined predictor origin is not the own exact 2004 generation')
    dt=cfg['dt_s']; end=clock(cfg['last_year'])
    require(dt==engine.DT and (end-clock(2004)) % dt==0 and end<bound.window.finish_s,
            'Forecast would cross an unsupported event or exact year grid')
    fixed_tally=bound.tally.copy()
    projection=read(sources['origin_projection'])
    require(projection['protected_transfer_budget_admitted'],'Refined state admission has changed')
    fixed_tally['transfer']+=max(abs(x) for x in projection['common_protected_goal_change_m'])
    source_surface=surface_u(trace,refined_origin)
    gen_dir=output/'generations'
    segment=0
    if resume:
        last=read(resume)
        require(last['status']=='SEGMENT_CHECKPOINT' and last['program']==pin(program) and last['output_root']==str(output),
                'Resume requires matching checked causal checkpoint and same experiment')
        head=resolve_generation(gen_dir)
        require(last['endpoint']['generation']==head.generation and last['endpoint']['manifest_sha256']==head.manifest_sha256,
                'Refined forecast pointer differs from the recovered physical parent')
        fields=load_state(last['endpoint'],engine)
        current=last['endpoint']['clock_s']
        tally=last['tally_m']
        require(all(tally[k]==fixed_tally[k] for k in tally if k!='time') and tally['time']>=fixed_tally['time'],
                'Resume rewrote historical physical accuracy budget')
        step_pins=last['steps']; targets=last['target_years']; segment=last['segment']+1
    else:
        output.mkdir(exist_ok=False)
        gen_dir.mkdir()
        head,_=crc_state(gen_dir,refined_origin,engine,clock(2004),None,pin(program))
        fields=refined_origin
        current=clock(2004)
        tally=fixed_tally.copy()
        step_pins=[]; targets={}
    first=current
    factors={}; factor_errors={}; setup={}
    for seconds in (dt,dt//2):
        pref=pin(bound.factor_root/f'DT_{seconds}_FACTOR_BINDING.json')
        require(pref==cfg['archived_factor_bindings'][str(seconds)],'Forecast timing factor family differs from scope')
        mark=time.monotonic()
        factors[seconds],factor_errors[seconds]=direct_timed_factor(bound,model,seconds,original['criteria'])
        setup[str(seconds)]=dict(seconds=time.monotonic()-mark,operator_sha256=matrix_digest(factors[seconds]['A']))
    stop=None
    while current<end and len(step_pins)<cfg['max_pairs']:
        if time.monotonic()-started>cfg['segment_wall_s']-cfg['checkpoint_reserve_s']:
            break
        next_s=current+dt
        mark=time.monotonic()
        try:
            bound.remaining()
            full,nxt,summary,works,half_digest=paired(engine,model,installed,fields,dt,factors,data)
            error=np.abs(model['raw_goals'].T@((full['U']-nxt['U'])/model['D']))
            nominal_time_error=surface_u(trace,full)-surface_u(trace,nxt)
            trial={**tally,'time':tally['time']+float(error[0])}
            decision,why=engine.adjudicate(summary,error,trial)
            if decision!='PASS':
                raise ValueError(f'Original P09 accuracy gate refused continuation: {why}')
        except Exception as exc:
            stop={'status':'HOLD_ORIGINAL_REFINED_GUARD','from_s':current,'requested_end_s':next_s,'reason':str(exc)}
            break
        old_head=head
        head,accepted=crc_state(gen_dir,nxt,engine,next_s,old_head.generation,pin(program))
        work=put(output/f'PAIR_{next_s}.json',dict(status='PASS',start_s=current,end_s=next_s,dt_s=dt,
                   parent_generation=old_head.generation,endpoint=accepted,full_and_half_guards=summary,
                   signed_weak_ports=works,own_half1_Q_sha256=half_digest['Q'],
                   paired_protected_goal_error_m=error.tolist(),nominal_H_unscored_local_time_error_max_m=float(np.max(abs(nominal_time_error))),
                   elapsed_s=time.monotonic()-mark,tally_m=trial))
        step_pins.append(work)
        fields,current,tally=nxt,next_s,trial
        for year in cfg['requested_years']:
            if current==clock(year):
                dz=-(surface_u(trace,fields)-source_surface)
                endpoint=output/f'YEAR_{year}_UNSCORED.npz'
                np.savez_compressed(endpoint,positive_down_increment_m=dz,mean_free_increment_m=dz-dz.mean(),
                                    independent_surface_U_m=fields['U'][trace['new_vertical_raw_dof']],clock_s=current)
                targets[str(year)]=put(output/f'YEAR_{year}.json',dict(status='CONDITIONAL_NUMERIC_UNSCORED',
                                         clock_s=current,native=accepted,geometry_only_observable=pin(endpoint),tally_m=tally))
    require(pin(bound.store/'checkpoint.json')==calendar and engine.fields_sha(source_fields)==initial_hashes,
            'P09 forecast touched the accepted old state/calendar')
    if step_pins:
        checkpoint=read(checked(step_pins[-1]))['endpoint']
    else:
        checkpoint=original_record
    status=stop['status'] if stop else ('ready_for_review' if current==end else 'SEGMENT_CHECKPOINT')
    summary=dict(status=status,segment=segment,output_root=str(output),program=pin(program),from_s=first,accepted_through_s=current,
                 endpoint=checkpoint,steps=step_pins,target_years=targets,tally_m=tally,
                 stopping_guard=stop,original_calendar=calendar,archived_future_state_opened=False,no_field_controls_opened=True,
                 admitted_event_crossing=False,factor_setup=setup,linear_residuals=factor_errors,wall_s=time.monotonic()-started,
                 parent_qualifying_origin=cfg['pins']['origin_generation'],fresh_refined_origin_verified=True)
    put(output/f'RESUME_{segment:02}.json',summary)
    print(status,current,len(step_pins),targets.keys(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--program',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--resume',type=Path)
    a=p.parse_args()
    run(a.program.resolve(),a.output.resolve(),a.resume)
