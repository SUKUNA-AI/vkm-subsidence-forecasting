"""Bind accepted AMHF origin states and reuse the native Maxwell interval executor.

This adapter is read-only against the calendar Store. Outputs are detached
scenario states, never calendar commits or inferred observation dates.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

from vkm_world.representations.world0.event_state_io import array_digest, load_native_fields


C1 = 'C1-27ff390288fa392a654b6558'
YEAR_S = 31_557_600
TIME_CONVENTION = 'MODEL_YEAR_INTEGER_1933_JULIAN'
YEAR0 = 1933
DEV_YEARS = (1992, 1995, 2004)


def clock(year):
    return (year-YEAR0)*YEAR_S


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pin(path, expected=None):
    path=Path(path).resolve()
    with path.open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    require(expected is None or expected==digest,f'Content hash mismatch: {path.name}')
    return {'path':str(path),'sha256':digest}


def read(path_or_ref):
    if isinstance(path_or_ref,dict):
        path_or_ref=pin(path_or_ref['path'],path_or_ref['sha256'])['path']
    return json.loads(Path(path_or_ref).read_bytes())


def put(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8',newline='\n') as f:
        json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n')
    return pin(path)


def descriptor(store, desc_hash):
    require(len(desc_hash)==64 and all(c in '0123456789abcdef' for c in desc_hash),'Invalid checkpoint hash')
    return pin(store/f'{desc_hash}.json',desc_hash)


def researched_nodes(store, earliest):
    """Follow accepted metadata; no native future state is opened."""
    ref=pin(store/'checkpoint.json')
    seen=set()
    last=None
    while True:
        node=read(ref)
        digest=ref['sha256']
        require(digest not in seen and node['lineage']=='research' and node['inputs']['geometry']==C1,
                'Research provenance is cyclic or has different geometry')
        require(node['historical_cursor']==0 and len(set(node['committed_ids']))==len(node['committed_ids']),
                'Research provenance has strict or duplicate events')
        if last:
            require(node['clock_s']<=last['clock_s'] and
                    node['committed_ids']==last['committed_ids'][:len(node['committed_ids'])],
                    'Research ancestry is not a causal prefix')
        seen.add(digest)
        yield ref,node
        if node['clock_s']<=earliest:
            break
        ref=descriptor(store,node['parent_checkpoint_sha256'])
        last=node


def load_state(ref, node):
    require(node['clock_s']<=clock(2004),'Development loader cannot read a post-origin native state')
    src=pin(ref['path'],ref['sha256'])
    fields=load_native_fields(Path(src['path']),layout=node['inputs']['native_fields'],clock_s=node['clock_s'],
                              identity=node['identity'],scope=node['scope'])
    require({'D','U','Q'}<=fields.keys() and fields['U'].shape==fields['Q'].shape==fields['D'].shape,
            'Authoritative native displacement/memory layout is incompatible')
    require(array_digest(fields['Q'])==node['memory_sha256'],'Authoritative native memory digest mismatch')
    return fields


def verify_interval(store,node,fields):
    next_event={20:'B21',23:'B24'}.get(node['research_cursor'])
    require(next_event is not None,'No P03 origin binder for this event prefix')
    ledger_ref=pin(store/f'{next_event}_INTERVAL_LEDGER.json')
    ledger=read(ledger_ref)
    matches=[r for r in ledger['steps'] if r['clock_s']==node['clock_s']]
    require(len(matches)==1 and matches[0]['status']=='PASS','Selected checkpoint lacks a PASS interval row')
    step=matches[0]
    if 'parent_checkpoint_sha256' in step:
        require(step['parent_checkpoint_sha256']==node['parent_checkpoint_sha256'],'Parent differs in interval receipt')
    if 'candidate_field_sha256' in step:
        actual={k:array_digest(v) for k,v in fields.items()}
        require(step['candidate_field_sha256']==actual,'Interval candidate field digests do not match native state')
    post=read(store/f"B{node['research_cursor']:02d}_POST_RESUME.json")
    schedule=read(post['schedule'])['effective_schedule']
    prefix=[ev['event_id'] for group in schedule[:node['research_cursor']] for ev in group['events']]
    before=descriptor(store,node['parent_checkpoint_sha256'])
    require(prefix==node['committed_ids'] and step['parent_clock_s']==read(before)['clock_s'],
            'Calendar prefix or prior clock differs in receipt')
    recipe=ledger[f"post_B{node['research_cursor']:02d}_operator"]
    if 'path' in recipe:
        read(recipe)
    else:
        require(recipe.get('batch')==node['research_cursor'],'Operator era differs in physical recipe')
    program=read(ledger['program'])
    require(program['clock_start_s']<=node['clock_s']<program['clock_end_s'],'Origin is outside its unchanged-operator interval')
    operator=program.get('operator',{})
    require(not operator or operator['current_full_operator_sha256']==node['inputs']['operator_sha256'],
            'Full physical operator differs in receipt')
    return {'interval':next_event,'interval_ledger':ledger_ref,'interval_program':ledger['program'],
            'physical_operator_sha256':node['inputs']['operator_sha256'],'era_recipe':recipe,
            'factor_bindings':ledger.get('factor_bindings',program.get('factors',{})),
            'event_prefix_sha256':hashlib.sha256(json.dumps(prefix,separators=(',',':')).encode()).hexdigest(),
            'event_count':len(prefix),'native_fields':len(fields),'global_coordinates':fields['U'].size,
            'native_memory_sha256':node['memory_sha256'],'next_event_clock_s':program['clock_end_s']}


def discover(root, out):
    store=root/'research_calendar_01'
    chain=list(researched_nodes(store,clock(min(DEV_YEARS))))
    rows=[]
    for year in DEV_YEARS:
        target=clock(year)
        ref,node=next((ref,node) for ref,node in chain if node['clock_s']<=target and node['stage']=='INTERVAL')
        native=pin(store/node['state']['path'],node['state']['sha256'])
        fields=load_state(native,node)
        binding=verify_interval(store,node,fields)
        rows.append({'year':year,'target_clock_s':target,'accepted_clock_s':node['clock_s'],
                     'seconds_to_target':target-node['clock_s'],'research_cursor':node['research_cursor'],
                     'checkpoint':ref,'state':native,'committed_ids':node['committed_ids'],**binding})
    return put(out/'ORIGIN_INDEX.json',{'task':'P03-03','status':'SCOPED_PASS','clock_convention':TIME_CONVENTION,
                    'scope':'whole-mine dry named_A research lineage; numerical model-year labels only',
                    'observation_date_status':'UNKNOWN_WITHIN_REPORTED_YEAR',
                    'geometry':C1,'archive_head':chain[0][0],'causal_metadata_nodes_checked':len(chain),
                    'post_origin_native_payload_opened':False,'rows':rows})


class BoundInterval:
    """Thin adapter to the exact read-only B23→B24 native interval recipe."""

    def __init__(self,root,entry,deadline):
        sys.path.insert(0,str(root))
        import advance_late_research as engine

        self.engine=engine
        self.entry=entry
        self.deadline=deadline
        self.store=root/'research_calendar_01'
        self.window=engine.TARGETS['B24']
        self.node=read(entry['checkpoint'])
        require(entry['research_cursor']==23 and self.node['clock_s']==entry['accepted_clock_s'],
                'Forward adapter requires own B23→B24 accepted state')
        self.initial_fields=load_state(entry['state'],self.node)
        origin,_,_,tally,_,_=engine.accepted_start(self.store,self.window,self.node)
        self.tally=dict(tally)
        ledger=read(entry['interval_ledger'])
        prior=[r for r in ledger['steps'] if r['clock_s']<=self.node['clock_s']]
        engine.timed_prefix(self.store,self.node,origin,self.window,prior)
        self.tally['time']+=sum(r['time_difference_m'][0] for r in prior)
        self.initial_budget=engine.budget_record(self.tally)
        program=read(entry['interval_program'])
        for ref in program['dependencies'].values():
            pin(ref['path'],ref['sha256'])
        provider=program['dependencies']['mixed_provider']
        model,cohorts,recipe=engine.operator(self.store,self.node,self.initial_fields,self.window,Path(provider['path']))
        identity=program['operator']
        require(recipe==identity['accepted_rock_recipe'] and
                {row['tag']:row['binding'] for row in cohorts}==identity['late_cohort_bindings'],
                'Reloaded native operator or cohort binding differs')
        self.model=model
        self.cohorts=cohorts
        self.recipe_sha256=engine.signature(recipe)
        self.factor_root=root/'late_interval_01/factors'/self.recipe_sha256[:16]
        self.factors={}
        self.factor_refs={}

    def remaining(self):
        require(time.monotonic()<self.deadline,'Forward execution exceeded its bounded wall budget')

    def factor(self,dt):
        if dt not in self.factors:
            self.remaining()
            path=self.factor_root/f'DT_{dt}_FACTOR_BINDING.json'
            ref=pin(path)
            binding=read(ref)
            engine=self.engine
            require(binding['rock_recipe_sha256']==self.recipe_sha256 and binding['dt_s']==dt,
                    'Existing factor has wrong operator, support or step')
            paths=[Path(pin(item['path'],item['sha256'])['path']) for item in binding['factors']]
            require({p.name for p in paths}==set(engine.FACTORS) and len({p.parent for p in paths})==1
                    and paths[0].parent.parent==self.factor_root.resolve(),'Existing factor paths do not match full binding')
            self.factors[dt]=engine.reopen_factor(self.model,dt,paths[0].parent)
            self.factor_refs[str(dt)]=ref
        return self.factors[dt]

    def paired_with_context(self, fields, begin, end, prepare_factor):
        """Bind each actual native substep before evaluating its original guards."""
        middle = begin + (end-begin)//2
        engine = self.engine
        trace = []

        def substep(parent, left, right, phase):
            self.remaining()
            cursor = self.node['research_cursor']
            tags = tuple(item['tag'] for item in self.cohorts)
            factors, context = prepare_factor(
                phase, left, right, self.recipe_sha256, cursor, parent, tags,
            )
            require((context.phase, context.begin_s, context.end_s) == (phase, left, right)
                    and context.recipe_sha256 == self.recipe_sha256 and context.event_cursor == cursor
                    and context.cohort_tags == tags and context.operator_sha256 == factors.get('step_operator_sha256'),
                    'Native substep context has wrong bound operator, scope or clock')
            require(dict(context.field_sha256) == engine.fields_sha(parent),
                    'Native substep context has a stale physical parent')
            updated, summary = engine.substep(self.model, self.cohorts, parent, right-left, factors)
            require(dict(context.field_sha256) == engine.fields_sha(parent),
                    'Native substep modified its physical parent')
            trace.append({**context.provenance(),
                          'cohort_tags': list(context.cohort_tags),
                          'parent_field_sha256': dict(context.field_sha256),
                          'result_field_sha256': engine.fields_sha(updated)})
            return updated, summary

        full, a = substep(fields, begin, end, 'FULL')
        half1, b = substep(fields, begin, middle, 'HALF1')
        half2, c = substep(half1, middle, end, 'HALF2')
        difference = np.abs(self.model['raw_goals'].T@((full['U']-half2['U'])/self.model['D']))
        require(difference.shape == (2,) and np.isfinite(difference).all(),
                'Late temporal target readback is invalid')
        return half2, difference, (a, b, c), trace

    def step(self,fields,begin,end,out):
        self.remaining()
        dt=end-begin
        require(self.node['clock_s']<=begin<end<self.window.finish_s and dt%2==0 and dt<=self.engine.DT,
                'This fixed-operator step crosses a calendar event or exceeds the proven grid')
        engine=self.engine
        prepare_factor = getattr(self, 'prepare_context_factor', None)
        trace = None
        if prepare_factor is None:
            native,error,evidence=engine.paired(self.model,self.cohorts,fields,dt,self.factor,self.remaining)
        else:
            native,error,evidence,trace=self.paired_with_context(fields,begin,end,prepare_factor)
        candidate_tally={**self.tally,'time':self.tally['time']+float(error[0])}
        decision,why=engine.adjudicate(evidence,error,candidate_tally)
        row={'from_s':begin,'through_s':end,'status':decision,'errors':why,'time_pair_difference_m':error.tolist(),
             'full_step':evidence[0],'half_steps':evidence[1:],'calendar_write':False}
        if trace is not None:
            row['substep_contexts'] = trace
        put(out/f'STEP_{end}.json',row)
        require(decision=='PASS',f'Unchanged native guard rejected step: {why}')
        self.tally=candidate_tally
        return native,row


def bind_2004(root,index_path,out,seconds):
    started=time.monotonic()
    index=read(index_path)
    require(index['clock_convention']==TIME_CONVENTION and index['geometry']==C1,'Wrong origin index scope')
    entry=next(row for row in index['rows'] if row['year']==2004)
    out.mkdir(parents=True,exist_ok=False)
    prog=put(out/'PROGRAM.json',{'task':'P03-03B','origin_index':pin(index_path),'parent':entry['checkpoint'],
                    'scope':'detached causal native advancement, not a calendar commit or observation qualification',
                    'clock_convention':TIME_CONVENTION,'from_s':entry['accepted_clock_s'],'through_s':clock(2004),
                    'archive_future_states_used':False,'wall_seconds':seconds,'algorithm':pin(Path(__file__))})
    try:
        model=BoundInterval(root,entry,started+seconds)
        result,row=model.step(model.initial_fields,entry['accepted_clock_s'],clock(2004),out)
        exact=model.engine.detached(out,'P03_ORIGIN_2004.npz',result,clock(2004),'P03 2004 model-year conditional native origin',prog)
        receipt={'task':'P03-03B','status':'SCOPED_PASS','scope':'numerical own research origin under integer model-year convention',
                 'clock_convention':TIME_CONVENTION,'year':2004,'clock_s':clock(2004),'native':exact,
                 'geometry':C1,'research_cursor':23,'committed_ids':entry['committed_ids'],'retained_memory':True,
                 'actual_observation_date_status':'UNKNOWN_WITHIN_REPORTED_YEAR','calendar_write':False,'program':prog,
                 'operator_recipe_sha256':model.recipe_sha256,'physical_operator_sha256':entry['physical_operator_sha256'],
                 'parent':entry['checkpoint'],'verified_factor_bindings':model.factor_refs,
                 'physical_step_receipt':pin(out/f'STEP_{clock(2004)}.json'),
                 'accuracy_budget':model.engine.budget_record(model.tally),'paired_difference_m':row['time_pair_difference_m'],
                 'wall_seconds':time.monotonic()-started}
        return put(out/'ORIGIN_2004_RECEIPT.json',receipt)
    except Exception as exc:
        put(out/'ORIGIN_2004_HOLD.json',{'task':'P03-03B','status':'HOLD','blocker':str(exc),'program':prog,'calendar_write':False})
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('discover','bind-2004'))
    p.add_argument('--archive-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--index',type=Path)
    p.add_argument('--max-wall-s',type=float,default=1200.)
    args=p.parse_args()
    if args.mode=='discover':
        result=discover(args.archive_root.resolve(),args.output.resolve())
    else:
        require(args.index and math.isfinite(args.max_wall_s) and args.max_wall_s>0,'A bounded interval requires an exact origin index')
        result=bind_2004(args.archive_root.resolve(),args.index.resolve(),args.output.resolve(),args.max_wall_s)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
