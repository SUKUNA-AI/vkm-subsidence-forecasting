"""Paired TRAIN controls only. Never used to advance a physical state."""
from time import perf_counter
import numpy as np
import torch

from scripts.amhf_p12 import hp_r32_gates as gates, hp_r32_launch as launch
from scripts.amhf_p12.evaluate_priority import compare, decoded_pair
from scripts.amhf_p12.hp_r32_objective import r32_bundle
from scripts.amhf_p12.hp_r3_steps import monitor_rows, prepare_stage, screen_stage
from scripts.amhf_p12.hp_full_step import stamp
from vkm_world.representations.world0.microkernel_priority import aggregate, Partition


def describe(values):
    x = np.asarray(values, dtype=float)
    if not len(x) or not np.isfinite(x).all():
        raise FloatingPointError('Unresolved control')
    return dict(mean=float(x.mean()), p50=float(np.quantile(x, .5)), p90=float(np.quantile(x, .9)),
                p95=float(np.quantile(x, .95)), maximum=float(x.max()),
                tail=float(np.sort(x)[-int(np.ceil(len(x)*.1)):].mean()))


def summarize(rows):
    summary = {}
    for method in ('raw', 'guarded', 'jacobi'):
        summary[method] = entry = dict(spearman=describe([x[method]['spearman'] for x in rows]))
        for k in ('150', '300', '600'):
            values = np.array([x[method][k] for x in rows])
            delta = values-np.array([x['jacobi'][k] for x in rows])
            entry[k] = dict(coverage=describe(values), wins=int((delta > 0).sum()),
                            ties=int((delta == 0).sum()), mean_gain=float(delta.mean()))
    return summary


@torch.no_grad()
def panel(session, rows, beat):
    previous = session.model.training
    session.model.eval()
    out, timing, partitions = [], [], {}
    try:
        for i in range(0, 64, 2):
            pair = rows[i:i+2]
            group = pair[0]['loader']
            beat(group)
            batch = session.batches[group]
            indices = [r['index'] for r in pair]
            for r, idx in zip(pair, indices, strict=True):
                if (dict(batch.family.sample_metadata(idx), index=idx, loader=group) != r
                        or r['carrier'] in ('B08', 'B20', 'B23') or r['split'] != 'train'):
                    raise ValueError('Different ranking panel')
            st = prepare_stage(batch, session.model, indices)
            screen_stage(st)
            if group not in partitions:
                part = Partition.native(batch.workset(session.model)[4])
                if (len(part.ids) != 2999 or part.mandatory
                        or not np.array_equal(part.diagonal, batch.family.matrix.diagonal())):
                    raise ValueError('Unexpected algebraic group layout')
                partitions[group] = part
            part = partitions[group]
            raw, h, t = decoded_pair(session.model, st, torch.cuda.synchronize)
            if not torch.isfinite(raw).all():
                raise FloatingPointError('Invalid learned correction')
            begin = stamp()
            (_, base, guarded, _), terms = r32_bundle(st, h, decisions=[], amplitude=st.amplitude)
            if not torch.equal(raw, (st.start+base)-st.start):
                raise ArithmeticError('Different correction')
            guarded = (st.start+guarded)-st.start
            t['guard_s'] = stamp()-begin
            t['inference_s'] = t['forward_s']+t['decode_s']
            arrays = [v.cpu().numpy() for v in (st.target-st.start, raw, guarded, st.residual)]
            t['transfer_s'] = stamp()-begin-t['guard_s']
            timing.append(t)
            for j, r in enumerate(pair):
                target, pred, safe, residual = [a[j] for a in arrays]
                ref = aggregate(part, target).share.data
                record = dict(recipe=r['recipe_id'], parent=r['parent_id'], operator=group,
                              orientation=float(terms[0][j]), certified=float(terms[1][j]),
                              amplitude=float(terms[2][j]))
                start = perf_counter()
                jacobi = residual/part.diagonal
                record['jacobi_s'] = perf_counter()-start
                for name, vec in [('raw', pred), ('guarded', safe), ('jacobi', jacobi)]:
                    start = perf_counter()
                    signal = aggregate(part, vec).eta
                    elapsed = perf_counter()-start
                    results = list(compare(part.ids, ref, signal))
                    record[name] = dict({str(m['k']): m['coverage'] for m in results},
                                        spearman=results[0]['spearman'], aggregate_s=elapsed)
                out.append(record)
    finally:
        session.model.train(previous)
    if len({r['parent'] for r in out}) != 64:
        raise ValueError('Incomplete paired panel')
    return out, timing


def evaluate(session, warm, historical, fixed, update, beat):
    start = perf_counter()
    beat(None)
    rows = monitor_rows(session.monitor, session.model)
    if not update:
        launch.check_rows(rows, warm)
    decision = gates.check_slice(rows, warm, historical)
    if any(not x['physical_ok'] for x in rows):
        raise ArithmeticError('Physical veto on control')
    monitor_s = perf_counter()-start
    results, timing = panel(session, fixed, beat)
    ranking = summarize(results)
    if not update:
        for key, value in dict(raw=.6452819024270147, guarded=.6631354549577125,
                               jacobi=.6419350410191413).items():
            if abs(ranking[key]['600']['coverage']['mean']-value) > 1e-12:
                raise ArithmeticError('Different frozen ranking baseline')
    metrics = {k: describe([r[k] for r in rows]) for k in
               ('q_raw', 'q_guarded', 'raw_energy', 'guarded_energy', 'force_cosine', 'q_standalone')}
    metrics.update({k: describe([r[k] for r in results]) for k in ('amplitude', 'orientation', 'certified')})
    return dict(update=update, monitor_s=monitor_s, seconds=perf_counter()-start,
                score=decision['score'], rank=list(decision['rank']), vetoes=decision['vetoes'],
                passed=decision['passed'], ranking=ranking, metrics=metrics, invalid=0,
                pair_inference_s=describe([t['inference_s'] for t in timing]),
                jacobi_s=describe([r['jacobi_s'] for r in results])), dict(
                    monitor=rows, decision=decision, panel=results, timings=timing)
