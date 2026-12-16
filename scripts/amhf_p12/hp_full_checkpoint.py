"""One atomic authority for weights, optimizer, RNG, schedule and TRAIN ledger."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import uuid

import torch

from scripts.amhf_p12 import hp_coverage
from scripts.amhf_p12.hp_r3_campaign import sha
from scripts.amhf_p12.hp_r3_runtime import verify_state
from scripts.amhf_p12.hp_r3_training import _adamw_groups
from scripts.amhf_p12.sparse_train import capture_rng, restore_rng

MANIFEST = 'CHECKPOINT_MANIFEST.json'
JOURNALS = ('TRAINING_METRICS.jsonl', 'EVALUATIONS.jsonl', 'REJECTIONS.jsonl')


def read(path):
    return json.loads(Path(path).read_bytes())


def atomic(path, value):
    tmp = path.with_suffix(path.suffix+'.tmp')
    with tmp.open('wb') as f:
        f.write((json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)+'\n').encode())
        f.flush()
        os.fsync(f.fileno())
    replace(tmp, path)


def replace(tmp, path):
    # Windows readers may briefly hold a non-share-delete handle on a live status file.
    for attempt in range(6):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(.02*(attempt+1))


def emit(path, value):
    with path.open('ab') as stream:
        stream.write((json.dumps(value, ensure_ascii=False, allow_nan=False)+'\n').encode())
        stream.flush()


def publish(job, ref, name):
    path = job/name
    source = job/ref['file']
    if path == source or sha(source) != ref['sha256']:
        raise ValueError('Invalid snapshot source')
    tmp = job/(name+'.tmp')
    shutil.copyfile(source, tmp)
    if sha(tmp) != ref['sha256']:
        raise OSError('Snapshot copy failed')
    replace(tmp, path)


def project(job, ref, state):
    publish(job, ref, 'last.pt')
    for role, index in state['progress']['best'].items():
        name = role+'.pt'
        source = job/f'evaluated-{index:06d}.pt'
        if index == state['update'] and state['evaluated']:
            publish(job, ref, source.name)
        origin = dict(file=source.name, sha256=state['progress']['frozen'][str(index)])
        if not (job/name).exists() or sha(job/name) != origin['sha256']:
            publish(job, origin, name)
    atomic(job/'RUNTIME_COVERAGE_LEDGER.json', dict(
        schema='amhf.r32.full.coverage/1', boundary=ref, committed=state['ledger'],
        cursor=state['cursor'], plan_sha256=state['schedule']))


def snapshot(job, session, scheduler, progress, ledger, binding, schedule, deadline, *, evaluated=False):
    """Snapshot in an unused file, verify tensor bytes, publish one manifest, then repairable views."""
    step = scheduler.updates
    if ledger['presentations'] != 8*step or ledger['repeats'] or progress['cursor'] != step+progress['skips']:
        raise ValueError('Coverage drift')
    # The published SHA of this generation cannot be part of the bytes it signs.
    boundary = {}
    for name in JOURNALS:
        path = job/name
        with path.open('ab') as stream:
            os.fsync(stream.fileno())
        boundary[name] = (path.stat().st_size, sha(path))
    state = dict(schema='amhf.r32.full.state/1', binding=binding, schedule=schedule,
                 update=step, cursor=progress['cursor'], progress=progress, ledger=ledger,
                 model=session.model.state_dict(), optimizer=session.optimizer.state_dict(),
                 scheduler=scheduler.state_dict(), rng=capture_rng(session.device), journals=boundary,
                 identity=session.identity, deadline=deadline, remaining_s=max(0., deadline-time.time()),
                 attempt=os.environ.get('AMHF_FULL_ATTEMPT_ID'), attempts=int(os.getenv('AMHF_FULL_ATTEMPT','1')),
                 recovery_log='RECOVERY_HISTORY.jsonl', evaluated=evaluated)
    _adamw_groups(state['optimizer'], scheduler, session)
    target = job/f'boundary-{step:06d}-{uuid.uuid4().hex}.pt'
    with target.open('xb') as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    saved = torch.load(target, map_location='cpu', weights_only=True)
    verify_state(saved, state)
    ref = dict(file=target.name, sha256=sha(target), update=step, cursor=progress['cursor'], timestamp=time.time())
    manifest = job/MANIFEST
    previous = read(manifest) if manifest.exists() else {}
    if previous:
        ref['previous'] = {k: v for k, v in previous.items() if k != 'previous'}
    atomic(manifest, ref)
    if evaluated:
        progress['frozen'][str(step)] = ref['sha256']
        publish(job, ref, f'evaluated-{step:06d}.pt')
    project(job, ref, state)
    emit(job/'BOUNDARIES.jsonl', ref)
    return ref


def restore_tensors(state, session, scheduler):
    session.model.load_state_dict(state['model'], strict=True)
    session.optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    restore_rng(state['rng'], session.device)
    _adamw_groups(state['optimizer'], scheduler, session)
    for name, live in [('model', session.model.state_dict()), ('optimizer', session.optimizer.state_dict()),
                       ('scheduler', scheduler.state_dict()), ('rng', capture_rng(session.device))]:
        verify_state(state[name], live)


def recover(job, session, scheduler, binding, schedule, deadline):
    manifest = job/MANIFEST
    if not manifest.exists():
        if (job/'TRAINING_READY.json').exists() or (job/'last.pt').exists():
            raise ValueError('Missing durable manifest')
        return None
    current = read(manifest)
    ref = current
    source = job/ref['file']
    if not source.is_file() or sha(source) != ref['sha256']:
        if (job/'last.pt').is_file() and sha(job/'last.pt') == ref['sha256']:
            publish(job, dict(ref, file='last.pt'), source.name)
        else:
            ref = current['previous']
            source = job/ref['file']
            if sha(source) != ref['sha256']:
                raise ValueError('Both recovery boundaries failed integrity')
    state = torch.load(source, map_location='cpu', weights_only=True)
    p, ledger = state['progress'], state['ledger']
    step = state['update']
    if (state['schema'] != 'amhf.r32.full.state/1' or state['binding'] != binding
            or state['schedule'] != schedule or state['deadline'] != deadline
            or state['identity'] != session.identity or step != ref['update']
            or state['cursor'] != p['cursor'] or p['cursor'] != step+p['skips']
            or step != state['scheduler']['updates'] or ledger['presentations'] != 8*step
            or ledger['unique_recipe_count'] != 8*step or ledger['repeats']):
        raise ValueError('Invalid recovery identity or position')
    for name, (size, digest) in state['journals'].items():
        with (job/name).open('rb') as f:
            if hashlib.sha256(f.read(size)).hexdigest() != digest:
                raise ValueError('Committed journal changed')
    restore_tensors(state, session, scheduler)
    if ref != current:
        emit(job/'ROLLBACK.jsonl', dict(failed=current, restored=ref))
        atomic(manifest, ref)
    for name, (size, _) in state['journals'].items():
        with (job/name).open('r+b') as f:
            f.seek(size)
            if extra := f.read():
                (job/(name+'.uncommitted-'+uuid.uuid4().hex)).write_bytes(extra)
                f.truncate(size)
    if state['evaluated']:
        p['frozen'][str(step)] = ref['sha256']
        publish(job, ref, f'evaluated-{step:06d}.pt')
    project(job, ref, state)
    return p, ledger, ref


def add_rows(ledger, actual, update):
    if len(actual) != 8*(update-ledger['presentations']//8):
        raise ValueError('Incomplete update coverage')
    new, count, repeats = hp_coverage._apply(ledger, actual)
    if repeats or count != len(actual):
        raise ValueError('Repeated recipe')
    return new
