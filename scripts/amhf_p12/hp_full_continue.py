"""Single-use continuation from the verified owner stop. No reset of the old clock."""
import argparse
import os
from pathlib import Path
import shutil
import sys
import time

from scripts.amhf_p12 import hp_full_checkpoint as cp, hp_full_launch as base
from scripts.amhf_p12 import hp_r3_campaign as c, hp_r32_launch as pilot

DURATION = 1146
STEP = 6415
CURSOR = 6682
SCHEMA = 'amhf.r32.continuation/1'
ACTION = 'CONTINUE_ONE_R32_6415_INCLUDING_CONTROL'
NAME = 'amhf-resume-6415-20261216'
PARENT = 'amhf-10h-20261215'
BASE_HEAD = '8142b13c4361f0b9739674f33f272f943f78e8a5'
ALLOWED = {'scripts/amhf_p12/hp_full_'+name+'.py' for name in
           ('worker', 'continue', 'checkpoint', 'supervisor')} | {'tests/world/test_hp_full_continue.py'}


def validate_stop(terminal, manifest, owner, launch):
    if (terminal['status'] != 'USER_STOPPED' or terminal['exit_code'] != 0
            or terminal['worker_result']['status'] != 'USER_STOPPED'
            or not terminal['checkpoint']['verified'] or terminal['checkpoint']['previous']
            or not terminal['update'] == terminal['durable'] == manifest['update'] == STEP
            or manifest['cursor'] != CURSOR or terminal['checkpoint']['sha256'] != manifest['sha256']
            or not owner['expires'] == terminal['deadline'] == launch['deadline'] == launch['start']+base.DURATION
            or not launch['start'] < terminal['timestamp'] <= launch['deadline']-DURATION):
        raise PermissionError('Not the stopped, verified predecessor or insufficient original allowance')


def contract(root, head):
    if root.name != NAME or set(c.git('diff', '--name-only', BASE_HEAD, head).splitlines()) != ALLOWED:
        raise PermissionError('Unexpected continuation path or dependency')
    old = root.parent/PARENT/'run'
    lineage = cp.read(root/'PARENT.json')
    pinned = lambda name: pilot._pinned(old/name, lineage[name])
    previous = pinned('CAMPAIGN_CONTRACT.json')
    terminal, manifest = pinned('TERMINAL.json'), pinned(cp.MANIFEST)
    owner, launch = pinned('OWNER_AUTHORIZATION.json'), pinned('LAUNCH.json')
    validate_stop(terminal, manifest, owner, launch)
    if (previous['head'] != BASE_HEAD or previous['schema'] != base.SCHEMA
            or owner['request_sha256'] != lineage['CAMPAIGN_CONTRACT.json']
            or owner['launch_sha256'] != lineage['LAUNCH.json']
            or owner['action'] != base.ACTION or owner['source_sha256'] != previous['inputs']['owner']
            or not pinned('POWER_GUARD_RECEIPT.json')['released']
            or not manifest['sha256'] == c.sha(old/'last.pt') == c.sha(old/manifest['file'])
            or pinned('TRAINING_READY.json')['binding'] != lineage['OWNER_AUTHORIZATION.json']):
        raise PermissionError('Wrong parent identity')
    config = base.contract(root, Path(previous['archive']), head)
    for k in previous.keys()-{'tree', 'head', 'inputs'}:
        pilot._equal(previous[k], config[k], 'Incompatible parent '+k)
    for k in previous['inputs'].keys()-{'owner', 'tests'}:
        if previous['inputs'][k] != config['inputs'][k]:
            raise PermissionError('Changed parent input '+k)
    config.update(schema=SCHEMA, action=ACTION, deadline_s=DURATION, parent=lineage,
                  start_update=STEP, start_cursor=CURSOR, start_checkpoint=manifest['sha256'],
                  cap='inherit parent pass and cap, no step without final evaluation reserve',
                  qualification='exact parent tensor and journal continuity, original zero and calibration')
    return config


def check_clock(job, config, owner, receipt, now):
    if (job != Path(config['pins']['prepared']['path']).resolve().parents[3]/NAME/'run'
            or owner['action'] != ACTION or config['schema'] != SCHEMA or config['action'] != ACTION
            or owner['source_sha256'] != config['inputs']['owner'] or owner['starts'] != 1
            or receipt['seconds'] != DURATION or config['deadline_s'] != DURATION
            or receipt['deadline'] != receipt['start']+DURATION or owner['valid_from'] != receipt['start']
            or owner['expires'] != receipt['deadline'] or not owner['valid_from'] <= now < owner['expires']):
        raise PermissionError('Invalid continuation or clock')


def authorize(job, digest):
    owner = pilot._pinned(job/'OWNER_AUTHORIZATION.json', digest)
    receipt = pilot._pinned(job/'LAUNCH.json', owner['launch_sha256'])
    config = pilot._pinned(job/'CAMPAIGN_CONTRACT.json', owner['request_sha256'])
    check_clock(job, config, owner, receipt, time.time())
    pilot._equal(contract(job.parent, config['head']), config, 'Changed continuation')
    return config, receipt


def check_state(state, config, old, identity):
    parent = config['parent']
    p = state['progress']
    predecessor = pilot._pinned(old/'CAMPAIGN_CONTRACT.json', parent['CAMPAIGN_CONTRACT.json'])
    prior = pilot._pinned(old/'ENVIRONMENT.json', parent['ENVIRONMENT.json'])['identity']
    pilot._equal(state['identity'], prior, 'Wrong predecessor environment')
    if prior['head'] != BASE_HEAD or prior['route']['git_tree'] != predecessor['tree']:
        raise ValueError('Predecessor code identity')
    expected = dict(prior, head=config['head'], route=dict(
        prior['route'], git_tree=config['tree'], revision=identity['route']['revision']))
    pilot._equal(identity, expected, 'Changed runtime or solver')
    ready = pilot._pinned(old/'TRAINING_READY.json', parent['TRAINING_READY.json'])
    if (state['schema'] != 'amhf.r32.full.state/1' or state['binding'] != parent['OWNER_AUTHORIZATION.json']
            or state['deadline'] != ready['deadline'] or not state['schedule'] == ready['schedule'] == config['inputs']['bank']
            or p['cap'] != ready['cap'] or not state['update'] == state['scheduler']['updates'] == STEP
            or not state['cursor'] == p['cursor'] == STEP+p['skips'] == CURSOR
            or state['ledger']['presentations'] != 8*STEP or state['ledger']['unique_recipe_count'] != 8*STEP
            or state['ledger']['repeats'] or p['drift'] >= 3 or p['evaluated'] != 6400 or p['pending_eval']
            or set(state['journals']) != set(cp.JOURNALS)):
        raise ValueError('Incorrect cursor, binding or numerical stop')
    return ready


def copy_checked(source, dest, digest, size=None):
    if (size is not None and source.stat().st_size != size) or c.sha(source) != digest:
        raise ValueError('Source changed '+source.name)
    shutil.copyfile(source, dest)
    if c.sha(dest) != digest:
        raise ValueError('Copy changed '+source.name)


def import_parent(worker):
    import torch

    job, config = worker.job, worker.config
    old = job.parent.parent/PARENT/'run'
    with (old/'last.pt').open('rb') as f:
        import hashlib
        if hashlib.file_digest(f, 'sha256').hexdigest() != config['start_checkpoint']:
            raise ValueError('Wrong parent checkpoint')
        f.seek(0)
        state = torch.load(f, weights_only=True, map_location='cpu')
    ready = check_state(state, config, old, worker.session.identity)
    for name, (size, digest) in state['journals'].items():
        copy_checked(old/name, job/name, digest, size)
    for name, key in [('INITIAL_EVALUATION.json', 'zero'), ('CALIBRATION.json', 'calibration')]:
        copy_checked(old/name, job/name, ready[key])
    for key, digest in state['progress']['frozen'].items():
        name = f'evaluated-{int(key):06d}.pt'
        copy_checked(old/name, job/name, digest)
        name = f'control-{int(key):06d}.json'
        copy_checked(old/name, job/name, config['parent'][name])
    cp.restore_tensors(state, worker.session, worker.scheduler)
    worker.p, worker.ledger = state['progress'], state['ledger']
    worker.save()
    entry = torch.load(job/worker.ref['file'], weights_only=True, map_location='cpu')
    for key in ('model', 'optimizer', 'scheduler', 'rng', 'progress', 'ledger', 'journals', 'schedule', 'cursor'):
        cp.verify_state(entry[key], state[key], key)
    cp.atomic(job/'CONTINUITY.json', dict(source=config['start_checkpoint'], snapshot=worker.ref,
              update=STEP, cursor=CURSOR, optimizer_states=len(state['optimizer']['state']),
              checks=['model', 'optimizer', 'scheduler', 'rng', 'progress', 'ledger', 'journals', 'schedule', 'cursor']))

def run_worker():
    from scripts.amhf_p12 import hp_full_worker as work

    class Continuation(work.Worker):
        def authorize_run(self):
            return authorize(self.job, self.binding)

        def initialize(self):
            job = self.job
            if not (job/cp.MANIFEST).exists():
                if os.environ['AMHF_FULL_RESUME'] != '0' or (job/'CONTINUITY.json').exists():
                    raise PermissionError('Missing continuation checkpoint')
                import_parent(self)
            restored = cp.recover(job, self.session, self.scheduler, self.binding, self.plan_hash, self.deadline)
            self.p, self.ledger, self.ref = restored
            original = cp.read(job/'CONTINUITY.json')
            if (self.i < STEP or self.p['cursor'] < CURSOR or self.p['drift'] >= 3
                    or original['source'] != self.config['start_checkpoint'] or original['update'] != STEP):
                raise ValueError('Continuation integrity')
            expected = pilot._pinned(job.parent.parent/PARENT/'run'/'TRAINING_READY.json',
                                     self.config['parent']['TRAINING_READY.json'])
            if (c.sha(job/'INITIAL_EVALUATION.json') != expected['zero']
                    or c.sha(job/'CALIBRATION.json') != expected['calibration'] or self.p['cap'] != expected['cap']):
                raise ValueError('Changed calibration')
            ready = dict(expected, binding=self.binding, deadline=self.deadline, real_updates_at_start=STEP,
                         continuity=c.sha(job/'CONTINUITY.json'))
            path = job/'TRAINING_READY.json'
            if path.exists():
                pilot._equal(cp.read(path), ready, 'Invalid continuation readiness')
            elif self.i == STEP:
                cp.atomic(path, ready)
            else:
                raise PermissionError('Missing continuation readiness')
            self.ready, self.ready_sha = ready, c.sha(path)
            self.beat('READY')
            self.status('READY')
            if self.p['pending_eval']:
                self.monitor(terminal=self.p['pending_eval'] == 'terminal')

    return work.main(Continuation)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--root', type=Path, required=True)
    for name in ('head', 'owner-sha256', 'contract-sha256'):
        parser.add_argument('--'+name, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    job = root/'run'
    config = contract(root, args.head)
    if (args.owner_sha256 != config['inputs']['owner'] or (root/'STOP').exists()
            or shutil.disk_usage(root).free < 35*1024**3
            or job != Path(config['pins']['prepared']['path']).resolve().parents[3]/NAME/'run'):
        raise PermissionError('Owner, path, stop or storage precondition')
    pilot._equal(config, pilot._pinned(root/'REQUEST.json', args.contract_sha256), 'Changed request')
    job.mkdir()
    start = time.time()
    copy_checked(root/'REQUEST.json', job/'CAMPAIGN_CONTRACT.json', args.contract_sha256)
    cp.atomic(job/'LAUNCH.json', dict(start=start, deadline=start+DURATION, seconds=DURATION,
                                     argv=sys.argv, python=sys.executable, cwd=str(c.ROOT)))
    cp.atomic(job/'OWNER_AUTHORIZATION.json', dict(
        action=ACTION, source='direct owner reply, selected answer UTF-8 bytes, unsigned',
        request_sha256=args.contract_sha256, source_sha256=args.owner_sha256, starts=1,
        launch_sha256=c.sha(job/'LAUNCH.json'), valid_from=start, expires=start+DURATION))
    digest = c.sha(job/'OWNER_AUTHORIZATION.json')
    config, receipt = authorize(job, digest)
    from scripts.amhf_p12.hp_full_supervisor import supervise
    norm = config['pins']['normalization']
    os.environ.update(AMHF_R3_NORMALIZATION_LIBRARY=norm['path'], AMHF_R3_NORMALIZATION_SHA256=norm['sha256'],
                      AMHF_NATIVE_GPU_TESTS='1', PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1')
    command = [sys.executable, '-B', '-u', '-m', 'scripts.amhf_p12.hp_full_continue', str(job), digest, 'worker']
    cp.atomic(job/'RESUME.json', dict(status='PREPARING', program='LAUNCH.json', inputs='CAMPAIGN_CONTRACT.json',
              run_id=SCHEMA, process=os.getpid(), result_paths=['TERMINAL.json', 'FINAL_EVALUATION.json'],
              next_action='Read terminal receipt on exit. Never reissue.', llm_usage=None))
    result = supervise(job, config['pins']['shared_gpu_lock_provider'], command, receipt['deadline'],
                       initial_update=STEP)
    print(result, flush=True)
    cp.atomic(job/'RESUME.json', dict(cp.read(job/'RESUME.json'), status=result['status'], event='supervisor_exit',
              checkpoint=cp.MANIFEST, next_action='Verify the continuation and the cumulative journals.'))
    return 0 if result['status'] in {'COMPLETED', 'TIME_BUDGET_EXHAUSTED', 'EARLY_STOPPED', 'USER_STOPPED'} else 1


if __name__ == '__main__':
    sys.exit(run_worker() if len(sys.argv) == 4 and sys.argv[-1] == 'worker' else main())
