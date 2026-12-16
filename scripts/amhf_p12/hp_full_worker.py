"""Supervised full training on the existing fused production gradient route."""
import math
import os
from pathlib import Path
import shutil
import statistics
import sys
import time
import traceback

import psutil
import torch

from scripts.amhf_p12 import hp_coverage, hp_full_step as step, hp_full_eval as evaluation
from scripts.amhf_p12 import hp_r3_campaign as c, hp_r32_launch as pilot, hp_r32_amp_contract as amp
from scripts.amhf_p12.hp_full_checkpoint import (atomic, emit, read, recover, snapshot, add_rows,
                                                  JOURNALS)
from scripts.amhf_p12.hp_full_launch import authorize, inputs
from scripts.amhf_p12.hp_r3_fused_graph import fused_graph_evaluation
from scripts.amhf_p12.hp_schedule import CommittedCoverage, CoverageGatedAdaptivePlateau, CoveragePlateauConfig
from scripts.amhf_p12.sparse_train import capture_rng, restore_rng, NonfiniteTraining


class Halt(Exception):
    pass


def scheduler_for(session, config):
    return CoverageGatedAdaptivePlateau(session.optimizer, CoveragePlateauConfig(**config),
        group_lr_scales=[g['lr_multiplier'] for g in session.optimizer_config['groups']])


def choose(p, result):
    i = result['update']
    score = result['ranking']['raw']['600']['coverage']['mean']
    best = p['best']
    if not i:
        p.update(initial_score=result['score'], initial_coverage=score)
    if not i or result['rank'] < p['lowest']:
        best['best_mechanical'], p['lowest'] = i, result['rank']
    if not i or score > p['highest']:
        best['best_ranking'], p['highest'] = i, score
    if (i and result['passed'] and p['last_pass'] and score >= p['initial_coverage']
            and result['coverage_gate']):
        if 'best' not in best or result['rank'] < p['accepted']:
            best['best'], p['accepted'] = i, result['rank']
    p['last_pass'] = result['passed']
    p['drift'] = p.get('drift', 0)+1 if result['score'] > 1.10*p['initial_score'] else 0
    p['evaluated'] = i
    p['latest'] = result
    p['max_eval_s'] = max(p.get('max_eval_s', 0.), result['seconds'])


class Worker:
    def __init__(self, job, binding):
        self.job, self.binding = job, binding
        self.attempt = os.environ['AMHF_FULL_ATTEMPT_ID']
        self.deadline = float(os.environ['AMHF_FULL_DEADLINE'])
        self.mono_end = time.monotonic()+self.deadline-time.time()
        self.scheduler = None
        self.ref = {}
        self.pending = []
        self.ready = None
        self.p = {}
        self.last_save = time.monotonic()
        self.last_phase = None

    @property
    def i(self):
        return self.scheduler.updates if self.scheduler else 0

    def left(self):
        return min(self.deadline-time.time(), self.mono_end-time.monotonic())

    def beat(self, phase, operator=None, *, check=True):
        job = self.job
        tick = dict(timestamp=time.time(), phase=phase, pid=os.getpid(), attempt_id=self.attempt,
                    update=self.i, durable=self.ref.get('update', 0), operator=operator,
                    timeout_s=900 if phase != 'RUNNING' else max(120, 10*self.p.get('max_step_s', 30)),
                    checkpoint_time=self.ref.get('timestamp'), remaining_s=self.left(),
                    gpu_bytes=torch.cuda.memory_allocated() if torch.cuda.is_initialized() else None,
                    preparing=phase in ('PREFLIGHT','PREPARING','PREPARING_DATA'),
                    cursor=self.p.get('cursor'), skipped=self.p.get('skips'), presentations=8*self.ref.get('update',0))
        atomic(job/'HEARTBEAT.json', tick)
        if self.last_phase != phase:
            emit(job/'TRANSITIONS.jsonl', dict(tick, reason='worker phase', artifact='HEARTBEAT.json'))
            self.last_phase = phase
        if check:
            self.guard()

    def guard(self, margin=0):
        if (self.job/'STOP').exists() or (self.job.parent/'STOP').exists():
            raise Halt('USER_STOPPED')
        signal = self.job/'WORKER_STOP.json'
        if signal.exists():
            msg = read(signal)
            if msg['attempt_id'] == self.attempt:
                raise Halt({'USER_STOP':'USER_STOPPED', 'WATCHDOG_TIMEOUT':'WATCHDOG_TIMEOUT',
                            'TIME_BUDGET_EXHAUSTED':'TIME_BUDGET_EXHAUSTED'}[msg['reason']])
        if self.left() <= margin:
            raise Halt('TIME_BUDGET_EXHAUSTED')

    def authorize_run(self):
        return authorize(self.job, self.binding)

    def setup(self):
        from scripts.amhf_p12 import hp_full_bank
        self.beat('PREPARING')
        config, receipt = self.authorize_run()
        self.config = config
        if receipt['deadline'] != self.deadline:
            raise PermissionError('Different supervisor clock')
        self.provider = config['pins']['shared_gpu_lock_provider']
        c.validate_lease(self.provider)
        self.beat('PREFLIGHT')
        self.request_hash = c.sha(self.job/'CAMPAIGN_CONTRACT.json')
        paths = inputs(self.job.parent)
        _, order, historical_warm, self.historical = pilot.archive(Path(config['archive']))
        self.warm = read(paths['zero'])
        pilot.check_rows(self.warm, historical_warm)
        self.panel = read(paths['panel'])['panel']
        self.excluded = {r['parent_id'] for r in self.warm+self.panel}
        self.plan = hp_full_bank.load(paths['bank'])
        self.plan_hash = config['inputs']['bank']
        audit = read(paths['audit'])
        if (audit['pins']['schedule']['sha256'] != self.plan_hash or len(self.plan) != audit['planned_updates']
                or len(self.excluded) != 184 or audit['pins']['dataset'] != config['pins']['bank']
                or audit['pins']['implementation']['sha256'] != c.sha(hp_full_bank.__file__)
                or audit['seeds']['seed'] != config['sampler_seed']):
            raise ValueError('Schedule, audit or split mismatch')
        if any(self.excluded.intersection(m['parents']) for u in self.plan for m in u):
            raise ValueError('Monitor contamination')
        self.beat('PREPARING_DATA')
        self.session = s = amp.prepare(paths['spec'], read(paths['request']), order)
        ref = read(paths['reference'])
        # New git tree and revision only. All other fields, including every lower-level hash, must match.
        expected = dict(ref, head=config['head'], route=dict(ref['route'], git_tree=config['tree'],
                                                              revision=s.identity['route']['revision']))
        pilot._equal(s.identity, expected, 'Changed amplitude route or physical representation')
        pilot.verify_weights(s)
        self.scheduler = scheduler_for(s, config['scheduler'])
        atomic(self.job/'ENVIRONMENT.json', dict(identity=s.identity, python=sys.version, cpu=psutil.cpu_count(),
               physical_cpu=psutil.cpu_count(logical=False), ram=psutil.virtual_memory()._asdict(),
               gpu=torch.cuda.get_device_name(), vram=torch.cuda.mem_get_info(), free=shutil.disk_usage(self.job).free))
        self.ledger = hp_coverage._empty_committed()
        self.p = dict(cursor=0, skips=0, best={}, frozen={}, evaluated=-1, max_step_s=0., pending_eval=False)

    def save(self, evaluated=False):
        self.beat('CHECKPOINTING', check=False)
        start = time.monotonic()
        self.ledger = add_rows(self.ledger, self.pending, self.i)
        self.ref = snapshot(self.job, self.session, self.scheduler, self.p, self.ledger,
                            self.binding, self.plan_hash, self.deadline, evaluated=evaluated)
        self.pending.clear()
        self.last_save = time.monotonic()
        elapsed = self.last_save-start
        self.status('CHECKPOINTING', checkpoint_s=elapsed)
        return elapsed

    def status(self, phase, **extra):
        cmt = self.ledger
        atomic(self.job/'CAMPAIGN_STATE.json', dict(
            timestamp=time.time(), phase=phase, update=self.i, durable=self.ref.get('update',0),
            presentations=cmt['presentations'], unique_recipes=cmt['unique_recipe_count'],
            unique_parents=len(cmt['parents']), operators=len(cmt['categories']['operators']['presentations']),
            lr=self.scheduler.get_last_lr(), best=self.p['best'], candidate_cursor=self.p['cursor'],
            rejects=self.p['skips'], remaining_s=self.left(), cap=self.p.get('cap'), **extra))

    def monitor(self, terminal=False):
        self.beat('EVALUATING')
        s, p, i = self.session, self.p, self.i
        rng = capture_rng(s.device)
        result, details = evaluation.evaluate(s, self.warm, self.historical, self.panel, i,
                                               lambda g: self.beat('EVALUATING', g))
        restore_rng(rng, s.device)
        atomic(self.job/f'control-{i:06d}.json', details)
        if i:
            coverage = CommittedCoverage(i, self.ledger['presentations'], len(self.ledger['parents']),
                                         len(self.ledger['categories']['operators']['presentations']))
            # Plateau feedback is diagnostic. Selection separately requires the complete paired veto chain.
            result['coverage_gate'] = self.scheduler._gate(coverage)
            result['plateau'] = self.scheduler.observe(result['score'], coverage, result['coverage_gate'],
                                                        rank=result['rank'], is_terminal=terminal)
        else:
            result['coverage_gate'] = False
            atomic(self.job/'INITIAL_EVALUATION.json', result)
        choose(p, result)
        p['pending_eval'] = False
        emit(self.job/JOURNALS[1], result)
        self.save(evaluated=True)
        if p['drift'] >= 3:
            raise ArithmeticError('Sustained mechanical degradation')

    def initialize(self):
        job, p, s = self.job, self.p, self.session
        restored = recover(job, s, self.scheduler, self.binding, self.plan_hash, self.deadline)
        if restored is None:
            if os.environ['AMHF_FULL_RESUME'] != '0':
                raise PermissionError('Missing required checkpoint on a technical resume')
            for name in JOURNALS:
                path = job/name
                if path.exists():
                    os.rename(path, job/(name+'.partial-'+self.attempt))
            self.monitor()
        else:
            self.p, self.ledger, self.ref = restored
        p = self.p
        if 'cap' not in p:
            self.beat('CALIBRATING')
            rng = capture_rng(s.device)
            report = step.qualify(s, self.plan, self.excluded, lambda g: self.beat('CALIBRATING',g))
            restore_rng(rng, s.device)
            pilot.verify_weights(s)
            times = [r['elapsed_s'] for r in report['gradient_equivalence']]
            p['max_step_s'] = max(times)
            rate = statistics.median(times)
            p['cap'] = min(len(self.plan), math.ceil(self.left()/(.65*rate)))
            report.update(cap=p['cap'], median_s=rate, max_step_s=max(times),
                          estimated_steps=int(self.left()/(rate+p['max_eval_s']/256)),
                          warmup_updates=self.scheduler.config.warmup_updates)
            atomic(job/'CALIBRATION.json', report)
            report['checkpoint_s'] = self.save()
            atomic(job/'CALIBRATION.json', report)
            self.p, self.ledger, self.ref = recover(job, s, self.scheduler, self.binding,
                                                  self.plan_hash, self.deadline)
        self.ready = dict(binding=self.binding, cap=self.p['cap'], zero=c.sha(job/'INITIAL_EVALUATION.json'),
                          calibration=c.sha(job/'CALIBRATION.json'), deadline=self.deadline,
                          schedule=self.plan_hash, status='READY', real_updates_at_start=0)
        if (job/'TRAINING_READY.json').exists():
            pilot._equal(read(job/'TRAINING_READY.json'), self.ready, 'Changed technical qualification')
        else:
            if self.i:
                raise PermissionError('No initial readiness for resume')
            atomic(job/'TRAINING_READY.json', self.ready)
        self.ready_sha = c.sha(job/'TRAINING_READY.json')
        self.beat('READY')
        self.status('READY')
        if self.p['pending_eval']:
            self.monitor(terminal=self.p['pending_eval']=='terminal')
        if self.p['drift'] >= 3:
            raise ArithmeticError('Sustained mechanical degradation')

    def reserve(self):
        return max(180., 1.35*self.p['max_eval_s']+60.)

    def commit_step(self, stats):
        s = self.session
        step.clip(s, stats, self.config['optimizer']['clip_norm'])
        stats['lr'] = self.scheduler.get_last_lr()
        stats['reductions'] = self.scheduler.reductions
        if (self.i >= self.p['cap'] or self.p['cursor'] != self.i+self.p['skips']
                or c.sha(self.job/'TRAINING_READY.json') != self.ready_sha
                or c.sha(self.job/'CAMPAIGN_CONTRACT.json') != self.request_hash
                or c.sha(self.job/'OWNER_AUTHORIZATION.json') != self.binding):
            raise PermissionError('Invalid update boundary')
        c.validate_lease(self.provider)
        begin = step.stamp()
        self.guard(self.reserve()+5.)
        s.optimizer.step()
        stats['optimizer_s'] = step.stamp()-begin
        if not bool(torch.stack([torch.isfinite(p).all() for p in s.model.parameters()]).all()):
            raise FloatingPointError('Nonfinite parameter after AdamW')
        self.scheduler.step()

    def train(self):
        p, job = self.p, self.job
        while self.i < p['cap'] and p['cursor'] < len(self.plan):
            if self.scheduler.stop_reason:
                return 'EARLY_STOPPED', self.scheduler.stop_reason
            if self.scheduler.terminal_coverage is not None:
                return 'TIME_BUDGET_EXHAUSTED', 'restored terminal evaluation'
            self.guard(self.reserve()+max(30., 2*p['max_step_s']))
            index = p['cursor']
            planned = self.plan[index]
            start = time.monotonic()
            actual, stats = step.measure(self.session, planned, self.excluded,
                                         lambda g: self.beat('RUNNING', g))
            if actual is None:
                emit(job/JOURNALS[2], dict(stats, cursor=index, update=self.i, attempt=self.attempt))
                p['skips'] += 1
            else:
                self.commit_step(stats)
                duration = time.monotonic()-start
                p['max_step_s'] = max(p['max_step_s'], duration)
                self.pending.extend(actual)
                emit(job/JOURNALS[0], dict(stats, update=self.i, cursor=index, attempt=self.attempt,
                     timestamp=time.time(), duration_s=duration, operator=planned[0]['loader'],
                     recipes=[r['recipe_id'] for r in actual], parents=[r['parent_id'] for r in actual]))
            p['cursor'] += 1
            due = actual is not None and self.i % 256 == 0
            if due or self.i-self.ref['update'] >= 32 or time.monotonic()-self.last_save >= 180:
                p['pending_eval'] = 'scheduled' if due else False
                self.save()
            if due:
                self.monitor()
            self.status('RUNNING', loss=stats.get('loss'))
        return 'COMPLETED', 'update limit' if self.i >= p['cap'] else 'TRAIN pass exhausted'

    def finish(self, status, reason):
        if not self.ready or status == 'WATCHDOG_TIMEOUT':
            return status, reason
        p = self.p
        if self.pending or p['cursor'] != self.ref.get('cursor'):
            self.save()
        if (status in ('COMPLETED', 'TIME_BUDGET_EXHAUSTED') and p['evaluated'] != self.i
                and self.left() > p['max_eval_s']+30):
            p['pending_eval'] = 'scheduled' if self.i % 256 == 0 else 'terminal'
            self.save()
            self.monitor(terminal=p['pending_eval']=='terminal')
        atomic(self.job/'FINAL_EVALUATION.json', dict(
            last_update=self.i, last_evaluated=p['evaluated'], result=p['latest'], best=p['best'],
            selection='ADVISORY_ONLY' if 'best' in p['best'] else 'HOLD', promotion=False,
            candidate='best.pt' if 'best' in p['best'] else None, skipped=p['skips']))
        self.status(status)
        self.beat(status, check=False)
        return status, reason

    def run(self):
        try:
            self.setup()
            with c.production_gradient_route(self.session.model), fused_graph_evaluation():
                try:
                    self.initialize()
                    result = self.train()
                except Halt as e:
                    result = str(e), 'budget or stop request'
                return self.finish(*result)
        except Halt as e:
            return str(e), 'stop during setup or evaluation'


def classify(exc):
    if isinstance(exc, (ArithmeticError, NonfiniteTraining)):
        return 'NUMERICAL_FAILURE', type(exc).__name__
    if isinstance(exc, (torch.cuda.OutOfMemoryError, MemoryError)):
        return 'RETRYABLE_FAILURE', 'CUDA_OOM'
    if isinstance(exc, OSError) and getattr(exc, 'winerror', None) in (32, 33, 121):
        return 'RETRYABLE_FAILURE', 'TEMPORARY_IO'
    if isinstance(exc, RuntimeError) and 'cuda error: devices are busy or unavailable' in str(exc).lower():
        return 'RETRYABLE_FAILURE', 'TEMPORARY_CUDA'
    return 'UNRECOVERABLE_FAILURE', type(exc).__name__


def main(worker_type=Worker):
    job = Path(sys.argv[1]).resolve()
    worker = worker_type(job, sys.argv[2])
    try:
        status, reason = worker.run()
        if status == 'WATCHDOG_TIMEOUT':
            status, reason = 'RETRYABLE_FAILURE', status
    except Exception as exc:
        status, reason = classify(exc)
        traceback.print_exc()
        emit(job/'ERRORS.jsonl', dict(timestamp=time.time(), attempt=worker.attempt, status=status,
                                      reason=reason, error=str(exc), trace=traceback.format_exc()))
    atomic(job/'WORKER_RESULT.json', dict(pid=os.getpid(), timestamp=time.time(), attempt_id=worker.attempt,
           status=status, reason=reason, update=worker.i, durable=worker.ref.get('update', 0)))
    return 1 if 'FAILURE' in status else 0


if __name__ == '__main__':
    sys.exit(main())
