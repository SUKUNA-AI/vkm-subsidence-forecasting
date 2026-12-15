"""Fault injection only in pytest's private CPU directory."""
import random
from types import SimpleNamespace
import time

import numpy as np
import pytest

torch = pytest.importorskip('torch')
from scripts.amhf_p12 import hp_full_checkpoint as cp, hp_full_worker as work, hp_coverage
from scripts.amhf_p12.hp_schedule import CommittedCoverage


def setup_state():
    model = torch.nn.Linear(3, 1)
    names = [name for name, _ in model.named_parameters()]
    opt = torch.optim.AdamW([dict(params=list(model.parameters()), param_names=names)], lr=2e-4)
    cfg = dict(groups=[dict(parameters=names, lr_multiplier=1.)])
    s = SimpleNamespace(model=model, optimizer=opt, optimizer_config=cfg, identity={'test':1},
                        device=torch.device('cpu'))
    schedule = work.scheduler_for(s, dict(warmup_updates=0, min_unique_parents=1, min_operator_links=1,
                                         min_presentations=8, patience_checks=1, evaluation_interval=8))
    return s, schedule


def update(s, schedule, ledger, p):
    s.optimizer.zero_grad(set_to_none=True)
    s.model(torch.randn(1, 3)).square().sum().backward()
    s.optimizer.step()
    schedule.step()
    n = schedule.updates
    schedule.observe(1., CommittedCoverage(n, 8*n, n, 1), True, rank=[1., 1., 1., 1.])
    p['cursor'] += 1
    rows = [dict(recipe_id=f'{n}-{i}', parent_id=str(n), operator_id='op', origin='src',
                 stage='0', rare_tags=[]) for i in range(8)]
    return cp.add_rows(ledger, rows, n)


def state():
    return dict(cursor=0, skips=0, best={'best_mechanical':0}, evaluated=0, frozen={})


def test_exact_recovery_previous_and_post_commit_repair(tmp_path):
    job = tmp_path
    p, ledger = state(), hp_coverage._empty_committed()
    s, lr = setup_state()
    keys = ('owner', 'order', 1000.)
    cp.snapshot(job, s, lr, p, ledger, *keys, evaluated=True)
    ledger = update(s, lr, ledger, p)
    cp.emit(job/cp.JOURNALS[0], {'first': True})
    first = cp.snapshot(job, s, lr, p, ledger, *keys)
    ledger = update(s, lr, ledger, p)
    assert lr.reductions == 1
    cp.emit(job/cp.JOURNALS[0], {'second': True})
    latest = cp.snapshot(job, s, lr, p, ledger, *keys)
    expected = torch.rand(3), np.random.rand(), random.random()
    (job/'RUNTIME_COVERAGE_LEDGER.json').unlink()
    cp.emit(job/cp.JOURNALS[0], {'uncommitted':True})
    for _ in range(2):
        restored, sched = setup_state()
        recovered, actual, ref = cp.recover(job, restored, sched, *keys)
        assert ref == latest and actual == ledger and recovered == p
        assert torch.equal(torch.rand(3), expected[0]) and (np.random.rand(), random.random()) == expected[1:]
        cp.verify_state(restored.optimizer.state_dict(), s.optimizer.state_dict())
        cp.verify_state(restored.model.state_dict(), s.model.state_dict())
        cp.verify_state(sched.state_dict(), lr.state_dict())
        assert len((job/cp.JOURNALS[0]).read_text().splitlines()) == 2
        assert cp.read(job/'RUNTIME_COVERAGE_LEDGER.json')['committed']['presentations'] == 16
    (job/latest['file']).write_bytes(b'broken')
    assert cp.recover(job, *setup_state(), *keys)[2]['update'] == 2
    (job/latest['file']).write_bytes(b'broken')
    (job/'last.pt').write_bytes(b'broken')
    old, prior, ref = cp.recover(job, *setup_state(), *keys)
    assert ref['file'] == first['file'] and old['cursor'] == 1 and prior['presentations'] == 8
    with pytest.raises(ValueError):
        cp.recover(job, *setup_state(), 'bad', 'order', 1000.)


def test_failed_atomic_publication_leaves_prior_prefix(tmp_path, monkeypatch):
    s, lr = setup_state()
    p, ledger = state(), hp_coverage._empty_committed()
    keys = ('owner', 'order', 1000.)
    ref = cp.snapshot(tmp_path, s, lr, p, ledger, *keys, evaluated=True)
    next_ledger = update(s, lr, ledger, p)
    with monkeypatch.context() as m:
        def fail(*args):
            raise OSError('injected')
        m.setattr(cp, 'atomic', fail)
        with pytest.raises(OSError):
            cp.snapshot(tmp_path, s, lr, p, next_ledger, *keys)
    assert cp.recover(tmp_path, *setup_state(), *keys)[2] == ref
    with pytest.raises(ValueError):
        cp.add_rows(next_ledger, [], 2)


def test_selection_requires_paired_veto_clearance():
    p = state()
    for i, passed, score in [(0,False,1.), (256,False,.5), (512,True,.6), (768,True,.7)]:
        work.choose(p, dict(update=i, passed=passed, coverage_gate=True, score=score, rank=[score], seconds=1.,
                            ranking={'raw':{'600':{'coverage':{'mean':.6+i/10000}}}}))
        assert ('best' in p['best']) == (i == 768)
    assert p['best'] == {'best_mechanical':256, 'best_ranking':768, 'best':768}


def test_numerical_stop_and_time_authority(tmp_path, monkeypatch):
    monkeypatch.setenv('AMHF_FULL_ATTEMPT_ID','test')
    monkeypatch.setenv('AMHF_FULL_DEADLINE',str(time.time()+4))
    worker = work.Worker(tmp_path,'binding')
    with pytest.raises(work.Halt, match='TIME_BUDGET_EXHAUSTED'):
        worker.guard(5)
    (tmp_path/'STOP').touch()
    with pytest.raises(work.Halt, match='USER_STOPPED'):
        worker.guard()
    for exc in (FloatingPointError('nan'), ArithmeticError('closure'), work.NonfiniteTraining('gradient')):
        assert work.classify(exc)[0] == 'NUMERICAL_FAILURE'
    assert work.classify(PermissionError('invalid owner'))[0] == 'UNRECOVERABLE_FAILURE'


def test_quarantine_cannot_mask_reanchoring_failure():
    from scripts.amhf_p12.hp_full_step import qualified_teacher
    assert qualified_teacher(torch.zeros(2, 2, dtype=torch.float64))
    assert not qualified_teacher(torch.tensor([[1e-10, 2e-10], [0., 0.]], dtype=torch.float64))
    with pytest.raises(ArithmeticError, match='Re-anchoring'):
        qualified_teacher(torch.tensor([[2e-10, 2e-10], [0., 2e-10]], dtype=torch.float64))
    with pytest.raises(FloatingPointError):
        qualified_teacher(torch.tensor([[2e-10, 2e-10], [0., float('nan')]], dtype=torch.float64))


def test_actual_ledger_has_focus_tags_and_monitor_exclusion():
    from scripts.amhf_p12.hp_full_step import rows_for
    def metadata(i):
        return dict(recipe_id=str(i), parent_id='p'+str(i), carrier='B10', origin='interface',
                    split='train', eligible_for_training=True, stage=0, stage_id='0',
                    stage_certificate=dict(resolved=True, original_closure_stage_relative=0., stage_rhs_norm=.1),
                    readback=dict(rhs_norm=2.))
    batch = SimpleNamespace(family=SimpleNamespace(sample_metadata=metadata, record={'operator_id':'A'}))
    micro = dict(indices=[0,1], recipes=['0','1'], parents=['p0','p1'], loader=1)
    rows = rows_for(batch, micro, set())
    assert rows[0]['rare_tags'] == ['interface_krylov','small_stage']
    with pytest.raises(ValueError):
        rows_for(batch, micro, {'p1'})
