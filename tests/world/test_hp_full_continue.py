"""Cross-contract checks use only CPU fixtures in isolated directories."""
import pytest

pytest.importorskip('torch')
from scripts.amhf_p12 import hp_full_continue as cont
from scripts.amhf_p12 import hp_full_supervisor as sup


def stopped():
    stamp = 36000.
    return (dict(status='USER_STOPPED', exit_code=0, worker_result=dict(status='USER_STOPPED'),
                 checkpoint=dict(verified=True, previous=False, sha256='digest'),
                 update=6415, durable=6415, deadline=stamp, timestamp=stamp-1146),
            dict(update=6415, cursor=6682, sha256='digest'), dict(expires=stamp), dict(start=0., deadline=stamp))


@pytest.mark.parametrize('which,key,value', [
    (0,'status','NUMERICAL_FAILURE'), (0,'timestamp',34854.1), (0,'durable',6414),
    (1,'cursor',6681), (1,'sha256','other'), (2,'expires',38000), (3,'start',10)])
def test_stop_and_total_budget(which, key, value):
    data = stopped()
    cont.validate_stop(*data)
    data[which][key] = value
    with pytest.raises(PermissionError):
        cont.validate_stop(*data)


def test_separate_window_cannot_restart_or_extend(tmp_path):
    prepared = tmp_path/'b'/'c'/'d'/'file'
    job = tmp_path/cont.NAME/'run'
    config = dict(action=cont.ACTION, schema=cont.SCHEMA, inputs={'owner':'x'}, deadline_s=1146,
                  pins={'prepared':{'path':str(prepared)}})
    owner = dict(action=cont.ACTION, source_sha256='x', valid_from=100., expires=1246., starts=1)
    receipt = dict(seconds=1146, start=100., deadline=1246.)
    cont.check_clock(job, config, owner, receipt, 100.)
    for invalid in [99., 1246., 1247.]:
        with pytest.raises(PermissionError):
            cont.check_clock(job, config, owner, receipt, invalid)
    with pytest.raises(PermissionError):
        cont.check_clock(job, config, dict(owner, starts=2), receipt, 200.)
    with pytest.raises(PermissionError):
        cont.check_clock(job, config, dict(owner, expires=1247.), dict(receipt, deadline=1247.), 200.)
    with pytest.raises(PermissionError):
        cont.check_clock(job.parent/'second', config, owner, receipt, 200.)


def test_only_exact_prefix_is_imported(tmp_path):
    src, dst = tmp_path/'old', tmp_path/'new'
    src.write_bytes(b'row\n')
    digest = cont.c.sha(src)
    cont.copy_checked(src, dst, digest, 4)
    for wrong in (b'ROW\n', b'row\nextra'):
        src.write_bytes(wrong)
        with pytest.raises(ValueError):
            cont.copy_checked(src, dst, digest, 4)
        assert dst.read_bytes() == b'row\n'


def test_prior_training_does_not_count_as_stable_recovery(tmp_path, monkeypatch):
    campaign = sup._Campaign(tmp_path, sup.time.time()+1000, initial_update=6415)
    def retry(*args, **kwargs):
        campaign.attempt += 1
        return 'RETRYABLE_FAILURE', 'TEMPORARY_IO', 1, {}, {}
    monkeypatch.setattr(campaign, 'attempt_worker', retry)
    monkeypatch.setattr(sup, '_checkpoint', lambda *args, **kwargs: dict(update=6415, previous=False))
    monkeypatch.setattr(sup.time, 'sleep', lambda delay: None)
    ticks = iter(range(0, 1000, 10))
    monkeypatch.setattr(sup.time, 'monotonic', lambda: next(ticks))
    result = campaign.train(None, None, None, None)
    assert result['reason'] == 'TECHNICAL_RETRY_LIMIT' and campaign.attempt == 4
