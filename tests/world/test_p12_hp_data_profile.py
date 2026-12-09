from scripts.amhf_p12 import hp_data_profile as profile


def test_bounded_scan_profile_preserves_task_accounting(monkeypatch):
    calls = []

    def scan(family, per_lane):
        calls.append((family, per_lane))
        return dict(operator_id=family, selected=3,
                    counts=dict(eligible=11, materialized=7, unmaterialized=4))

    monkeypatch.setattr(profile, 'scan_family', scan)
    monkeypatch.setattr(profile, 'memory_status', lambda: dict(
        rss_bytes=100, peak_rss_bytes=200, ram_total_bytes=1000, ram_available_bytes=500))

    result = profile._run_scans(['op/a', 'op/b'], per_lane=2, workers=2)

    assert sorted(calls) == [('op/a', 2), ('op/b', 2)]
    assert result['families'] == 2
    assert result['eligible'] == 22
    assert result['materialized'] == 14
    assert result['selected'] == 6
    assert result['wall_s'] >= 0
    assert result['process_cpu_s'] >= 0
    assert result['memory_start']['rss_bytes'] == 100
    assert result['memory_end']['ram_available_bytes'] == 500
    assert result['mmap_hit_rate'] is None


def test_memory_status_reports_process_and_host_capacity():
    result = profile.memory_status()

    assert result['rss_bytes'] is None or result['rss_bytes'] >= 0
    assert result['peak_rss_bytes'] is None or result['peak_rss_bytes'] >= 0
    if result['ram_total_bytes'] is not None:
        assert result['ram_total_bytes'] > 0
        assert 0 <= result['ram_available_bytes'] <= result['ram_total_bytes']
