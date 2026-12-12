"""Synthetic tests only. No training runtime imported."""
import math
import numpy as np
import pytest
from scripts.amhf_b08_cpu import audit_state_cpu as audit


def row(x, gain=True):
    return dict(raw_residual=x, guarded_residual=x/2, base_residual=x,
                raw_energy=1., guarded_energy=.5, base_energy=1., resolved_gain=gain)


def test_tail_and_zero_gain():
    m = audit.summarize([row(x) for x in range(13)])
    assert m["raw_tail"] == 6.5 and m["guarded_residual_p50"] == 3.
    assert m["worst_decile"] == 5.75 and m["zero_base"] == 1
    assert m["gain_mean"] == pytest.approx(6/13)


def test_score_blindness():
    rows = [row(i) for i in range(1,21)]
    ref = audit.summarize(rows)
    changed = audit.summarize([dict(r, guarded_residual=.8*r["base_residual"]) for r in rows])
    assert changed["guarded_residual_max"] > ref["guarded_residual_max"]
    assert sum(audit.score(changed, ref).values()) == 3
    rows[0]["resolved_gain"] = False
    assert audit.score(audit.summarize(rows),ref)["guarded_usefulness"] == pytest.approx(1.05)


@pytest.mark.parametrize("key,value", [("guarded_energy", float("nan")), ("raw_residual", -1),
                                       ("resolved_gain", 1), ("base_energy", float("inf"))])
def test_bad_monitor(key,value):
    with pytest.raises(ValueError):
        audit.summarize([dict(row(1), **{key:value})])


def test_anchor_rejects_reordering_or_moved_base():
    a = dict.fromkeys(("carrier","dt_s","operator_sha256","origin","parent_id","stage",
                       "stage_id","operator_id","recipe_index","base_residual","base_energy"),1)
    c = dict(policy="s",monitor_sha256="m",plan_sha256="a",bank_sha256="b",task_count=2,batch_size=2,
             rows=[a,dict(a,recipe_index=2)])
    audit.anchors(c,c)
    for wrong in (c["rows"][::-1], [dict(a,base_energy=1.001),c["rows"][1]]):
        with pytest.raises(ValueError):
            audit.anchors(dict(c,rows=wrong),c)


def test_operator_mask():
    m = audit.summarize([row(1.)])
    ref = {"a":m, "b":m}
    changes = audit.constraints({"b":dict(m,guarded_energy_mean=0.1),
                                 "a":dict(m,guarded_energy_mean=0.6)},ref)
    assert changes["regress_guarded_energy_mean"] == 1
    with pytest.raises(ValueError):
        audit.constraints({"a":m},ref)


def test_rates_at_boundaries():
    c = dict(scheduler=dict(start_lr=.1, peak_lr=1., warmup_updates=4, floor_lr=.1, reduce_factor=.5))
    assert [audit.rates(c,i,0) for i in (0,1,3,4)] == [.1,.4,1.,1.]
    assert audit.rates(c,4,1)==.5 and audit.rates(c,5,4)==.1
    c = dict(warmup_steps=2, schedule_steps=6, learning_rate=1., min_lr_ratio=.1)
    assert audit.rates(c,0,0)==.5 and audit.rates(c,4,0)==pytest.approx(.55)
    assert audit.rates(c,6,0)==.1


def test_adam_correction_and_drift():
    x,w,m,v = map(np.array, ([0.,2.],[1.,1.],[.1,0.],[.01,0.]))
    a = audit.state_stats(x,w,m,v,.9,.99,1,1e-8,.1,.01)
    assert a["zero_both"]==a["drift_zero_both"]==1 and a["same"]==0
    assert a["relative"]==pytest.approx(math.sqrt(2)/2)
    assert a["estimated_update_l2"]==pytest.approx(math.hypot(.011,.001))
    assert audit.relative(w,0*w) is None
    with pytest.raises(ValueError):
        audit.state_stats(x,w,m,-v,.9,.99,1,1e-8,.1,.01)


def test_step_order():
    target = {"paired_order":[]}
    r = dict(op="a",loss=1.,norm=2.,factor=1.)
    audit.pair_order(([1,2],[r,r]),([1,3],[dict(r,factor=.4),r]),target)
    assert not target["paired_order"][0]["same_factor"]
    assert not target["paired_order"][1]["same_tasks"]
    assert target["paired_order"][1]["same_operator"]
