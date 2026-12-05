import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from scipy.sparse import eye

from vkm_world.representations.world0.event_state_io import array_digest
from vkm_world.representations.world0.step_context import StepContext


_scripts = Path(__file__).resolve().parents[2] / "scripts"
with patch.object(sys, "path", [str(_scripts/"amhf_p03"), str(_scripts/"amhf_p04"), *sys.path]):
    import native_forward as adopted
    import native_hook as hook


def _fields():
    return dict(U=np.array([.2,.3]), Q=np.array([.01,-.02]), D=np.array([1.,2.]),
                ep=np.zeros(2), chi=np.zeros(2), local_maxwell=np.array([.1,.2]))


def test_context_has_independent_immutable_raw_and_scaled_fields():
    raw = _fields()
    ctx = StepContext("HALF2",2,4,"a"*64,"b"*64,23,raw,("B23",))
    expected_u, expected_q = ctx.scaled_uq([1,0])
    np.testing.assert_array_equal(expected_u,[.15,.2])
    np.testing.assert_array_equal(expected_q,[-.01,.01])
    raw["Q"][0] = 9.
    assert ctx.parent_fields["Q"][0] == .01
    for arr in (*ctx.parent_fields.values(),expected_u,expected_q):
        with pytest.raises(ValueError):
            arr.flags.writeable = True
    with pytest.raises(TypeError):
        ctx.parent_fields["missing"] = None
    with pytest.raises(ValueError):
        ctx.scaled_uq([1,1])


def test_contextual_candidate_stale_operator_or_step_is_not_called():
    matrix = eye(2,format="csr")
    digest = hook.matrix_digest(matrix)
    calls = []
    def candidate(rhs, ctx):
        pytest.fail("stale physical context reached candidate")
    option = hook.LinearCandidate("test",digest,context_action=candidate)
    raw = _fields()
    points = [None, StepContext("FULL",0,2,"a"*64,"b"*64,0,raw),
              StepContext("FULL",0,1,"a"*64,digest,0,raw)]
    for point in points:
        solve = hook.guarded_solver(matrix,digest,2,lambda rhs:rhs,option,calls,context=point)
        np.testing.assert_array_equal(solve(raw["U"]),raw["U"])
    assert [row["kind"] for row in calls] == ["MISSING_STEP_CONTEXT","WRONG_STEP_CONTEXT","WRONG_STEP_CONTEXT"]


def test_native_adapter_passes_actual_half1_parent_into_half2(tmp_path):
    def field_sha(fields):
        return {key:array_digest(value) for key,value in fields.items()}
    def substep(model, cohorts, fields, dt, factor):
        u = factor["solve"](fields["U"] + fields["Q"] + dt)
        return {**fields,"U":u,"Q":.5*(fields["Q"]+u)}, {"dt":dt}
    bound = object.__new__(adopted.BoundInterval)
    bound.engine = SimpleNamespace(fields_sha=field_sha,substep=substep,DT=4,
                                   adjudicate=lambda *_:("PASS",[]))
    bound.model = {"D":_fields()["D"],"raw_goals":np.eye(2)}
    bound.cohorts = ({"tag":"B23"},)
    bound.recipe_sha256 = "a"*64
    bound.node = {"clock_s":0,"research_cursor":23}
    bound.window = SimpleNamespace(finish_s=100)
    bound.store = tmp_path
    (tmp_path/"checkpoint.json").write_text(json.dumps({"immutable":True}))
    bound.tally = {"time":0.}
    matrix = eye(2,format="csr")
    digest = hook.matrix_digest(matrix)
    bound.factor = lambda _: {"A":matrix,"solve":lambda rhs:rhs}
    bound.remaining = lambda:None
    seen = []
    def action(rhs,ctx):
        seen.append((ctx.phase,ctx.parent_sha256,ctx.field_sha256["Q"]))
        return rhs
    options = {dt:hook.LinearCandidate("exact",digest,context_action=action) for dt in (4,2)}
    orig = _fields()
    end, output, provenance = hook.advance_bound(adopted,bound,orig,0,4,tmp_path/"attempt",options,
                                                accept=lambda *_:True)
    full, first, second = output["substep_contexts"]
    assert [row[0] for row in seen] == ["FULL","HALF1","HALF2"]
    assert full["parent_sha256"] == first["parent_sha256"]
    assert second["parent_field_sha256"] == first["result_field_sha256"]
    assert second["parent_field_sha256"]["Q"] != full["parent_field_sha256"]["Q"]
    assert field_sha(end) == second["result_field_sha256"]
    assert all(row["kind"] == "CANDIDATE_ACCEPTED" for row in provenance["linear_calls"])
    assert field_sha(orig) == full["parent_field_sha256"]
