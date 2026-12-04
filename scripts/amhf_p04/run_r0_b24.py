"""Reopen the existing B24 bridge on the R0 frontier and continue to exact 2010."""

import json
import sys
import time
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack, load_npz

from native_binding import bind_origin, matrix_digest, parser
from native_hook import LinearCandidate
from run_r0_b23 import FRONTIER_S, REGULAR_DT_S, sequence


DONOR_HASH = "03a2def25d5dc0e815a67f994562e83ba3d3206732f02b877e722096edc001e9"
STATIC_HASH = "9e4d7f3bab79f6f5e1ded68ca2c645669de887bea7edca2ac99729fc7198498f"


def audit_b23_frontier(adopted, origin_ref, continuation_ref):
    continuation = adopted.read(continuation_ref)
    declared = adopted.read(continuation["program"])
    origin = adopted.read(origin_ref)
    current = origin["clock_s"]
    expected_steps = (FRONTIER_S-current)//REGULAR_DT_S
    adopted.require(declared["origin"] == origin_ref and declared["dt_s"] == REGULAR_DT_S
                    and continuation["status"] == "SCOPED_PASS" and
                    continuation["through_s"] == FRONTIER_S and
                    len(continuation["steps"]) == expected_steps,
                    "B24 bridge requires the complete accepted own-origin B23 R0 forecast prefix")
    for ref in continuation["steps"]:
        step = adopted.read(ref)
        adopted.require(step["status"] == "PASS_SCOPED_R0_STEP" and step["prior_s"] == current
                        and step["through_s"] == current+REGULAR_DT_S
                        and step["program"] == continuation["program"], "B23 R0 prefix has a gap or changed program")
        current = step["through_s"]
    year_2007, = [row for row in continuation["reported_points"] if row["clock_s"] == adopted.clock(2007)]
    return continuation, year_2007, declared["inputs"]["goal"]


def run(args):
    started = time.monotonic()
    adopted, bound, _, origin_ref, _, origin = bind_origin(args)
    from forecast_p0_b24 import TETS, qualified_level

    p03_bridge_code = adopted.pin(sys.modules[qualified_level.__module__].__file__)
    continuation_ref = adopted.pin(args.frontier, args.frontier_sha256)
    continuation, year_2007, goal_ref = audit_b23_frontier(adopted, origin_ref, continuation_ref)
    bound.tally = bound.engine.validate_budget(continuation["accuracy_budget"])
    engine, old_model = bound.engine, bound.model
    own = engine.birth.b14.reopened(continuation["last_native"])
    adopted.require(continuation["last_native"]["clock_s"] == FRONTIER_S,
                    "Incompatible own B23 cold restart frontier clock")

    site = args.history/"b24_retained_tet_143798"
    sys.path[:0] = [str(args.history), str(site)]
    import coupled_retained_p2 as core

    donor_ref = adopted.pin(site/"coupled_actual_ports_01/B24_REBOUND_PORTS_AND_FACTORS.json", DONOR_HASH)
    static_ref = adopted.pin(site/"coupled_actual_ports_01/RESUME.json", STATIC_HASH)
    closed_ref = adopted.pin(site/"bridge_contract_01/B24_LOCAL_REMAINDER_CONTRACT.json")
    static, donor = adopted.read(static_ref), adopted.read(donor_ref)
    adopted.require(static["status"] == "MEASURED_B24_OWN_COUPLED_P2"
                    and set(adopted.read(closed_ref)["explained_retained_tets"]) == TETS,
                    "Known B24 remedy changes its qualified scope")
    operators = {str(level): {**static["levels"][str(level)]["operator"],
                              "level": level,
                              "raw_operator":static["levels"][str(level)]["projection"]["raw_operator"],
                              "rebound_port_readback": donor_ref}
                 for level in (1, 2)}
    witness_ref = adopted.pin(args.schur_witness, args.schur_witness_sha256)
    witness = adopted.read(witness_ref)
    adopted.require(witness["status"] == "PASS_SCOPED_EXACT_L2_CONDENSED_DIAGNOSTIC"
                    and witness["eliminated_new_p2_dofs"] == 741,
                    "No bounded B24 condensed numerical method witness")
    source = adopted.pin(args.schur_code, args.schur_code_sha256)
    old_factors = {dt: bound.factor(dt) for dt in (REGULAR_DT_S, REGULAR_DT_S//2)}
    goal = load_npz(adopted.pin(goal_ref["path"], goal_ref["sha256"])["path"]).tocsr()

    args.output.mkdir(parents=True, exist_ok=False)
    program = adopted.put(args.output/"PROGRAM.json", dict(
        task="D13", arm="R0", start_s=FRONTIER_S, end_s=adopted.clock(2010),
        origin=origin_ref, own_b23_continuation=continuation_ref, known_b24_recipe=closed_ref,
        static_operator_catalog=static_ref, coefficients_and_factor_donor=donor_ref,
        isolated_b24_algebraic_witness=witness_ref, schur_implementation=source,
        b24_same_clock_provider=p03_bridge_code, implementation=adopted.pin(Path(__file__)),
        pl12_goal_support=goal_ref, operator_ownership="B24 741 interior / retained exact opaque far field",
        no_new_material_exception=True, same_clock_projection=True, b24_known_in_hindsight=True,
        previous_b24_state_payload_used=False, calendar_write=False, full_original_guard=True))
    geometry = core.scoped_geometry()
    set_up = time.monotonic()
    levels = {}
    for level in (1, 2):
        bound.remaining()
        variant = core.capsule(geometry, own["D"], level)
        levels[level] = qualified_level(old_model, own, bound.cohorts, level, args.output/f"L{level}",
                                        program, variant, operators[str(level)], donor, bound)
    corrected, installed, factors, direct_first, controls, second_ref = levels[2]
    coarse = levels[1][4]
    inherited = engine.birth.b14.reopened(controls["projection_receipt"])
    n = len(old_model["free"])
    raw_n = len(old_model["D"])
    tail = len(corrected["free"])-n
    adopted.require(tail == 741 and np.array_equal(old_model["free"], corrected["free"][:n])
                    and np.array_equal(own["D"], inherited["D"][:raw_n])
                    and np.array_equal(own["Q"], inherited["Q"][:raw_n])
                    and np.all(inherited["Q"][raw_n:]==0.0), "Own B24 projection changed prior hereditary memory")
    adopted.require((old_model["P"] != corrected["P"][:raw_n, :n]).nnz == 0
                    and corrected["P"][:raw_n, n:].nnz == 0,
                    "Own B24 projection changes earlier shape observation support")
    goal_augmented = hstack([goal, csr_matrix((31, tail))], format="csr")

    comparison = {
        "space": np.abs(np.asarray(coarse["whole_to_successor_goal_m"])-controls["whole_to_successor_goal_m"]),
        "transfer": np.asarray(controls["transfer_m"]),
        "solver_and_memory": np.asarray(controls["solver_and_memory_m"]),
    }
    for name,value in comparison.items():
        adopted.require(value.shape == (2,) and np.all(np.isfinite(value)) and np.max(value) <= engine.LIMITS[name],
                        f"Own B24 transition exceeded its {name} gate")
        bound.tally[name] += float(value[0])
    engine.validate_budget(engine.budget_record(bound.tally))
    bridge_ref = adopted.put(args.output/"R0_OWN_B24_BRIDGE.json", dict(
        status="PASS_SCOPED_OWN_B24_SAME_CLOCK", prior=continuation["last_native"], after=controls["projection_receipt"],
        own_B23=continuation_ref, L1=levels[1][5], L2=second_ref, same_clock_s=FRONTIER_S,
        comparison_m={key: value.tolist() for key,value in comparison.items()}, added_physical_time_s=0,
        inherited_Q_prefix_exact=True, originally_accepted_material_scope=True, elapsed_s=time.monotonic()-set_up))

    sys.path.insert(0, str(args.schur_witness.parent.parent))
    spec = spec_from_file_location("p04_bound_b24_interior_schur", source["path"])
    adopted.require(spec and spec.loader, "Pinned B24 Schur code is not importable")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    solvers = {dt: module.ExactInteriorSchur(factor["A"], old_factors[dt], n, tolerance=2e-11)
               for dt,factor in factors.items()}
    candidates = {dt: LinearCandidate("P04 exact B24 L2 741-position Schur", matrix_digest(factors[dt]["A"]),
                                        solver.solve) for dt,solver in solvers.items()}
    bound.factor = factors.__getitem__
    bound.model = corrected
    bound.cohorts = installed
    direct_step = dict(status="PASS", full_step=controls["physical_trial"][0],
                       half_steps=controls["physical_trial"][1:])
    route = sequence(adopted, bound, inherited, FRONTIER_S, adopted.clock(2010), args.output,
                     program, goal_augmented, candidates, solvers, "P04 R0 own B24 L2 741-local-interior native rollout",
                     len(continuation["steps"]), (direct_first, direct_step))
    result = adopted.read(route)
    if result["status"] != "SCOPED_PASS":
        return route
    engine.birth.b14.reopened(result["last_native"])
    engine.birth.b14.reopened(year_2007["native"])
    return adopted.put(args.output/"R0_NUMERICAL_FORECAST.json", dict(
        task="D13", arm="R0", status="SCOPED_PASS",
        scope="Measured conditional whole-mine native forecast; 2979 signed B23 and 741 exact local B24 interiors",
        program=program, scenario="named_A", b23=continuation_ref, b24_own_bridge=bridge_ref, b24_continuation=route,
        own_native_2007=year_2007["native"], own_native_2010=result["last_native"],
        temporal_grid_s=REGULAR_DT_S, closed_b23_intervals=len(continuation["steps"]),
        closed_b24_intervals=len(result["steps"]), research_cursor=origin["research_cursor"],
        committed_ids=origin["committed_ids"], output_clocks={"2007":adopted.clock(2007), "2010":adopted.clock(2010)},
        accuracy_budget=result["accuracy_budget"], field_labels_opened=False, score_executed=False,
        whole_mine_physical_reassembly_qualified=False, prior_physical_scope_preserved=True,
        cold_restart_both_epochs_read_again=True, calendar_write=False, elapsed_s=time.monotonic()-started))


if __name__ == "__main__":
    cli = parser(__doc__)
    for source in ("frontier", "schur_witness", "schur_code"):
        cli.add_argument("--"+source.replace("_","-"), required=True, type=Path)
        cli.add_argument("--"+source.replace("_","-")+"-sha256", required=True)
    print(json.dumps(run(cli.parse_args()), ensure_ascii=True), flush=True)
