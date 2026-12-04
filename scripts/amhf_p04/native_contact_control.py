"""Verify the original B22 contact guard rejects a scratch invalid aperture."""

import json
from pathlib import Path

import numpy as np

from native_binding import DT_S, bind_origin, parser


def run(args):
    adopted, bound, fields, origin_ref, _, _ = bind_origin(args)
    engine, model = bound.engine, bound.model
    before = engine.fields_sha(fields)
    original_calendar = adopted.pin(bound.store/"checkpoint.json")
    interval = adopted.read(bound.entry["interval_program"])
    provider = engine.birth.mixed_provider(Path(interval["dependencies"]["mixed_provider"]["path"]))
    selected, = [cohort for cohort in bound.cohorts if cohort["tag"] == "B22"]
    _, original_contact = engine.birth.observe_installed(selected, fields)
    bad_configuration = dict(selected["config"])
    test_height = bad_configuration["planned_thickness_m"].copy()
    gap = fields["B22_roof_gap_m"]
    row_index = int(np.argmin(gap))
    # One deliberately impossible scratch aperture. Neither the accepted
    # material parameters nor the original configured height are touched.
    injected = max(1., 2. * float(gap[row_index]))
    test_height[row_index] += injected
    bad_configuration["planned_thickness_m"] = test_height
    test_placed = dict(geometry=provider.port_geometry("B22", model), config=bad_configuration)
    bad = {**selected, "evaluate_fields": lambda state: provider.observe(test_placed, state, 1.)}
    installed = tuple(bad if item["tag"] == "B22" else item for item in bound.cohorts)
    solve_calls = 0

    def forbid_solve(rhs):
        nonlocal solve_calls
        solve_calls += 1
        raise AssertionError("Invalid contact reached linear solve")

    message = None
    try:
        engine.substep(model, installed, {name: arr.copy() for name,arr in fields.items()},
                       DT_S, {"solve": forbid_solve})
    except ValueError as error:
        message = str(error)
    adopted.require(message is not None and "roof/floor contact criterion failed" in message
                    and solve_calls == 0 and before == engine.fields_sha(fields)
                    and original_calendar == adopted.pin(bound.store/"checkpoint.json"),
                    "Actual contact guard did not reject invalid scratch support transactionally")
    return adopted.put(args.output/"CONTACT_NEGATIVE_CONTROL.json", dict(
        task="D07_CONTACT_NEGATIVE_CONTROL", status="PASS", guard=message, source_origin=origin_ref,
        actual_provider="mixed_native.observe via advance_late_research.substep",
        fault_scope="synthetic invalid aperture on isolated native cohort copy; not an admissible physical change",
        selected_native_cohort="B22", exact_prior_minimum_gap_m=original_contact["minimum_gap_m"],
        scratch_height_increase_m=injected, tested_row_0=row_index, actual_solve_calls=solve_calls,
        prior_state_unchanged=True, original_calendar_unchanged=True,
        implementation=adopted.pin(Path(__file__))))


if __name__ == "__main__":
    print(json.dumps(run(parser(__doc__).parse_args()), ensure_ascii=True), flush=True)
