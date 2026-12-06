"""Rebind the original paired B25 mixed-event solver to the accepted P11 carrier."""

import importlib
from pathlib import Path
import sys
import time
from unittest.mock import patch

from physical_after_b24 import _B25_CLOCK, bind_completed_b24
from physical_continue import _REPO, authorized, bind_native, digest, parser, read, record


def own_pre_archive(out, pre, event_ids):
    """Provide the original event APIs a hash-bound, detached own PRE descriptor."""
    from vkm_world.representations.world0.event_state_io import save_native_fields, signature

    layout = pre.admission["layout"]
    inputs = dict(geometry="C1-27ff390288fa392a654b6558", native_fields=layout,
                  operator_sha256=pre.identity.representation_sha256,
                  own_generation=pre.generation, own_manifest_sha256=pre.manifest_sha256,
                  signed_events=event_ids)
    identity = signature(inputs)
    scope = "Own detached P11 exact B25 PRE"
    out.mkdir()
    payload = out / "OWN_B25_PRE.npz"
    save_native_fields(payload, pre.fields, layout=layout, clock_s=pre.clock_s,
                       identity=identity, scope=scope)
    checkpoint = out / "checkpoint.json"
    record(checkpoint, dict(clock_s=pre.clock_s, stage="PRE", research_cursor=pre.event_cursor,
                            state=dict(path=payload.name, sha256=digest(payload)), scope=scope,
                            identity=identity, inputs=inputs))
    own = dict(checkpoint=dict(path=str(checkpoint), sha256=digest(checkpoint), bytes=checkpoint.stat().st_size),
               state=dict(path=str(payload), sha256=digest(payload), bytes=payload.stat().st_size),
               event_ids=event_ids, field_sha256=pre.admission["fields"],
               own_interval=dict(path=str(checkpoint), sha256=digest(checkpoint)))
    return own


def event_support(args, native, fixed, birth_static):
    """Prove disjointness of all existing enrichments from the signed B25 change."""
    import numpy as np

    path = args.history / "b22_b25_mixed_ready/B24_P2_PORT_DISJOINT_01/P2_B25_PORT_DISJOINT.json"
    proof = read(path)
    support_ids = native.capsule["ids"]
    exact, = [row for row in proof["levels"] if np.array_equal(row["tet_ids_0"], support_ids)]
    if exact["cut_parent_intersection"]:
        raise ValueError("The own KrII refinement intersects the signed B25 dry cut")
    old_intersections = {key for key, row in exact["birth_cohort_checks"].items()
                         if row["intersects_closed_reference_support"]}
    if old_intersections != {"C4N37-0249"}:
        raise ValueError("The signed B25 mix needs a nonzero port trace in the own retained patch")

    footprint = fixed.m.READ(fixed.m.SUPPORT)["events"]["B25"]["birth_geometry"]
    shape = fixed.m.READ(fixed.m.BOUND(footprint))
    if not shape or tuple(birth_static["cohort_ids"]) != tuple(dict.fromkeys(row["birth_id"] for row in shape)):
        raise ValueError("Foreign provenance for the B25 birth geometry")
    return dict(B22_rebound=True, B25_cut_disjoint=True,
                P2_coordinate_count=len(native.model["D"])-len(native.base_model["D"]),
                exact_own_retained_support_tets=len(support_ids),
                original_kr2_disjointness_sha256=digest(path),
                source_static_birth_geometry=footprint)


def observe_composed(fixed, native, size):
    """Keep the original B25 exterior/material and the physically surviving P11 details."""
    import numpy as np

    old = len(native.model["D"])
    base = len(native.base_model["D"])
    original = native.model["observer"].measure

    def build(binding, context, addresses, ref, level, stage):
        precise, proof = fixed.make_observer(binding, context, addresses, ref, level, stage)

        def measure(displacement, mechanics):
            if displacement.shape != (size,):
                raise ValueError("B25 retained observer has the wrong native coordinates")
            detailed = precise.measure(np.r_[displacement[:base], displacement[old:]], mechanics)
            retained = original(displacement[:old], mechanics)
            return {**detailed,
                    "native_explicit_peak": retained["exterior_max_strain"],
                    "own_p11_explicit_tet_1based": retained["exterior_max_tet_1based"],
                    "own_p11_kr2_peak": retained["refined_patch_peak"],
                    "own_p09_surface_peak": retained["new_surface_tet_peak_strain"],
                    "peak": float(max(retained["exterior_max_strain"], retained["refined_patch_peak"],
                                      retained["new_surface_tet_peak_strain"], detailed["local_b01_strain"],
                                      detailed["retained_exterior_peak"], detailed["earlier_detailed_peak"],
                                      detailed["new_b25_detailed_peak"]))}

        def check(displacement, mechanics):
            summary = measure(displacement, mechanics)
            native.bracket.append(summary)
            fixed.require(summary["peak"] <= fixed.b05.EPS and summary["tension_Pa"] <= 1.83e6+1e-3,
                          f"Original B25 material guard: peak {summary['peak']}, "
                          f"tension {summary['tension_Pa']} Pa")
            return summary

        check.measure = measure
        rec = {**proof, "own_retained_P11_raw_width": old, "own_composed_B25_width": size}
        return check, rec

    return build


def run(args):
    deadline = authorized(args)
    if args.resume_from is None:
        raise ValueError("Select the own accepted B25 PRE store and the own B24 archive")
    sys.path[:0] = [str(_REPO / name) for name in ("src", "scripts/amhf_p04", "scripts/amhf_p09")]
    sys.path[:0] = [str(args.history / name) for name in (
        "b24_retained_tet_143798", "b22_b25_mixed_ready", "b21_b24_birth_ready")]

    import numpy as np
    from scipy.sparse import save_npz
    import check_mixed_occupation as occupant
    import run_b25_after_p2 as original
    from refine_local_b23 import single_thread_matlab
    from vkm_world.representations.world0.checkpoint_generation import resolve_generation
    from vkm_world.representations.world0.forecast_runtime import ForecastRuntime

    native = bind_native(args)
    source = args.resume_from.resolve() / "accepted"
    loaded = resolve_generation(source)
    trajectory = read(loaded.admission)["identity"]["trajectory_id"]
    initial_store = ForecastRuntime(source, trajectory_id=trajectory)
    pre, _, b24 = bind_completed_b24(args, native, initial_store, args.b24)
    if pre.clock_s != _B25_CLOCK or pre.event_cursor != 24:
        raise ValueError("The input is not the exact own B25 PRE")
    calendar = digest(native.calendar)
    # Read the static recipes and geometry only. Future states in the old lineage
    # are not inputs to any of the following transitions.
    archive = read(native.calendar.with_name("B25_QUALIFICATION.json"))
    recipe = {key: archive["operator_recipe"][key] for key in (
        "rebase_plan", "detail_readback", "signed_delta", "retained_rock_recipe", "B20_signed_binding")}
    for ref in recipe.values():
        native.checked(ref)
    cases = {}
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    m, fixed, compose = original.m, original.fixed, original.combine
    layout = []
    try:
        own = own_pre_archive(out / "OWN_PRE", pre, archive["event_ids"])
        geometry = fixed.pad_geometry(m.port_geometry("B25", native.base_model), len(native.model["D"]))
        support = event_support(args, native, fixed, read(native.checked(geometry["pin"])))
        # A supplied independent P09 support receipt names the same five prism
        # owners and certifies the cut and all birth ports have a disjoint support.
        wedge = read(args.wedge_proof)
        if (wedge["status"] != "PASS_B25_DISJOINT_OWN_P09_SURFACE" or
                wedge["own_surface_prisms_0"] != native.data["parent_prisms_0"].tolist() or
                wedge["original_B25_signed_delta_sha256"] != recipe["signed_delta"]["sha256"]):
            raise ValueError("B25 signed cut is not certified disjoint from the five own P09 surface wedges")
        support["P09_disjoint_wedge_receipt_sha256"] = digest(args.wedge_proof)
        record(out / "B25_SUPPORT_BINDING.json", support)
        for cohort in native.cohorts:
            cohort["vertical_raw"] = native.vertical[cohort["tag"]].multiply(1./native.model["D"]).tocsr()

        with patch.object(occupant, "HERE", out), patch.object(
            occupant, "load_inputs", lambda *_: (pre.fields, native.model, native.cohorts, own)
        ), patch.object(occupant.mixed, "port_geometry", lambda *_: geometry):
            occupancy = occupant.actual("B25", out / "OWN_PRE", out / "OCCUPANCY", recipe["retained_rock_recipe"])
        planned = m.own_plan(geometry, own, pre.fields, occupancy, native.model)
        own_ports = {}
        for side, components in b24["ports"].items():
            for axis, matrix in enumerate(components):
                path = out / f"B24_{side}_{axis}.npz"
                save_npz(path, matrix)
                own_ports[f"{side}_{axis}"] = fixed.pin(path)
        reg = out / "OWN_ACCEPTED_B24_PORTS.json"
        record(reg, {"port_files": own_ports})
        actual_operator = original.late.accepted_operator

        def own_operator(branch, tag):
            if tag == "B24":
                return {"operator_recipe": {"registration": fixed.pin(reg)}}, own
            return actual_operator(branch, tag)

        def current_contacts(_base, _current, _older, _edges, full=None):
            width = len(native.model["D"])
            return fixed.pad_inherited(native.cohorts, width, width if full is None else full)

        def measured_resources():
            if time.monotonic() + 15. >= deadline:
                raise ValueError("Owner wall budget reached during B25 qualification")

        factors = importlib.import_module("advance_b02_pre")
        numerical_budget = {"limits_m": fixed.BUDGETS, "accumulated_observed_surface_m": dict(pre.budget)}
        models = native.base_model, native.model, tuple(native.cohorts), native.capsule["edges"], support
        with patch.object(compose, "P2_WIDTHS", {40: support["P2_coordinate_count"]}), patch.object(
            compose, "stage_contacts", current_contacts
        ), patch.object(compose, "observer_factory", lambda _before, _after, size: observe_composed(fixed, native, size)), patch.object(
            original.late, "accepted_operator", own_operator
        ), patch.object(factors, "solve_matrix", single_thread_matlab):
            for level in (2, 4):
                measured_resources()
                lane = out / f"L{level}"
                lane.mkdir()
                print(f"P11 B25 qualified native input, begin level {level}", flush=True)
                cases[level] = original.detached_level(native.calendar.parent, models, pre.fields, own, planned,
                    numerical_budget, recipe, level, 4, lane, measured_resources)
                receipt = lane / "RESUME.json"
                record(receipt, cases[level])
                layout.append(dict(level=level, checkpoint=fixed.pin(receipt)))
        comparison = fixed.qualify_accuracy(cases[2], cases[4], dict(pre.budget), pre.budget["time"])
        if not comparison["criterion_met"]:
            raise ValueError("The original inherited, space, transfer or time budgets rejected the own B25 event")
        result = dict(status="QUALIFIED_OWN_B25_DETACHED", source_clock_s=pre.clock_s,
                      source_b25_pre_generation=pre.generation, source_b25_pre_manifest_sha256=pre.manifest_sha256,
                      ramp_end_clock_s=original.EVENT.end, candidate=cases[4]["candidate_ramp_end"],
                      dry=cases[4]["candidate_dry_cut"], alpha0=cases[4]["candidate_alpha_zero"],
                      measured=comparison, levels=layout, recipe=recipe, occupancy=occupancy,
                      originals_untouched=digest(native.calendar) == calendar, archive_state_used=False)
        record(out / "OWN_B25_QUALIFIED.json", result)
        print(result["status"], result["ramp_end_clock_s"], flush=True)
        return result
    except Exception as error:
        record(out / "B25_HOLD.json", dict(status="HOLD_OWN_B25", reason=str(error), source_clock_s=pre.clock_s,
               source_b25_pre_generation=pre.generation, completed_levels=layout,
               originals_untouched=digest(native.calendar) == calendar, archive_state_used=False))
        raise


if __name__ == "__main__":
    import os
    cmd = parser()
    cmd.add_argument("--b24", required=True, type=Path)
    cmd.add_argument("--wedge-proof", required=True, type=Path)
    args = cmd.parse_args()
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[variable] = str(args.threads)
    run(args)
