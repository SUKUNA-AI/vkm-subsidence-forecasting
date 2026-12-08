"""Read-only causal predictor inputs from qualified pre-origin archive intervals."""

from __future__ import annotations

import importlib
from pathlib import Path
import sys

import numpy as np

from scripts.amhf_p12 import native_bank as bank
from scripts.amhf_p12.expand_native_bank import load_predecessor


ARCHIVE_GROUPS = {
    "B12": "B12_RETAINED",
    "B13": "B13_B14_RETAINED",
    "B14": "B13_B14_RETAINED",
    "B15": "B15_B17_RETAINED",
}


def _archived_factor_sets(ledger, steps, next_event, calendar):
    source = ledger.get("factors", ledger.get("factor_pins"))
    durations = {row["clock_s"] - row["parent_clock_s"] for row in steps}
    if not durations or min(durations) <= 0:
        raise ValueError("Archived interval has no positive qualified timesteps")
    if set(source) == {"FULL", "HALF"}:
        if len(durations) != 1 or next(iter(durations)) % 2:
            raise ValueError("Named full and half factors require an exact uniform archived timestep")
        dt, = durations
        source = {str(dt): source["FULL"], str(dt // 2): source["HALF"]}
    if ({int(dt) for dt in source} != durations | {dt // 2 for dt in durations}
            or any(dt % 2 for dt in durations) or len(source) < 2):
        raise ValueError("The archived factor ledger does not close on accepted full/half parent clocks")
    required = {"MATRIX.mat", "COMPLIANCE.mat", "RESTART_CHOLESKY.mat"}
    for refs in source.values():
        if refs.keys() != required:
            raise ValueError(f"{next_event} has an incomplete original tangent or factor")
        if any(not bank.checked(ref).is_relative_to(calendar) for ref in refs.values()):
            raise ValueError("An archived predictor factor is outside the trained research calendar")
    return source


def _context_for(module, calendar, family, end, fields, ledger):
    recipe = ledger[f"post_{family}_operator"]
    bank.checked(recipe)
    if family in {"B12", "B13"}:
        host, base, _, _, _, _, restored_recipe, *_ = module.details(family, calendar)
        if restored_recipe != recipe:
            raise ValueError("Reconstructed rock recipe differs from the accepted interval")
        context = dict(K=host["K"], S=host["S"], D=host["D"], active=host["active"],
                       F_total=host["F"], mesh=base["mesh"], installed_cohort_bindings={})
    else:
        loader = module.load_b14_host if family == "B14" else module.load_b15_host
        context = loader(calendar, fields, end)
        bindings = ledger[f"{family}_host_bindings"]
        if context["bindings"] != bindings or bindings[f"post_{family}_operator"] != recipe:
            raise ValueError("The archived fill, active supports, or rock recipe changed")
        context.update(Madd_total=context["Madd"], installed_cohort_bindings=bindings)
    np.testing.assert_array_equal(context["D"], fields["D"])
    np.testing.assert_array_equal(context["active"], np.flatnonzero(fields["active_global"]))
    return dict(context, post_cut_operator=recipe)


def load_archive_interval(v3_manifest, family):
    """Reuse the accepted historical program; never advance the archive state.

    The return shape is shared with native_bank.admitted_interval. Downstream
    native_bank.admitted_predictors independently binds the FP64 tangent and
    replays only the original rock predictor equation with archived causal U/Q.
    """
    if family not in ARCHIVE_GROUPS:
        raise ValueError("Unregistered archive family or protected control")
    source = load_predecessor(v3_manifest, family)
    source = dict(source, split="train", group=ARCHIVE_GROUPS[family],
                  physical_lineage="research_calendar_01")
    pin = source["state_receipt"]
    state_receipt = bank.checked(pin)
    calendar = state_receipt.parent
    if calendar.name != source["physical_lineage"]:
        raise ValueError("The archive carrier is outside the pinned research lineage")
    pre = bank.read(state_receipt)
    cursor = int(family[1:])
    if (pre["status"] != "READY_AT_PRE" or pre["research_cursor"] != cursor
            or pre["historical_cursor"] != 0 or pre["clock_s"] >= bank.CUTOFF):
        raise ValueError("The archive does not bind an accepted pre-origin boundary")
    end_ref = dict(path=str(calendar / (pre["checkpoint"]["sha256"] + ".json")),
                   sha256=pre["checkpoint"]["sha256"])
    end = bank.read(bank.checked(end_ref))
    if (end["stage"] != "PRE" or end["lineage"] != "research" or end["historical_cursor"] != 0
            or end["research_cursor"] != cursor or end["clock_s"] != pre["clock_s"]
            or end["state"]["sha256"] != source["state"]["sha256"]):
        raise ValueError("The immutable archive descriptor does not match the retained PRE receipt")

    ledger_ref = pre["interval_ledger"]
    ledger_path = bank.checked(ledger_ref)
    next_event = f"B{cursor + 1:02d}"
    if ledger_path != calendar / f"{next_event}_INTERVAL_LEDGER.json":
        raise ValueError("The linked interval ledger is not the expected accepted archive")
    ledger = bank.read(ledger_path)
    interval = bank.read(bank.checked(ledger["program"]))
    dependencies = [bank.checked(ref) for ref in interval["dependencies"]]
    entry = bank.checked(pre["program"])
    if entry not in dependencies or entry.parent != calendar.parent:
        raise ValueError("The archive reconstruction entrypoint is outside the interval program binding")
    rate_ref, = [ref for ref in interval["dependencies"] if Path(ref["path"]).name == "RESUME.json"]
    rate = float(bank.read(bank.checked(rate_ref))["rate_per_s"])
    if not np.isfinite(rate) or rate <= 0 or not np.isclose(rate * interval["tau_s"], 1., atol=0., rtol=1e-12):
        raise ValueError("The archive Maxwell rate differs from the admitted interval")

    steps = ledger["steps"]
    if (not steps or steps[-1]["clock_s"] != end["clock_s"]
            or any(row["status"] != "PASS" for row in steps)
            or any(a["clock_s"] != b["parent_clock_s"] for a, b in zip(steps, steps[1:]))
            or steps[0]["parent_clock_s"] < 0):
        raise ValueError("The archived steps do not form one accepted pre-corrector interval")
    ledger["factors"] = _archived_factor_sets(ledger, steps, next_event, calendar)
    with np.load(bank.checked(source["state"]), allow_pickle=False) as arrays:
        fields = {name[6:]: arrays[name] for name in arrays.files if name.startswith("field_")}
    original = sys.path.copy()
    try:
        sys.path.insert(0, str(entry.parent))
        module = importlib.import_module(entry.stem)
        if Path(module.__file__).resolve() != entry:
            raise ValueError("The original archive program did not resolve to its pinned file")
        context = _context_for(module, calendar, family, end, fields, ledger)
    finally:
        sys.path[:] = original
    interval.update(ledger_source=ledger_ref, archive_entry=pre["program"], calendar_lineage=source["physical_lineage"])
    ledger["rock_operator"] = context["post_cut_operator"]
    return source, (calendar, end_ref, end, ledger, rate, dict(context, interval_program=interval))
