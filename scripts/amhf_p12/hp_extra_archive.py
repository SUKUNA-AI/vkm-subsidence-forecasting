"""Rebind additional admitted fixed-support intervals without advancing the archive."""

from __future__ import annotations

import importlib
from pathlib import Path
import sys

import numpy as np

from scripts.amhf_p12 import native_bank as bank
from scripts.amhf_p12.expand_native_bank import load_predecessor


EXTRA_ARCHIVE_GROUPS = {
    "B05": "B06_B07_RETAINED",
    "B09": "B09_B10_B11_RETAINED",
    "B10": "B09_B10_B11_RETAINED",
    "B11": "B09_B10_B11_RETAINED",
}

_RECIPE_FIELDS = {
    "B05": ("advance_b06_b09_pre.py", "post_B05_operator"),
    "B09": ("advance_b10_pre.py", "post_B09_operator"),
    "B10": ("advance_b11_b12_pre.py", "post_B10_operator"),
    "B11": ("advance_b11_b12_pre.py", "post_B11_operator"),
}
_FACTOR_FILES = ("MATRIX.mat", "COMPLIANCE.mat", "RESTART_CHOLESKY.mat")


def _checked_child(ref, root):
    path = Path(ref["path"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Pinned archive dependency escapes the research campaign")
    return bank.checked(ref)


def _archived_factors(calendar, event, steps, first_clock, last_clock):
    if (not steps or steps[0]["parent_clock_s"] != first_clock or steps[-1]["clock_s"] != last_clock
            or any(row["status"] != "PASS" for row in steps)
            or any(a["clock_s"] != b["parent_clock_s"] for a, b in zip(steps, steps[1:]))):
        raise ValueError("The fixed-support archive is not an unbroken accepted interval")
    durations = {row["clock_s"] - row["parent_clock_s"] for row in steps}
    if len(durations) != 1:
        raise ValueError("FULL/HALF factor names require a unique admitted full timestep")
    dt, = durations
    if dt <= 0 or dt % 2:
        raise ValueError("The archive does not have positive exact integer full/half steps")
    result = {}
    for label, step in (("FULL", dt), ("HALF", dt // 2)):
        directory = calendar / f"{event}_{label}_STEP_FACTORS"
        result[str(step)] = {}
        for name in _FACTOR_FILES:
            path = (directory / name).resolve(strict=True)
            if not path.is_relative_to(calendar):
                raise ValueError("Historical factor storage is outside the named research interval")
            result[str(step)][name] = bank.pin(path)
    return result


def _mechanical_forms(module, calendar, family):
    if family == "B05":
        root, _, _, _, _, scale, active, stiffness, memory, force, proof = module.operator(calendar, 6)
        return root["mesh"], scale, active, (stiffness, memory, force), proof["operator_recipe"]
    if family == "B09":
        root, _, _, _, _, prior_scale, prior_active, stiffness, memory, force, _ = module.b08_operator(calendar, 9)
        cut, arrays, _ = module.b09.static()
        scale = module.b09.full_scale(cut, arrays)
        post = bank.read(calendar / "B09_POST_RESUME.json")
        qualification = bank.read(_checked_child(post["event_qualification"], calendar.parent))
        proof = bank.read(_checked_child(qualification["mechanics"], calendar.parent))
        if proof["status"] != "READY_FOR_REVIEW_B09_DETAILED":
            raise ValueError("B09 detailed retained mechanics was not recorded")
        recipe = proof["operator_recipe"]
        expected = bank.read(_checked_child(recipe, calendar.parent))
        original = dict(K=stiffness, S=memory, F=force)
        forms = tuple(module.b09.apply_static(original, cut, arrays, epoch=name) for name in ("PRE", "POST"))
        actual = module.b09.recipe(scale, proof["prior_operator_prefix"], forms, arrays)
        if module.signature(actual) != module.signature(expected):
            raise ValueError("B09 preserved form and material hashes differ from the accepted result")
        active = np.r_[prior_active, np.arange(len(prior_scale), len(scale))]
        return root["mesh"], scale, active, tuple(forms[1][name] for name in ("K", "S", "F")), recipe

    b11 = module.b11
    cut, arrays, b09_cut, b09_arrays, scale, _ = b11.b10.static()
    active = arrays["B10_B11_active_compact_to_raw_0"]
    raw, root, _, _, _, proof, _, _ = b11.accepted_b10(calendar, cut, arrays, b09_cut, b09_arrays, scale)
    recipe = proof["operator_recipe"]
    if family == "B11":
        # This source binding checks B11 placement and the accepted predecessor
        # before reusing the original local removal form.
        _, _, _, _, b11_scale, _, b11_active, _, _ = b11.static(calendar)
        np.testing.assert_array_equal(scale, b11_scale)
        np.testing.assert_array_equal(active, b11_active)
        post = bank.read(calendar / "B11_POST_RESUME.json")
        qualification = bank.read(_checked_child(post["event_qualification"], calendar.parent))
        recipe = qualification["mechanics"]
        result = bank.read(_checked_child(recipe, calendar.parent))
        if (result["status"] != "READY_FOR_REVIEW_B11_QUASISTATIC"
                or module.signature(b11.digest_form(raw)) != module.signature(result["pre_operator_hashes"])):
            raise ValueError("B11 retained pre-cut form does not match the recorded current inputs")
        raw = b11.b10.apply("B11", raw, cut, arrays, epoch="POST")
        if module.signature(b11.digest_form(raw)) != module.signature(result["proposed_POST_operator_hashes"]):
            raise ValueError("B11 restored post-cut form differs from its accepted recipe")
    return root["mesh"], scale, active, tuple(raw[name] for name in ("K", "S", "F")), recipe


def load_extra_archive_interval(v3_manifest, family):
    """Return a source and prepared interval for the existing causal predictor reader."""
    if family not in EXTRA_ARCHIVE_GROUPS:
        raise ValueError("Unregistered extra archive family or protected control")
    source = dict(load_predecessor(v3_manifest, family), split="train",
                  group=EXTRA_ARCHIVE_GROUPS[family], physical_lineage="research_calendar_01")
    pre_path = bank.checked(source["state_receipt"])
    calendar = pre_path.parent
    if calendar.name != source["physical_lineage"]:
        raise ValueError("The extra archive source is outside the pinned research lineage")
    cursor = int(family[1:])
    event = f"B{cursor + 1:02d}"
    pre = bank.read(pre_path)
    if (pre_path != calendar / f"{event}_PRE_RESUME.json" or pre["status"] != "READY_AT_PRE"
            or pre["next_batch"] != cursor + 1 or pre["historical_cursor"] != 0
            or pre["research_cursor"] != cursor or pre["clock_s"] >= bank.CUTOFF):
        raise ValueError("Extra archive did not end at its admitted pre-origin boundary")
    end_ref = dict(path=str(calendar / (pre["checkpoint"]["sha256"] + ".json")),
                   sha256=pre["checkpoint"]["sha256"])
    end = bank.read(_checked_child(end_ref, calendar))
    if (end["stage"] != "PRE" or end["lineage"] != "research" or end["historical_cursor"] != 0
            or end["research_cursor"] != cursor or end["clock_s"] != pre["clock_s"]
            or end["state"]["sha256"] != source["state"]["sha256"]):
        raise ValueError("Extra archive PRE descriptor and payload do not agree")
    state_path = _checked_child(source["state"], calendar)
    if (calendar / end["state"]["path"]).resolve() != state_path:
        raise ValueError("The immutable endpoint descriptor names a different state")

    post_ref = bank.pin(calendar / f"{family}_POST_RESUME.json")
    post = bank.read(_checked_child(post_ref, calendar))
    qualification = post["event_qualification"]
    if (post.get(f"{family.lower()}_post_outcome", post.get("post_outcome")) != "PASS"
            or post["research_cursor"] != cursor or post["historical_cursor"] != 0
            or bank.read(_checked_child(qualification, calendar.parent))["decision"] != "PASS"):
        raise ValueError("The retained interval starts without its own accepted event")
    ledger_ref = bank.pin(calendar / f"{event}_INTERVAL_LEDGER.json")
    ledger = bank.read(_checked_child(ledger_ref, calendar))
    entry_name, recipe_field = _RECIPE_FIELDS[family]
    entry = _checked_child(pre["program"], calendar.parent)
    if entry != calendar.parent / entry_name:
        raise ValueError("PRE receipt does not bind the recorded reconstruction entrypoint")
    recipe = ledger[recipe_field]
    _checked_child(recipe, calendar.parent)
    ledger["factors"] = _archived_factors(calendar, event, ledger["steps"], post["clock_s"], end["clock_s"])
    rate_ref = bank.pin(calendar.parent / "global_causal_adaptive_02" / "RESUME.json")
    rate = float(bank.read(_checked_child(rate_ref, calendar.parent))["rate_per_s"])
    if not np.isfinite(rate) or rate <= 0.:
        raise ValueError("Missing or invalid pinned archival Maxwell rate")

    previous_path, previous_bytecode = sys.path.copy(), sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(entry.parent))
        module = importlib.import_module(entry.stem)
        if Path(module.__file__).resolve() != entry:
            raise ValueError("The original archive module did not resolve to the pinned entrypoint")
        mesh, scale, active, (stiffness, memory, force), reconstructed = _mechanical_forms(module, calendar, family)
    finally:
        sys.path[:] = previous_path
        sys.dont_write_bytecode = previous_bytecode
    if reconstructed != recipe:
        raise ValueError("Restored mechanics does not bind the accepted ledger recipe")
    with np.load(state_path, allow_pickle=False) as fields:
        np.testing.assert_array_equal(scale, fields["field_D"])
        np.testing.assert_array_equal(active, np.flatnonzero(fields["field_active_global"]))
    interval = dict(ledger_source=ledger_ref, archive_entry=pre["program"], calendar_lineage=source["physical_lineage"],
                    dependencies=[rate_ref], tau_s=1. / rate, post=post_ref, event_qualification=qualification)
    ledger["rock_operator"] = recipe
    return source, (calendar, end_ref, end, ledger, rate, dict(
        interval_program=interval, K=stiffness, S=memory, D=scale, active=active, F_total=force, mesh=mesh,
        post_cut_operator=recipe, installed_cohort_bindings={},
    ))
