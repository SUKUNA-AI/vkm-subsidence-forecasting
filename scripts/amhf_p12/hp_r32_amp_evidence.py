"""Verify the changed objective qualification. The owner decision remains external."""
import csv
import math
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import numpy as np

from scripts.amhf_p12 import hp_r3_campaign as c, hp_r32_launch as launch, hp_r32_gates as gates
from scripts.amhf_p12.hp_r32_amp_contract import (
    BASE, OBJECTIVE, PRIOR_MANIFEST, PRIOR_REQUEST, SCHEMA, WITNESSES, choose_weight, prior_scale,
)
from scripts.amhf_p12.hp_r32_evidence import trace, zero_count
from scripts.amhf_p12.hp_r3_fit import calibration_groups, _check

DRIVERS = {
    "verify.py": "b076574e73aa94f2fcd5b961620e89aa863d28a2c142e290ef0a5d87ad86ef90",
    "verify_final.py": "336714924a5ec8cd941db0b9f5fcea1df41020d628af7442d8b3c5507c5642cc",
    "nonlinear.py": "53a72d460505a88e8d5072a31388d9d0f170a9dce20d8b50aaa5dc231837530b",
    "prior.py": "01bb012d165a0ff65283e511147b591e94f16d586ec7a7f97b00c09d6b4d228a",
    "common.py": "2362b9840d7d31b4a602d25a87c6b618f3661556855110a9a9dba52b73da17e7",
    "scale.py": "0392e4f5b039656197156a5c421b4899f7e17f75a16be15b0d5e47c97475e547",
    "cal.py": "fbed2abc244222a36a73a28c3baf477244a66599f9af0ccf2eccfcff3d731468",
    "probe.py": "653a4a97b51787f22bd91aaab9dea4c5b5a9b67501ae67f17a07519c7d5c85cc",
    "dry.py": "0c52da6db98ba5e22f602a246bdf9069fbc214c8f743bbe35048ecaf5791d726",
    "final_cal.py": "168d30928e2c81ba8da35a0dcb1b49fc4394afe6348b62c38acd63c654c7563b",
    "final_probe.py": "5970521bd3959a4a3e898f1883e752b85be4d757337678975ebafab3ddbef05b"
}
FIT_HEAD = "3d5f1e8fd7db94afb05e139bef322cc33bfe6ece"


def _live_tree():
    head = c.git("rev-parse", "HEAD")
    if c.git("status", "--porcelain"):
        raise ValueError("Dirty release")
    # Verify that the reuse boundary excludes any change to the physical operators or CUDA.
    audited = {"hp_r32_amplitude", "hp_r32_objective", "hp_r32_amp_contract", "hp_r32_gates",
               "hp_r3_training", "hp_r3_steps", "hp_r3_update"}
    permitted = {f"scripts/amhf_p12/{key}.py" for key in audited}
    permitted.update({"tests/world/test_r32_amplitude_A3.py", "tests/world/test_r32_amplitude_A5.py"})
    if set(c.git("diff", "--name-only", BASE, FIT_HEAD).splitlines()) != permitted:
        raise ValueError("Unexpected change to the qualified operator or data")
    changes = c.git("diff", "--name-only", FIT_HEAD, head).splitlines()
    for path in changes:
        if path not in {"scripts/amhf_p12/hp_r32_amp_evidence.py", "scripts/amhf_p12/hp_r32_launch.py",
                        "tests/world/test_r32_amplitude_release.py"}:
            raise ValueError(f"Unqualified change since FIT: {path}")
    return head


def _check_jobs(root, head, files):
    def read(name):
        return launch._pinned(root / name, files[name])

    for name, digest in DRIVERS.items():
        if c.sha(root / name) != digest:
            raise ValueError(f"Unqualified diagnostic driver {name}")
        files[name] = digest
    for job, mode in (("old42", "prior"), ("scale03", "scale"), ("cal64", "cal"),
                      ("probe", "probe"), ("bounded64", "cal"), ("check42", "probe"), ("zero", "dry")):
        supervisor = "verify_final.py" if job in {"bounded64", "check42", "zero"} else "verify.py"
        driver = ("final_" if job in {"bounded64", "check42"} else "") + mode + ".py"
        folder = root / job
        for key in ("PROGRAM.json", "RECEIPT.json", "run.log"):
            files[job + "/" + key] = c.sha(folder / key)
        program = read(job + "/PROGRAM.json")
        receipt = read(job + "/RECEIPT.json")
        expected_head = BASE if mode == "prior" else head if mode == "dry" else FIT_HEAD
        argv = receipt["argv"]
        if (receipt["head"] != expected_head or receipt["mode"] != mode
                or receipt["status"] != "PASS" or not zero_count(receipt["exit_code"])
                or receipt["schema"] != "amhf.r32.verify/1" or receipt["no_training"] is not True
                or receipt["old_state"] != "read_only" or receipt["gpu"]["vram_free_mib"] < 9216
                or receipt["checkpoint_sha256"] != launch.R31_WEIGHTS
                or receipt["launcher_sha256"] != DRIVERS[supervisor]
                or receipt["driver_sha256"] != DRIVERS[driver]
                or Path(argv[5]).resolve() != (root / driver).resolve()
                or Path(argv[6]).resolve() != folder.resolve() or argv[8] != launch.R31_SPEC
                or receipt["log_sha256"] != files[job + "/run.log"]):
            raise ValueError(f"Invalid amplitude diagnostics: {job}")
        launch._equal({k: receipt[k] for k in program}, program, "Program mismatch")
        for key, digest in receipt["outputs"].items():
            if Path(key).name != key or c.sha(folder / key) != digest:
                raise ValueError(f"Stale {job} evidence")
            files[job + "/" + key] = digest
        result = read(job + "/RESULT.json")
        if not zero_count(result["optimizer_updates"]):
            raise ValueError("Unexpected update during qualification")
        if mode == "prior":
            if result["helper_sha256"] != DRIVERS["nonlinear.py"]:
                raise ValueError("Unverified legacy comparison")
        else:
            launch._equal(result["helpers"], {k: DRIVERS[k] for k in ("nonlinear.py", "common.py")},
                          "Stale diagnostic helper")
            if result["weights"] != launch.WEIGHTS:
                raise ValueError("Wrong warm-start weights")
    return read


def _scale(root, read, s0):
    fit = read("scale03/RESULT.json")
    weight = choose_weight(fit["ratios"])
    edge = read("scale03/EXTREMES.json")
    if ([v["case"] for v in edge] != ["tiny", "mixed", "skew-scale-920", "skew-scale-740", "skew-scale-739"]
            or not all(v["mask"] is (v["case"] != "mixed")
                       and (v["expected"] < 0 if v["mask"] else v["expected"] == 0)
                       and all(math.isclose(v[k], v["expected"], rel_tol=1e-11) for k in ("explicit", "autograd"))
                       for v in edge)):
        raise ValueError("Incomplete amplitude edge probes")
    if (fit["s0"] != s0 or fit["lambda_amp"] != weight or fit["rows"] != 96
            or fit["exact_guard"] is not True or fit["old_rows_match"] is not True
            or fit["scales_sha256"] != c.sha(root / "scale03/scales.csv")):
        raise ValueError("Invalid scale probe")
    with (root / "reference/fit/scales.csv").open(newline="", encoding="utf-8") as stream:
        previous = {(r["recipe"], r["exponent"]): r for r in csv.DictReader(stream)}
    with (root / "scale03/scales.csv").open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    if len(records) != len(previous) or {(r["recipe"], r["exponent"]) for r in records} != previous.keys():
        raise ValueError("Mismatched scale witnesses")
    guards = {}
    for r in records:
        rid = r["recipe"]
        ref = previous[rid, r["exponent"]]
        for name in ("alpha", "ratio", "raw", "raw_energy", "accepted", "orientation", "certified", "standalone"):
            if not math.isclose(float(r[name]), float(ref[name]), rel_tol=1e-12):
                raise ValueError(f"Changed historical metric {name}")
        if (r["policy"] != ref["policy"] or guards.setdefault(rid, r["guard_sha256"]) != r["guard_sha256"]
                or not all(0 <= float(r[k + "_relative"]) <= 1e-10 for k in ("dir", "guard", "amp"))):
            raise ValueError("Unverified scale action or derivative")
        s, alpha, w, mask = (float(r[k]) for k in ("ratio", "alpha", "w", "mask"))
        target = alpha * s
        z = math.log1p(s / s0) - math.log1p(target / s0)
        radial = w * z / math.hypot(1., z) * (s / (s + s0)) * mask
        loss = w * (z*z / (math.hypot(1., z) + 1.)) * mask
        if (mask != 1. or (not alpha and not float(r["rejected_sym_slope"]) < 0)
                or not math.isclose(target, float(r["target"]), rel_tol=1e-11)
                or not math.isclose(radial, float(r["scale_derivative"]), rel_tol=1e-10)
                or not math.isclose(loss, float(r["amplitude"]), rel_tol=1e-10)):
            raise ValueError("Unverified amplitude or radial derivative")
    return weight


def bound_weight(initial, active):
    """Expand the half-norm ceiling to the full FIT sample, ignoring zero contributions."""
    if len(active) != 64 or type(initial) is not float or not 0 < initial < math.inf:
        raise ValueError("Incomplete FIT gradient envelope")
    weight = initial
    nonzero = False
    for row in active.values():
        comp = row["components"]
        base, amp = comp["base_norm"], comp["amp_norm"]
        if not (type(base) is float and type(amp) is float and 0 <= base < math.inf and 0 <= amp < math.inf):
            raise ValueError("Invalid FIT gradient norm")
        if amp > 0:
            nonzero = True
            weight = min(weight, .5 * (base / amp))
    if not nonzero or not weight > 0:
        raise ArithmeticError("Cannot identify a non-dominating weight")
    return weight


def _calibration(read, order, amplitude, *, final=True):
    folder, trial = ("bounded64", "check42") if final else ("cal64", "probe")
    active = read(folder + "/ACTIVE.json")
    cal = read(folder + "/RESULT.json")
    probe = read(trial + "/RESULT.json")
    initial = read("cal64/ACTIVE.json")
    fit = read("scale03/RESULT.json")
    offsets, witnesses = calibration_groups([[(m["loader"], m["indices"]) for m in g] for g in order])
    if (set(active) != set(map(str, offsets)) or len(active) != 64 or cal["active_groups"] != 64
            or cal["links"] != 20 or tuple(witnesses) != WITNESSES or cal["witnesses"] != witnesses
            or cal["offsets"] != offsets or cal["optimizer_state_empty"] is not True
            or probe["exact_repeat"] is not True or set(probe["groups"]) != set(map(str, witnesses))
            or (cal["s0"], cal["lambda_amp"]) != amplitude):
        raise ValueError("Incomplete amplitude gradient calibration")
    for pos, row in active.items():
        gates.check_update(row, math.inf, amplitude=amplitude)
        comp = row["components"]
        if final:
            def isolated(entry):
                return {k: v for k, v in entry["components"].items() if k != "reconstruction_error"}

            launch._equal(isolated(row), isolated(initial[pos]), "Changed isolated component derivatives")
            for field in ("orientation", "certified", "amp", "alpha_positive",
                          "ray_microbatches", "raw_q2", "guard_q2"):
                launch._equal(row[field], initial[pos][field], f"FIT drift: {field}")
            if comp["amp_norm"] > 0 and amplitude[1] > .5 * (comp["base_norm"] / comp["amp_norm"]):
                raise ArithmeticError("Amplitude dominates FIT")
        if (not 0 < row["grad_norm"] < math.inf or not 0 <= comp["reconstruction_error"] < 5e-6
                or not all(0 <= comp[k] < math.inf for k in ("orientation_norm", "certified_norm", "amp_norm"))):
            raise ValueError("Invalid component reconstruction")
        if int(pos) in witnesses:
            _check(row)
            _check(fit["groups"][pos])
            measured = probe["groups"][pos]["stats"]
            _check(measured)
            # Directly measured vector sums and relative error are calibration-only fields.
            repeated = {**row, "components": {k: v for k, v in comp.items()
                                               if k not in ("base_norm", "reconstruction_error")}}
            repeated.pop("elapsed_s")
            launch._equal(repeated, {k: v for k, v in measured.items() if k != "elapsed_s"},
                          "Changed gradient or action between runs")
            if (not comp["amp_norm"] or not math.isclose(comp["base_norm"] / comp["amp_norm"],
                                                        fit["ratios"][pos], rel_tol=1e-10)):
                raise ArithmeticError("Unreproduced FIT gradient ratio")
    norms = [active[str(i)]["grad_norm"] for i in offsets]
    clip = float(np.quantile(norms, .9, method="linear"))
    if (clip != cal["clip_q90"] or clip != probe["clip"]
            or cal["active_rows"] != sum(r["alpha_positive"] for r in active.values())
            or cal["would_clip"] != sum(x > clip for x in norms)):
        raise ValueError("Incorrect q90 or activity counts")
    for cases in (read("old42/RESULT.json")["scenarios"], probe["groups"]["42"]["scenarios"]):
        keys = [x["recipe"] for x in cases["base"]["rows"]]
        for rate in ("base", "1e-05", "0.0002"):
            case = cases[rate]
            if (len(set(keys)) != 8 or keys != [x["recipe"] for x in case["rows"]]
                    or case["accepted"] != sum(x["alpha"] > 0 for x in case["rows"])
                    or not math.isclose(case["mean"]["certified"], case["q2"]["guard"], rel_tol=1e-10)):
                raise ValueError("Incomplete first-step replay")
    return cal


def _links(files, folder, trial, calibration, replay):
    """Both the rejected and the effective weight must point to the same FIT evidence."""
    if (calibration["scale_sha256"] != files["scale03/RESULT.json"]
            or replay["calibration_sha256"] != files[folder + "/RESULT.json"]
            or (folder == "bounded64" and calibration["fit64_sha256"] != files["cal64/ACTIVE.json"])):
        raise ValueError(f"Broken amplitude evidence chain: {folder}")
    launch._equal(calibration["evidence"], {key: files[folder + "/" + key]
                                           for key in ("ACTIVE.json", "ADAMW.json", "blocks.csv")},
                  "Incorrect calibration tables")
    launch._equal(replay["tables"], {key: files[trial + "/" + key] for key in ("tensors.csv", "roles.csv")},
                  "Incorrect AdamW tables")


def _initial_rates(prior_rates, estimates, offsets):
    """Keep the schedule, recompute all first-step projections on the released objective."""
    roles = [item["role"] for item in prior_rates]
    if (len(roles) != 6 or len(set(roles)) != 6 or len(estimates) != 64
            or set(estimates) != set(map(str, offsets))):
        raise ValueError("Incomplete AdamW projection")
    values = {role: [] for role in roles}
    for group in estimates.values():
        for phase, key in (("initial", "first_lr"), ("peak", "peak_lr")):
            if [r["role"] for r in group[phase]] != roles:
                raise ValueError("Unexpected AdamW role order")
            for rate, row in zip(prior_rates, group[phase], strict=True):
                value = row["relative_step"]
                if (type(value) is not float or not 0 <= value < math.inf or row["lr"] != rate[key]):
                    raise ValueError("Invalid projected AdamW rate or step")
                if phase == "initial":
                    values[row["role"]].append(value)
    return [dict(rate, predicted_first_relative_median=median(values[rate["role"]])) for rate in prior_rates]


def qualify(root, kit):
    """Derive the only admissible request. This function grants no permission."""
    head = _live_tree()
    old, order, warm, historical = launch.archive(kit)
    reference = root / "reference"
    s0 = prior_scale(reference)
    manifest = launch._pinned(reference / "MANIFEST.json", PRIOR_MANIFEST)
    prior = launch._pinned(reference / "WARM_REQUEST.json", PRIOR_REQUEST)
    files = {"reference/MANIFEST.json": PRIOR_MANIFEST}
    for path in ("WARM_REQUEST.json", "warm/IDENTITY.json", "warm/ROWS.json", "fit/scales.csv",
                 "fit/roles.csv", "fit/tensors.csv", "FIT_SUMMARY.json", "native/RESULT.json",
                 "screen/screen.jsonl", "screen/RESULT.json"):
        files["reference/" + path] = manifest["files"][path]
        if c.sha(reference / path) != files["reference/" + path]:
            raise ValueError(f"Stale historical binding {path}")
    if prior["source"]["public_head"] != BASE or prior["authorization"]["training"] is not False:
        raise ValueError("Incorrect historical release")
    read = _check_jobs(root, head, files)
    trace(reference / "screen/screen.jsonl", order, read("reference/screen/RESULT.json")["worst_closure"])
    initial = _scale(root, read, s0)
    tentative = _calibration(read, order, (s0, initial), final=False)
    _links(files, "cal64", "probe", tentative, read("probe/RESULT.json"))
    weight = bound_weight(initial, read("cal64/ACTIVE.json"))
    amplitude = dict(s0=s0, lambda_amp=weight)
    cal = _calibration(read, order, (s0, weight))
    _links(files, "bounded64", "check42", cal, read("check42/RESULT.json"))
    optimizer = dict(old["optimizer"], clip_norm=cal["clip_q90"])
    ident = read("zero/IDENTITY.json")
    expected = read("reference/warm/IDENTITY.json")
    for key in ("graph", "lower_level", "binaries"):
        launch._equal(ident["route"][key], expected["route"][key], "Changed mechanics or library")
    if ident["route"]["git_tree"] != c.git("rev-parse", "HEAD^{tree}"):
        raise ValueError("Stale tree")
    launch._equal(ident, dict(expected, amplitude=amplitude, optimizer=optimizer, head=head,
                             objective=OBJECTIVE, route=ident["route"]), "Changed warm state")
    fit_route = read("cal64/IDENTITY.json")["route"]
    if fit_route["git_tree"] != c.git("rev-parse", FIT_HEAD + "^{tree}"):
        raise ValueError("Stale FIT route")
    for key in ("graph", "lower_level", "binaries"):
        launch._equal(fit_route[key], ident["route"][key], "Changed FIT route")
    for name, digest in fit_route["sources"].items():
        if name != "scripts/amhf_p12/hp_r32_launch.py" and ident["route"]["sources"].get(name) != digest:
            raise ValueError(f"Unverified runtime dependency {name}")
    for task in ("scale03", "cal64", "probe", "bounded64", "check42"):
        diag = read(task + "/IDENTITY.json")
        config = dict(optimizer, clip_norm="UNCALIBRATED_NO_UPDATE")
        if task == "probe":
            config = dict(optimizer, clip_norm=read("cal64/RESULT.json")["clip_q90"])
        if task == "check42":
            config = optimizer
        pair = amplitude if task != "scale03" else dict(amplitude, lambda_amp=1.)
        if task in ("cal64", "probe"):
            pair = dict(amplitude, lambda_amp=initial)
        launch._equal(diag, dict(ident, amplitude=pair, optimizer=config, head=FIT_HEAD,
                                 route=read("cal64/IDENTITY.json")["route"]), "Unbound FIT identity")
    rows = read("zero/ROWS.json")
    launch.check_rows(rows, warm)
    launch._equal(rows, read("reference/warm/ROWS.json"), "Changed historical control")
    dry = read("zero/RESULT.json")
    gate = gates.check_slice(rows, rows, historical)
    launch._equal(read("zero/GATE.json"), gate, "Unverified warm control")
    launch._equal(dry["checks"], gate["checks"], "Inconsistent warm vetoes")
    launch._equal(dry["standalone"], gate["standalone"], "Inconsistent standalone")
    launch._equal(dry["scheduler"], prior["scheduler"], "Changed fresh schedule")
    launch._equal(dry["checks"]["original"], prior["controls"]["initial_legacy_vetoes"], "Changed vetoes")
    if (dry["status"] != "VERIFIED_ZERO_UPDATES" or dry["authorization"] is not False
            or dry["check_zero_repeat"] is not True or dry["rows_sha256"] != files["zero/ROWS.json"]
            or dry["same_warm"] != 120 or dry["rows"] != 120 or dry["source_sha256"] != launch.R31_WEIGHTS):
        raise ValueError("Invalid warm preflight")
    source = dict(prior["source"], public_head=head, source_tree=ident["route"]["git_tree"],
                  route_revision=ident["route"]["revision"], objective=OBJECTIVE, term_weights=[.5, .5, weight],
                  terms=["orientation", "certified", "amplitude"])
    clipping = dict(prior["clipping"], gradient_sha256=files["bounded64/ACTIVE.json"],
                    limit=cal["clip_q90"], active_rows=cal["active_rows"], would_clip=cal["would_clip"])
    run = {k: v for k, v in prior["run"].items() if k != "evidence_sha256"}
    run.update(preallocated_run_directory=launch.RUN, screen_sha256=files["reference/screen/screen.jsonl"])
    controls = dict(prior["controls"], warm_baseline_sha256=files["zero/ROWS.json"],
                    rank_reference_sha256=files["zero/ROWS.json"])
    rates = _initial_rates(prior["actual_initial_rates"], read("bounded64/ADAMW.json"), cal["offsets"])
    request = dict(prior, actual_initial_rates=rates, schema=SCHEMA, amplitude=amplitude, optimizer=optimizer, source=source,
                   predecessor_sha256=PRIOR_REQUEST, predecessor_manifest_sha256=PRIOR_MANIFEST,
                   archive_sha256=launch.ARCHIVE, runtime_evidence=files, clipping=clipping,
                   controls=controls, run=run, required_owner_action=launch.ACTION,
                   teacher="frozen alpha*s, resolved inactive zero, ambiguous excluded, fatal stops",
                   weight_rule="min(0.25 median of 4, 0.5 minimum over 64) of FIT base/amp parameter gradient norm ratios",
                   calibration_head=FIT_HEAD)
    return SimpleNamespace(request=request, identity=ident, order=order, rows=rows, original=historical)
