"""Check the contents of the seven preflight jobs, not just their pin format."""
import hashlib
import json
import math
from pathlib import Path

from scripts.amhf_p12 import hp_r3_campaign as c
from scripts.amhf_p12.hp_r32_calibration import _witness
from scripts.amhf_p12.hp_r32_gates import check_update
from scripts.amhf_p12.hp_r32_verify import R31_SPEC, R31_WEIGHTS
from scripts.amhf_p12.hp_r3_fit import calibration_groups

MODES = dict(screen="signals", calibration="calibrate", warm="warm", native="applicable",
             fit="fit", profile="profile", interval="interval")
# Exact 68-case native inventory: 67 PASS, CUDA graph on CPU alone is inapplicable.
NATIVE = "650519bd5329b6958b94d395a14b08f9128fe133cd9bb00b4d0c44b0077ac83a"


def jobs(root, read, head, files):
    for job, mode in MODES.items():
        program = read(job + "/PROGRAM.json")
        receipt = read(job + "/RECEIPT.json")
        if (receipt["head"] != head or receipt["status"] != "PASS" or receipt["exit_code"] != 0
                or receipt["mode"] != mode or receipt["schema"] != "amhf.r32.verify/1"
                or any(receipt[k] != v for k, v in program.items())
                or receipt["no_training"] is not True or receipt["checkpoint_sha256"] != R31_WEIGHTS
                or Path(receipt["argv"][6]).resolve() != (root / job).resolve()
                or receipt["argv"][8] != R31_SPEC
                or c.sha(Path(receipt["argv"][5])) != receipt["driver_sha256"]
                or c.sha(root / job / "run.log") != receipt["log_sha256"]):
            raise ValueError(f"Unqualified release: {job}")
        outputs = receipt["outputs"]
        if ("interval/receipt.json" if job == "interval" else "RESULT.json") not in outputs:
            raise ValueError("Missing job output binding")
        for name, digest in outputs.items():
            path = (root / job / name).resolve(strict=True)
            if not path.is_relative_to((root / job).resolve()) or c.sha(path) != digest:
                raise ValueError(f"Stale {job} evidence")
            files[job + "/" + name] = digest


def native_interval(read, head):
    interval = read("interval/interval/receipt.json")
    native = read("native/RESULT.json")
    cases = json.dumps(sorted(native["tests"]), separators=(",", ":")).encode()
    if (native["status"] != 0 or hashlib.sha256(cases).hexdigest() != NATIVE
            or interval["status"] != "PASS_B16_THREE_WAY_PHYSICAL_INTERVAL"
            or interval["promotion"] is not False or interval["head"] != head
            or interval["checkpoint_sha256"] != R31_WEIGHTS
            or {k: v["route"] for k, v in interval["arms"].items()} != dict(
                r32_neural="WARM_ITERATIVE", r32_classical="R32_CLASSICAL_ITERATIVE",
                r32_schur="REFERENCE_DIRECT_NATIVE")):
        raise ValueError("Missing B16 or native qualification")


def trace(path, order, worst):
    maximum = 0.
    with path.open(encoding="utf-8") as stream:
        for i, group in enumerate(order):
            for j, micro in enumerate(group):
                row = stream.readline()
                if not row:
                    raise ValueError("Incomplete R3.2 screen trace")
                offset, index, loader, recipes, errors, checks = json.loads(row)
                if ((offset, index, loader, recipes) != (i, j, micro["loader"], micro["recipes"])
                        or len(checks) != 2 or [v["index"] for v in checks] != [0, 1]
                        or [v["compensated"] for v in checks] != errors
                        or any(len(e) != 2 or not all(0 <= v < c.STRICT_LIMIT for v in e) for e in errors)):
                    raise ValueError("Unverified R3.2 microbatch")
                maximum = max(maximum, *(max(e) for e in errors))
        if stream.read() or maximum != worst:
            raise ValueError("Inconsistent R3.2 screen maximum or count")


def probes(read, weights, order):
    fit = read("fit/RESULT.json")
    profile = read("profile/RESULT.json")
    calibration = read("calibration/RESULT.json")
    active = read("calibration/ACTIVE.json")
    cold = read("calibration/COLD.json")
    offsets, witnesses = calibration_groups([[(m["loader"], m["indices"]) for m in g] for g in order])
    expected = set(map(str, witnesses))
    if (fit["status"] != "DIAGNOSTIC" or fit["optimizer_updates"] != 0 or fit["weights"] != weights
            or fit["source"] != R31_WEIGHTS or fit["scratch_first_steps"] != 8
            or set(fit["groups"]) != expected or set(cold) != expected or "42" not in expected
            or profile["status"] != "PROFILED_NO_TRAINING" or profile["optimizer_updates"] != 0
            or profile["optimizer_state_empty"] is not True or profile["repeat_exact"] is not True
            or profile["diagnostic_model"] != weights or profile["offsets"] != [0, 42]
            or calibration["status"] != "CALIBRATED_NO_TRAINING" or calibration["rows"] != 512
            or set(active) != set(map(str, offsets)) or calibration["witnesses"] != witnesses):
        raise ValueError("Wrong scope or missing probes")
    for pos, group in active.items():
        check_update(group, math.inf)
        if pos in expected:
            _witness(cold[pos], cold=True)
            _witness(group, cold=False)
            fresh = fit["groups"][pos]["stats"]
            _witness(fresh, cold=False)
            compare(group, fresh)
    for mode in ("ordinary", "attribution", "witness"):
        groups = profile["passes"][mode]["groups"]
        if set(groups) != {"0", "42"}:
            raise ValueError("Missing profile group")
        for pos, group in groups.items():
            if mode == "witness":
                _witness(group["stats"], cold=False)
            compare(active[pos], group["stats"])


def compare(reference, measured):
    for key in ("gradient_sha256", "losses_sha256", "grad_norm", "alpha_positive", "ray_microbatches"):
        if reference[key] != measured[key]:
            raise ValueError(f"Failed deterministic replay: {key}")
