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
DRIVERS = {
    "screen": "c8d24c1d2be070755daa56dd9f674cbfb66bb21b6dfb649075112047254e9b80",
    "calibration": "2aa25a6c08bcced116e619d2f3f362a8eaf1f122abdb4ab8538d1fcbbd8eb0ad",
    "warm": "a7140999582c062a4fd1e423958b792632c8badfdc448ba5d36807ba19bab813",
    "native": "f37c021e8edc7a7a9a7e60ee649273a5e09e9b41bac454dab52faa045883bc2c",
    "fit": "745fc4909019708ecab0ff7638ebb420824d883d665a1cd2149c5a2e8f444417",
    "profile": "27c8ca5e68100a46b0ce083be477054a430b9732ca3a1ae1129ea6bd647e5103",
    "interval": "8fc1575f73fc0bbbff596f1a125fc87720ae54e257d03c7602f5a149603da997"
}
SUPERVISOR = "0b82b3d64f37ae8126b1e0174cd67ca910234d3fb9aa58371d03f056976f9224"
# Exact 68-case native inventory: 67 PASS, CUDA graph on CPU alone is inapplicable.
NATIVE = "650519bd5329b6958b94d395a14b08f9128fe133cd9bb00b4d0c44b0077ac83a"


def zero_count(value):
    """JSON booleans must never certify a zero return code or update count."""
    return type(value) is int and value == 0


def jobs(root, read, head, files):
    for job, mode in MODES.items():
        program = read(job + "/PROGRAM.json")
        receipt = read(job + "/RECEIPT.json")
        required = {"schema", "mode", "argv", "head", "cwd", "launcher_sha256", "driver_sha256",
                    "proof_sha256", "checkpoint_sha256", "question", "timeout_s", "stop", "acceptance",
                    "llm_usage", "old_state", "no_training"}
        if (set(program) != required or receipt["launcher_sha256"] != SUPERVISOR
                or receipt["driver_sha256"] != DRIVERS[job] or receipt["old_state"] != "read_only"
                or type(receipt["exit_code"]) is not int or receipt["gpu"]["vram_free_mib"] < 9216
                or receipt["head"] != head or receipt["status"] != "PASS" or receipt["exit_code"] != 0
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
    if (not zero_count(native["status"]) or hashlib.sha256(cases).hexdigest() != NATIVE
            or interval["status"] != "PASS_B16_THREE_WAY_PHYSICAL_INTERVAL"
            or interval["promotion"] is not False or interval["head"] != head
            or interval["checkpoint_sha256"] != R31_WEIGHTS
            or {k: v["route"] for k, v in interval["arms"].items()} != dict(
                r32_neural="WARM_ITERATIVE", r32_classical="R32_CLASSICAL_ITERATIVE",
                r32_schur="REFERENCE_DIRECT_NATIVE")):
        raise ValueError("Missing B16 or native qualification")
    modes = ["r32_neural", "r32_classical", "r32_schur"]
    pairs = {f"{a}_vs_{b}" for i, a in enumerate(modes) for b in modes[i+1:]}
    phases = ["FULL", "HALF1", "HALF2"]
    if interval["order"] != modes or set(interval["comparison"]) != pairs:
        raise ValueError("Incomplete B16 controls")
    for mode in modes:
        row = read(f"interval/interval/{mode}/receipt.json")
        arm = interval["arms"][mode]
        if (row["arm"] != mode or row["status"] != "PASS_B16_PHYSICAL_INTERVAL"
                or row["verdict"]["status"] != "PASS" or row["verdict"]["errors"] != []
                or row["route"] != arm["route"] or row["learned_accepted"] is not (mode == modes[0])
                or row["learned_accepted"] != arm["learned_accepted"]
                or [p["phase"] for p in row["phase_receipts"]] != phases):
            raise ValueError("Contradictory physical receipt")
    for pair in interval["comparison"].values():
        if set(pair["phases"]) != set(phases) or pair["causal_HALF2"] is not True:
            raise ValueError("Missing B16 phase comparison")


def trace(path, order, worst):
    maximum = 0.
    with path.open(encoding="utf-8") as stream:
        for i, group in enumerate(order):
            for j, micro in enumerate(group):
                row = stream.readline()
                if not row:
                    raise ValueError("Incomplete R3.2 screen trace")
                offset, index, loader, recipes, errors, checks = json.loads(row)
                if (any(type(v) is not int for v in (offset, index, loader, *(x["index"] for x in checks)))
                        or (offset, index, loader, recipes) != (i, j, micro["loader"], micro["recipes"])
                        or len(checks) != 2 or [v["index"] for v in checks] != [0, 1]
                        or [v["compensated"] for v in checks] != errors
                        or any(len(e) != 2 or not all(type(v) in (float, int) and 0 <= v < c.STRICT_LIMIT
                                                     for v in e)
                               for e in errors + [v["compensated"] for v in checks])):
                    raise ValueError("Unverified R3.2 microbatch")
                maximum = max(maximum, *(max(e) for e in errors))
        if stream.read() or type(worst) not in (int, float) or maximum != worst:
            raise ValueError("Inconsistent R3.2 screen maximum or count")


def _checked_witness(row, *, cold):
    values = row["components"]
    a, b = values["orientation_norm"], values["certified_norm"]
    cos = values["cosine"]
    for value in (a, b, row["vjp_error"], row["modal_error"], row["mechanical_error"], row["grad_norm"]):
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("Invalid derivative evidence")
    if cos is not None and (type(cos) not in (int, float) or not -1 <= cos <= 1):
        raise ValueError("Invalid gradient cosine")
    _witness(row, cold=cold)
    expected = math.sqrt(a*a + b*b + 2*a*b*(cos or 0.)) / 2
    # Analytic VJP vs autograd is subject to the same existing 5e-6 contract.
    if not math.isclose(row["grad_norm"], expected, rel_tol=5e-6):
        raise ValueError("Inconsistent component norms")


def probes(read, weights, order):
    fit = read("fit/RESULT.json")
    profile = read("profile/RESULT.json")
    calibration = read("calibration/RESULT.json")
    active = read("calibration/ACTIVE.json")
    cold = read("calibration/COLD.json")
    offsets, witnesses = calibration_groups([[(m["loader"], m["indices"]) for m in g] for g in order])
    expected = set(map(str, witnesses))
    if (fit["status"] != "DIAGNOSTIC" or not zero_count(fit["optimizer_updates"]) or fit["weights"] != weights
            or fit["source"] != R31_WEIGHTS or fit["scratch_first_steps"] != 8
            or set(fit["groups"]) != expected or set(cold) != expected or "42" not in expected
            or profile["status"] != "PROFILED_NO_TRAINING" or not zero_count(profile["optimizer_updates"])
            or profile["optimizer_state_empty"] is not True or profile["repeat_exact"] is not True
            or profile["diagnostic_model"] != weights or profile["offsets"] != [0, 42]
            or calibration["status"] != "CALIBRATED_NO_TRAINING" or calibration["rows"] != 512
            or set(active) != set(map(str, offsets)) or calibration["witnesses"] != witnesses):
        raise ValueError("Wrong scope or missing probes")
    for pos, group in active.items():
        check_update(group, math.inf)
        if pos in expected:
            _checked_witness(cold[pos], cold=True)
            _checked_witness(group, cold=False)
            fresh = fit["groups"][pos]["stats"]
            _checked_witness(fresh, cold=False)
            compare(group, fresh)
    for mode in ("ordinary", "attribution", "witness"):
        groups = profile["passes"][mode]["groups"]
        if set(groups) != {"0", "42"}:
            raise ValueError("Missing profile group")
        for pos, group in groups.items():
            if mode == "witness":
                _checked_witness(group["stats"], cold=False)
            compare(active[pos], group["stats"])


def compare(reference, measured):
    for key in ("gradient_sha256", "losses_sha256", "grad_norm", "alpha_positive", "ray_microbatches",
                "orientation", "certified", "loss", "raw_q2", "guard_q2"):
        if reference[key] != measured[key]:
            raise ValueError(f"Failed deterministic replay: {key}")
    if "components" in measured and reference["components"] != measured["components"]:
        raise ValueError("Component replay changed")
