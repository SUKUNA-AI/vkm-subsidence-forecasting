"""Owner-gated R3.2 amplitude correction. Shared by no-step probes and warm runtime."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import numpy as np

from scripts.amhf_p12 import hp_r3_campaign as c, hp_r32_launch as launch
from scripts.amhf_p12.hp_r32_gates import session_amplitude

BASE = "aef23c69e6a63e5808adffa15e09af16c9b4b144"
PRIOR_MANIFEST = "7346298175e728b410a54eef7cbefb1e2569d9307346ce770528ae6f96638a3f"
PRIOR_REQUEST = "1ba732b1ed82bee256d72313ea4e6e62beb77a53a1502746ec7a3cd06bab5829"
OBJECTIVE = "r32_energy_orientation_certified_amplitude_v2"
SCHEMA = "amhf.r32.warm-request/3"
WITNESSES = (0, 42, 70, 126)
S0 = 0.8148148742128007


def prior_scale(root):
    """Recover the one reference scale from the unmodified FIT rows."""
    manifest = launch._pinned(root / "MANIFEST.json", PRIOR_MANIFEST)
    name = "fit/scales.csv"
    if c.sha(root / name) != manifest["files"][name]:
        raise ValueError("Invalid FIT scale evidence")
    with (root / name).open(encoding="utf-8", newline="") as stream:
        active = [float(r["ratio"]) * float(r["alpha"]) for r in csv.DictReader(stream)
                  if int(r["exponent"]) == 0 and float(r["alpha"]) > 0]
    if len(active) != 21 or median(active) != S0:
        raise ValueError("Inconsistent amplitude reference")
    return S0


def choose_weight(ratios):
    """FIT-only gradient ratios ||(g_o+g_c)/2|| / ||g_a|| at the four frozen offsets."""
    if set(ratios) != set(map(str, WITNESSES)):
        raise ValueError("Unexpected amplitude FIT sample")
    values = list(ratios.values())
    if not all(type(v) is float and 0 < v < math.inf for v in values):
        raise ValueError("Unresolved amplitude gradient")
    value = min(.25 * median(values), .5 * min(values))
    if value == 0:
        raise ArithmeticError("Unrepresentable amplitude weight")
    return value


def configure(session, weight):
    if session.identity.get("model_hash") != launch.WEIGHTS or session.optimizer.state:
        raise PermissionError("Amplitude route requires fresh warm parameters")
    config = dict(s0=S0, lambda_amp=weight)
    session.identity.update(objective=OBJECTIVE, amplitude=config)
    for batch in session.batches:
        batch.r32_amplitude = (S0, weight)
    session_amplitude(session)
    return session


def prepare(spec_path, request, order):
    if request.get("schema") != SCHEMA or request["source"]["objective"] != OBJECTIVE:
        raise PermissionError("Expected the amplitude revision")
    session = launch.prepare(spec_path, request, order)
    configure(session, request["amplitude"]["lambda_amp"])
    launch._equal(session.identity["amplitude"], request["amplitude"], "Changed amplitude binding")
    return session
