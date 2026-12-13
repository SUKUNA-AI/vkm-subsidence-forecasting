"""Frozen R3.2 pilot checks. Both references are TRAIN controls, only warm supplies rank."""
from collections import Counter, defaultdict
from math import fsum, isclose, isfinite

from scripts.amhf_p12 import hp_coverage, hp_r3_runtime as runtime

SCHEMA = "amhf.r32.solver/1"
AMPLITUDE_OBJECTIVE = "r32_energy_orientation_certified_amplitude_v2"
CHECKS = (64, 128, 256, 512)
STRICT = (256, 512)
_REFUSALS = frozenset({"INACTIVE_RAY", "NONPOSITIVE_RESIDUAL_SLOPE", "FREE_ENERGY_REJECTED",
                       "ENERGY_SEARCH_EXHAUSTED", "UNCHANGED_SEED", "NO_RESOLVED_RESIDUAL_GAIN",
                       "GAIN_BELOW_ROUNDOFF"})


def _nonnegative(value):
    return type(value) in (float, int) and isfinite(value) and value >= 0


def standalone(rows):
    """Match the warm request's nearest-rank p95 and worst twelve rows."""
    groups = defaultdict(list)
    for row in rows:
        q = row.get("q_standalone")
        if not _nonnegative(q):
            raise ValueError("Missing or unresolved R3.2 standalone action")
        groups[row["operator_id"]].append(q)
    if len(groups) != 20 or any(len(group) != 6 for group in groups.values()):
        raise ValueError("Expected 20 R3.2 operators with six TRAIN tasks each")
    pooled = sorted(q for group in groups.values() for q in group)
    return dict(macro=fsum(fsum(group) / 6 for group in groups.values()) / 20,
                p95=pooled[113], tail_mean=fsum(pooled[-12:]) / 12, maximum=pooled[-1])


_ACTIONS = ("base", "anchor", "raw", "nnls", "guarded", "local")
_ERRORS = tuple(f"q_{action}" for action in _ACTIONS) + tuple(
    f"{action}_{metric}" for action in _ACTIONS for metric in ("energy", "residual", "motion"))
_LABELS = ("operator_id", "operator_sha256", "operator_group", "recipe_id", "parent_id",
           "stage_id", "carrier", "origin", "complexity", "direction", "lineage", "layer",
           "state_sha256", "x_sha256", "b_sha256", "r_sha256", "anchor_sha256", "remaining_sha256")


def validate_rows(rows, *, historical=False):
    """Validate all emitted diagnostics, including those outside the paired rank."""
    if len(rows) != 120:
        raise ValueError("Incomplete R3.2 TRAIN monitor")
    unsigned = (*_ERRORS, "scale", "alpha", "b_norm", "r_norm")
    labels = _LABELS
    signed = ("force_cosine",)
    if not historical:
        unsigned += ("q_standalone", "alpha_r")
        signed += ("work", "curvature")
        labels += ("ray_policy", "ray_reason")
    for row in rows:
        for key in unsigned:
            if not _nonnegative(row.get(key)):
                raise ValueError(f"Invalid R3.2 TRAIN metric {key}")
        for key in signed:
            if type(row.get(key)) not in (int, float) or not isfinite(row[key]):
                raise ValueError(f"Invalid R3.2 TRAIN metric {key}")
        weights = row.get("anchor_weights")
        if (any(type(row.get(k)) is not str or not row[k].strip() for k in labels)
                or any(type(row.get(k)) is not int or row[k] < 0 for k in ("parent_index", "recipe_index"))
                or type(row.get("stage")) not in (str, int) or not _nonnegative(row.get("dt_s"))
                or type(weights) is not list or len(weights) != 2
                or any(type(w) not in (int, float) or not isfinite(w) for w in weights)):
            raise ValueError("Invalid R3.2 TRAIN input binding")
        if (type(row.get("physical_ok")) is not bool or row.get("anchor_energy_ok") is not True
                or row.get("learned_used") is not (row["alpha"] > 0)
                or row.get("resolved_gain") is not row["learned_used"]):
            raise ValueError("Invalid R3.2 physical or learned action flags")
        if not historical:
            active = row["learned_used"]
            if (row["ray_reason"] not in ({"IMPROVED"} if active else _REFUSALS)
                    or row["ray_policy"] not in (("free", "energy") if active else ("fallback",))
                    or row["alpha"] > row["alpha_r"]
                    or (row["ray_policy"] == "free" and row["alpha"] != row["alpha_r"])):
                raise ValueError("Unresolved or inconsistent R3.2 ray decision")


def references(warm, original=None):
    validate_rows(warm)
    if original is not None:
        validate_rows(original, historical=True)
    standalone(warm)
    for field in ("parent_id", "recipe_id"):
        ids = {row.get(field) for row in warm}
        if len(ids) != 120 or any(type(key) is not str or not key.strip() for key in ids):
            raise ValueError(f"Expected 120 distinct R3.2 monitor {field} values")
    for base in (warm,) if original is None else (warm, original):
        if (not all(row["physical_ok"] is True for row in base)
                or runtime.monitor_summary(warm, base)["rank"] is None):
            raise ValueError("Unsafe or unrankable R3.2 reference")


def check_slice(rows, warm, original):
    """Return one warm decision, retaining each independent set of vetoes."""
    validate_rows(rows)
    references(warm, original)
    before, now = standalone(warm), standalone(rows)
    historical = runtime.pilot_gate(rows, original)
    decision = runtime.pilot_gate(rows, warm)
    for gate in (historical, decision):
        if (gate["passed"] is not (not gate["vetoes"]) or gate["admissible"] is not gate["passed"]
                or gate["rank"] is None):
            raise ValueError("Incomplete R3.2 paired decision")
    checks = dict(original=historical["vetoes"], warm=decision["vetoes"],
                  standalone=[key for key, value in now.items() if value > before[key]])
    vetoes = [f"{source}:{reason}" for source, reasons in checks.items() for reason in reasons]
    return dict(decision, checks=checks, standalone=now, vetoes=vetoes, passed=not vetoes,
                admissible=not vetoes, decision="HOLD" if vetoes else "GO")


def check_plan(projection, warm):
    """Reconcile the bound loader prefix with the exact pinned recipes before step one."""
    bound = projection.bound
    recipes, parents, loaders = set(), set(), {}
    for step, (order, update) in enumerate(zip(
            bound.order[:512], projection.plan["window"][:512], strict=True), 1):
        if tuple((b["loader_group"], tuple(b["indices"])) for b in update) != order:
            raise ValueError("R3.2 pilot loader order differs from the pinned plan")
        for row in hp_coverage._update_rows(update):
            recipes.add(row["recipe_id"])
            parents.add(row["parent_id"])
            loader = update[0]["loader_group"]
            if loaders.setdefault(loader, row["operator_id"]) != row["operator_id"]:
                raise ValueError("R3.2 loader changed operator identity")
        cursor = bound.cursor(step)
        if not (cursor.presentations == cursor.unique_parents == len(recipes) == len(parents) == step * 8):
            raise ValueError("Incomplete R3.2 recipe or parent coverage")
    if (len(recipes) != 4096 or len(loaders) != 20 or set(loaders.values()) != {r["operator_id"] for r in warm}
            or recipes.intersection(r["recipe_id"] for r in warm)
            or parents.intersection(r["parent_id"] for r in warm)):
        raise ValueError("Wrong R3.2 operator support or TRAIN monitor overlap")


def validate_amplitude(pair):
    if (type(pair) is not tuple or len(pair) != 2
            or any(type(x) is not float or not isfinite(x) or x <= 0 for x in pair)):
        raise ValueError("Expected finite positive R3.2 amplitude (s0, lambda_amp)")
    return pair


def session_amplitude(session):
    """Bind the optional objective to every loader, including unsampled groups."""
    identity = getattr(session, "identity", {})
    batches = getattr(session, "batches", ())
    expected = None
    if identity.get("objective") == AMPLITUDE_OBJECTIVE and "amplitude" not in identity:
        raise PermissionError("Missing R3.2 amplitude identity")
    if "amplitude" in identity:
        cfg = identity["amplitude"]
        if (identity.get("schema") != SCHEMA or type(cfg) is not dict
                or set(cfg) != {"s0", "lambda_amp"} or not batches):
            raise PermissionError("Invalid R3.2 amplitude identity or missing loaders")
        expected = validate_amplitude((cfg["s0"], cfg["lambda_amp"]))
    for batch in batches:
        pair = getattr(batch, "r32_amplitude", None)
        if pair is not None:
            validate_amplitude(pair)
        if pair != expected or (pair is not None and not getattr(batch, "r32_enabled", False)):
            raise PermissionError("R3.2 batch and amplitude identity disagree")
    return expected


_AUTO = object()


def check_update(stats, clip_norm, *, amplitude=_AUTO):
    for key in ("loss", "raw_q2", "guard_q2", "grad_norm", "elapsed_s",
                "orientation", "certified", "alpha_mean"):
        if not _nonnegative(stats.get(key)):
            raise FloatingPointError(f"Missing or invalid R3.2 metric {key}")
    expected = .5 * (stats["orientation"] + stats["certified"])
    pair = None
    if any(key in stats for key in ("amp", "lambda_amp", "s0")):
        pair = validate_amplitude((stats.get("s0"), stats.get("lambda_amp")))
        if not _nonnegative(stats.get("amp")):
            raise FloatingPointError("Missing or invalid R3.2 amplitude loss")
        expected += pair[1] * stats["amp"]
    if amplitude is not _AUTO:
        if amplitude is not None:
            validate_amplitude(amplitude)
        if pair != amplitude:
            raise ValueError("R3.2 update and amplitude identity disagree")
    active = stats.get("alpha_positive")
    if (type(active) is not int or not 0 <= active <= 8
            or (stats["alpha_mean"] > 0) != (active > 0)
            or stats.get("clipped") is not (stats["grad_norm"] > clip_norm)
            or not isclose(stats["loss"], expected, rel_tol=1e-12)):
        raise FloatingPointError("Inconsistent R3.2 update metrics")

    batches = stats.get("ray_microbatches")
    if type(batches) is not list or len(batches) != 4:
        raise ValueError("Missing R3.2 ray microbatches")
    totals = {"policies": Counter(), "reasons": Counter()}
    for index, batch in enumerate(batches):
        if type(batch.get("micro")) is not int or batch["micro"] != index:
            raise ValueError("Out-of-order R3.2 ray diagnostics")
        for key, total in totals.items():
            counts = batch.get(key)
            if (type(counts) is not dict or any(type(label) is not str or not label.strip()
                                               or type(n) is not int or n <= 0 for label, n in counts.items())
                    or sum(counts.values()) != 2):
                raise ValueError(f"Incomplete R3.2 ray {key}")
            total.update(counts)
        if (set(batch["reasons"]) - _REFUSALS - {"IMPROVED"}
                or batch["reasons"].get("IMPROVED", 0) != 2 - batch["policies"].get("fallback", 0)):
            raise ValueError("Inconsistent R3.2 action and reason")
    policies = totals["policies"]
    if (set(policies) - {"free", "energy", "fallback"} or policies["free"] + policies["energy"] != active
            or any(hp_coverage._encode(stats.get(f"ray_{key}")) != hp_coverage._encode(total)
                   for key, total in totals.items())):
        raise ValueError("Inconsistent or fatal R3.2 group decisions")
