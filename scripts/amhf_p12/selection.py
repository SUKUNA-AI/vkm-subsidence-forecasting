"""Frozen P12 development selection on original-operator residual and energy."""

import math

import numpy as np


POLICY = "p12-full-dev"
CURRICULUM = "full_domain_fixed_partition_v1"
TASK_COUNT = 32
RELATIVE_TOLERANCE = 1e-12
REQUIRED = ("base_residual", "raw_residual", "guarded_residual", "base_energy",
            "raw_energy", "guarded_energy", "resolved_gain")


def describe(values):
    return dict(mean=float(np.mean(values)), p50=float(np.quantile(values, .5)),
                p90=float(np.quantile(values, .9)), p95=float(np.quantile(values, .95)),
                max=float(np.max(values)))


def summarize_development(families):
    """Keep every matched task and all raw/guarded statistics in the receipt."""
    arrays = {key: [] for key in REQUIRED}
    population = set()
    count = 0
    guarded_surface_m = []
    for family in families:
        sha = family["operator_sha256"]
        rows = family["tasks"]
        if sha in population or [row["index"] for row in rows] != list(range(family["task_count"])):
            raise ValueError("Development must visit every frozen task exactly once")
        population.add(sha)
        count += len(rows)
        for row in rows:
            for key in REQUIRED:
                value = row[key]
                if key == "resolved_gain" and not isinstance(value, bool):
                    raise ValueError("Resolved native gain must be a boolean")
                if not math.isfinite(value) or value < 0.:
                    raise ValueError("Development metrics must be finite and nonnegative")
                arrays[key].append(value)
            if "guarded_surface_m" in row:
                goal_error = row["guarded_surface_m"]
                if not math.isfinite(goal_error) or goal_error < 0.:
                    raise ValueError("Surface goal error must be finite and nonnegative")
                guarded_surface_m.append(goal_error)
    if count != TASK_COUNT:
        raise ValueError(f"P12 development requires all {TASK_COUNT} frozen tasks, received {count}")
    baseline = np.asarray(arrays["base_residual"])
    gains = baseline - np.asarray(arrays["guarded_residual"])
    gain_fraction = np.divide(gains, baseline, out=np.zeros_like(gains), where=baseline > 0.)
    result = dict(task_count=count, families=families,
                metrics={key: describe(values) for key, values in arrays.items() if key != "resolved_gain"},
                original_residual_gain=describe(gains), original_residual_gain_fraction=describe(gain_fraction),
                resolved_useful_count=int(sum(arrays["resolved_gain"])))
    if guarded_surface_m:
        if len(guarded_surface_m) != count:
            raise ValueError("Every development case needs the same surface goal metric")
        result["guarded_surface_m"] = describe(guarded_surface_m)
    return result


def _scaled(value, reference):
    return 1. + (value - reference) / max(reference, RELATIVE_TOLERANCE)


def _same_anchor(current, frozen):
    if len(current["families"]) != len(frozen["families"]):
        return False
    for family, origin in zip(current["families"], frozen["families"], strict=True):
        if any(family[key] != origin[key] for key in ("operator_sha256", "task_count")):
            return False
        for row, original in zip(family["tasks"], origin["tasks"], strict=True):
            if row["index"] != original["index"] or any(
                not math.isclose(row[key], original[key], rel_tol=RELATIVE_TOLERANCE, abs_tol=0.)
                for key in ("base_energy", "base_residual")
            ):
                return False
    return True


def adjudicate(candidate, incumbent, best_score):
    """Compare against fixed scales and reject tail or useful-gain regression."""
    if not _same_anchor(candidate, incumbent):
        raise ValueError("Development no longer matches the incumbent's original-operator deterministic anchor")
    current, frozen = candidate["metrics"], incumbent["metrics"]
    raw, raw_0 = current["raw_residual"], frozen["raw_residual"]
    energy, energy_0 = current["guarded_energy"], frozen["guarded_energy"]
    gain = candidate["original_residual_gain_fraction"]["mean"]
    gain_0 = incumbent["original_residual_gain_fraction"]["mean"]
    components = dict(median=_scaled(raw["p50"], raw_0["p50"]),
                      tail=sum(_scaled(raw[key], raw_0[key]) for key in ("mean", "p95", "max")) / 3.,
                      guarded_energy=sum(_scaled(energy[key], energy_0[key]) for key in ("mean", "p95")) / 2.,
                      guarded_original_gain=1. - (gain - gain_0))
    score = sum(components.values()) / len(components)
    vetoes = [f"raw_residual_{key}" for key in ("p95", "max")
              if raw[key] > raw_0[key] * (1. + RELATIVE_TOLERANCE)]
    if gain < gain_0 - RELATIVE_TOLERANCE:
        vetoes.append("mean_guarded_original_gain")
    if candidate["resolved_useful_count"] < incumbent["resolved_useful_count"]:
        vetoes.append("resolved_useful_count")
    return dict(score=score, components=components, vetoes=vetoes,
                improved=not vetoes and score < best_score - RELATIVE_TOLERANCE)


def frontier_scores(candidate, incumbent):
    """Track three bounded, predeclared candidate families in addition to the selected checkpoint."""
    decision = adjudicate(candidate, incumbent, math.inf)
    if decision["vetoes"]:
        return {}
    c, old = candidate["metrics"], incumbent["metrics"]
    ratio = lambda arm, stat: _scaled(c[arm][stat], old[arm][stat])
    goal_cost = (0. if "guarded_surface_m" not in candidate else
                 _scaled(candidate["guarded_surface_m"]["p95"], incumbent["guarded_surface_m"]["p95"]) - 1.)
    return dict(
        typical=(ratio("raw_residual", "p50") + ratio("raw_residual", "p90")) / 2.,
        stability=(ratio("raw_residual", "p95") + ratio("raw_residual", "max")
                   + ratio("raw_residual", "mean")) / 3.,
        mechanics=(ratio("guarded_energy", "p95") + decision["components"]["guarded_original_gain"] + goal_cost) / 2.,
    )
