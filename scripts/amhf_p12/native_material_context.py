"""Source-bound material features for accepted P12 development and training tangents."""
from __future__ import annotations

import importlib
from pathlib import Path
import sys

import numpy as np

from scripts.amhf_p11.train_native_teachers import checked, read, sha


def _b08_context(receipt):
    source = checked(receipt["program"])
    branch = checked(receipt["state"]).parent
    before = sys.path.copy()
    try:
        sys.path.insert(0, str(source.parent))
        module = importlib.import_module(source.stem)
        if Path(module.__file__).resolve() != source.resolve():
            raise ValueError("B08 reconstruction resolved outside its pinned historical program")
        p, _, _, _, _, d, raw, k, s, _, post = module.operator(branch, 9)
        rate_source = source.parent / "global_causal_adaptive_02" / "RESUME.json"
        rate = read(rate_source)["rate_per_s"]
    finally:
        sys.path[:] = before
    return dict(K=k, S=s, D=d, active=raw, mesh=p["mesh"],
                post_cut_operator=post["operator_recipe"]), rate, {"path": str(rate_source), "sha256": sha(rate_source)}


def _rock_shear(mesh, raw, excluded):
    """Keep SI card shear on homogeneous, fully traced exterior native rows."""
    data = mesh[0]
    trace = data["T"].tocoo(copy=False)
    cells = np.asarray(data["t"])
    shear = np.asarray(data["mu"], dtype=np.float64)
    n_nodes, dof_remainder = divmod(trace.shape[0], 3)
    if (dof_remainder or cells.ndim != 2 or cells.shape[1] != 4 or shear.shape != (len(cells),)
            or cells.dtype.kind not in "iu" or np.any(cells < 0) or np.any(cells >= n_nodes)
            or not np.isfinite(trace.data).all()):
        raise ValueError("Rock shear cards and native trace use different tetrahedral supports")
    available = np.isfinite(shear) & (shear > 0.)
    lower, upper = np.full(n_nodes, np.inf), np.full(n_nodes, -np.inf)
    np.minimum.at(lower, cells.ravel(), np.repeat(np.where(available, shear, -np.inf), 4))
    np.maximum.at(upper, cells.ravel(), np.repeat(np.where(available, shear, np.inf), 4))
    untouched = trace.data != 0.
    rows, cols = trace.row[untouched], trace.col[untouched]
    node = rows // 3
    n_cols = trace.shape[1]
    low, high = np.full(n_cols, np.inf), np.full(n_cols, -np.inf)
    np.minimum.at(low, cols, lower[node])
    np.maximum.at(high, cols, upper[node])
    bad = np.zeros(n_cols, dtype=bool)
    np.logical_or.at(bad, cols, ~np.isfinite(lower[node]) | ~np.isfinite(upper[node]))

    complement = np.isin(raw, excluded) | (raw >= n_cols)
    eligible = raw[~complement]
    value = np.full(len(raw), np.nan)
    value[~complement] = np.where(~bad[eligible] & np.isfinite(low[eligible]) & (low[eligible] == high[eligible]),
                                  low[eligible], np.nan)
    return value


def _nonzero_rows(matrix):
    rows = matrix.tocsr(copy=True)
    rows.eliminate_zeros()
    return np.flatnonzero(np.diff(rows.indptr))


def build_material_context(source, operator, family, matrix, raw, coordinate_scale, dt_s, *,
                           retained_context=None, geometry=None):
    """Verify the causal exterior tangent and extract immutable material context.

    A proven nonzero row of the assembled deviatoric form carries native Q.
    Constitutive card values are features of the accepted scenario. Coordinates
    through the enriched interface, fill or mixed material supports are masked.
    """
    if family not in {
        "B05", "B06", "B07", "B08", "B09", "B10", "B11", "B12", "B13", "B14", "B15", "B16", "B17", "B18", "B19"
    }:
        raise ValueError("Material feature extraction is limited to accepted development and training families")
    receipt = read(checked(source["state_receipt"]))
    if (not receipt["status"].startswith("READY") or receipt["research_cursor"] != int(family[1:])
            or receipt["clock_s"] != source["clock_s"] or receipt["state"] != source["state"]
            or operator["matrix"] != source["matrix"] or dt_s != source["dt_s"] or dt_s <= 0):
        raise ValueError("Native material provenance is outside this accepted tangent")
    if family == "B08":
        if retained_context is not None:
            raise ValueError("B08 development cannot read a different retained context")
        retained_context, rate, rate_pin = _b08_context(receipt)
    else:
        if retained_context is None:
            raise ValueError("Training material extraction requires its own accepted retained context")
        program_pin = next(ref for ref in retained_context["interval_program"]["dependencies"]
                           if Path(ref["path"]).name == "RESUME.json")
        rate, rate_pin = read(checked(program_pin))["rate_per_s"], program_pin

    k, s, d, active, mesh = (retained_context[key] for key in ("K", "S", "D", "active", "mesh"))
    if (not np.array_equal(active, raw) or not np.array_equal(d[raw], coordinate_scale)
            or not np.isfinite(rate) or rate <= 0. or k.shape != s.shape or k.shape != (len(d),) * 2):
        raise ValueError("Material and history addresses differ from the accepted native operator")
    if family != "B08" and not np.isclose(rate * retained_context["interval_program"]["tau_s"], 1.,
                                          atol=0., rtol=1e-12):
        raise ValueError("Maxwell rate differs from the accepted interval program")
    restricted_s = s.tocsr()[raw][:, raw]
    fraction = rate * dt_s / (1. + rate * dt_s)
    delta = (k.tocsr()[raw][:, raw] - fraction * restricted_s - matrix).tocoo()
    scale = np.sqrt(matrix.diagonal())
    equilibrated = float(np.max(np.abs(delta.data) / scale[delta.row] / scale[delta.col], initial=0.))
    if not np.isfinite(equilibrated) or equilibrated > 1e-11:
        raise ValueError(f"Native material forms do not reproduce the pinned tangent ({equilibrated:g})")

    s_diag = s.diagonal()[raw]
    has_action = np.isin(raw, _nonzero_rows(s))
    history_active = np.isfinite(s_diag) & (s_diag > 0.) & has_action
    history_known = history_active | ((s_diag == 0.) & ~has_action)
    xyz_rows = (3 * np.asarray(mesh[4])[:, None] + np.arange(3)).ravel()
    excluded = [mesh[0]["T"].tocsr()[xyz_rows].indices]
    if "Madd_total" in retained_context:
        excluded.extend((_nonzero_rows(retained_context["Madd_total"]), retained_context["interface"]))
    shear = _rock_shear(mesh, raw, np.concatenate(excluded))
    rate_values = np.where(history_active, rate, np.nan)
    rock_ref = retained_context["post_cut_operator"]
    checked(rock_ref)
    if geometry is not None:
        checked(geometry)
    arrays = dict(history_active=history_active, history_known=history_known,
                  shear_modulus_pa=shear, maxwell_rate_s=rate_values)
    evidence = dict(scenario_material_features_only=True, known_history_rows=int(history_known.sum()),
                    active_native_maxwell_rows=int(history_active.sum()), shear_known_rows=int(np.isfinite(shear).sum()),
                    maxwell_rate_per_s=rate, max_equilibrated_tangent_difference=equilibrated,
                    retained_rock_recipe=rock_ref, material_geometry_source=geometry, rate_source=rate_pin,
                    shear_policy="Equal source card shear across every nonzero native FE trace support; "
                                 "mixed materials, fill, enriched interface and untraced coordinates masked.",
                    history_policy="Exact retained deviatoric operator support identifies available Q; "
                                   "unknown rows preserve their mask and the canonical memory is unchanged.")
    return arrays, evidence
