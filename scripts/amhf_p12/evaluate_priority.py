"""Opt-in offline evaluation on qualified TRAIN rows, outside forecast and commit."""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import rankdata

from vkm_world.representations.world0.microkernel_priority import Context, Partition, observe, ranking
from vkm_world.representations.world0.physical_schur import SchurIdentity


def validate_split(fit, dev):
    from scripts.amhf_p12.hp_goal_replay import PROTECTED

    seen = set()
    for row in (*fit, *dev):
        if (row["split"] != "train" or row["carrier"] in PROTECTED or row["recipe_id"] in seen
                or not row["eligible_for_training"] or not row["stage_certificate"]["resolved"]):
            raise ValueError("Invalid training panel")
        seen.add(row["recipe_id"])
    for key in ("lineage", "parent_id", "state_sha256", "carrier", "operator_sha256"):
        if {r[key] for r in fit} & {r[key] for r in dev}:
            raise ValueError("Shared " + key)


def _membership(values, threshold, k):
    above, ties = values > threshold, values == threshold
    return above + ties * ((k - int(above.sum())) / int(ties.sum())), int(ties.sum())


def compare(ids, truth, score, fractions=(.05, .1, .2)):
    """Eligible rows only. Expected overlap randomizes each boundary tie independently."""
    y, x = np.asarray(truth, dtype=float), np.asarray(score, dtype=float)
    a, b = ranking(ids, y), ranking(ids, x)
    if not len(ids) or not np.isclose(y.sum(), 1., rtol=1e-12, atol=1e-14):
        raise ValueError("Expected normalized positive teacher mass")
    rho = None
    if np.ptp(y) and np.ptp(x):
        rho = float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])
    for f in fractions:
        if not 0 < f <= 1:
            raise ValueError("Expected an eligible budget fraction")
        k = math.ceil(f * len(y))
        coverage, oracle = float(y[b[:k]].sum()), float(y[a[:k]].sum())
        u, t = _membership(y, y[a[k-1]], k)
        v, s = _membership(x, x[b[k-1]], k)
        yield dict(fraction=f, k=k, coverage=coverage, oracle=oracle, gap=oracle-coverage,
                   ratio=coverage/oracle, recall=len(set(a[:k]) & set(b[:k])) / k,
                   expected_recall=float(u @ v / k), expected_coverage=float(y @ v),
                   teacher_boundary=t, boundary=s, spearman=rho)


def decoded_pair(model, stage, synchronize):
    """Same FP32 graph and FP64 native lift as r3_addition, including the classical seed.

    The caller owns the frozen session, lease, eval/no_grad and production graph contexts.
    No teacher, completion solve, promotion, or physical acceptance here.
    """
    import torch

    if model.training or torch.is_grad_enabled() or not stage.r32 or stage.seed is None:
        raise ValueError("Requires a frozen R3.2 diagnostic stage")
    synchronize()
    start = perf_counter()
    local, overlap = model(stage.carrier, stage.packed, separate_overlap=True,
                           neural_precision="fp32", fast_graph=True)
    synchronize()
    middle = perf_counter()
    delta = stage.physics.lift_action(local + overlap)
    fine = stage.balance.complement(delta)
    raw = stage.seed.displacement + fine
    if raw.shape != stage.start.shape or raw.dtype != torch.float64 or not bool(torch.isfinite(raw).all()):
        raise FloatingPointError("Invalid native output")
    effective = (stage.start + raw) - stage.start
    synchronize()
    return effective, fine, dict(forward_s=middle-start, decode_s=perf_counter()-middle)


def _context(spec):
    return Context(**dict(spec, system=SchurIdentity(**spec["system"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binding", type=Path, help="Trusted expected context JSON")
    parser.add_argument("proposal", type=Path, help="Local native arrays with actual context, NPZ")
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    start = perf_counter()
    expected = _context(json.loads(args.binding.read_bytes()))
    with np.load(args.proposal, allow_pickle=False) as data:
        part = Partition(tuple(data["ids"].tolist()), data["owner"], data["diagonal"],
                         tuple(data["mandatory"].tolist()))
        actual = _context(json.loads(str(data["context"].item())))
        out = observe(part, expected, actual, data["correction"], goals=data.get("goals"))
    result = dict(status=out.status, mandatory=out.mandatory, optional=out.optional,
                  context=asdict(actual), expected=asdict(expected), ids=part.ids,
                  phase="offline", owner_type="algebraic", seconds=perf_counter()-start)
    if out.scores is not None:
        s = out.scores
        result.update(eta=s.eta.tolist(), share=s.share.tolist(), size=s.size.tolist(),
                      signed=None if s.signed is None else s.signed.tolist())
    with args.receipt.open("x", encoding="utf-8") as file:
        json.dump(result, file, allow_nan=False)
    return 0 if out.scores is not None else 2


if __name__ == "__main__":
    raise SystemExit(main())
