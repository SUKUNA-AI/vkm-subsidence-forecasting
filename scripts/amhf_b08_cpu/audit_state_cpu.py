"""Read-only, offline R2 TRAIN and HP state audit. No network or model imports."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np
import torch


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stats(x, prefix):
    a = np.asarray(x, dtype=float)
    check(a.size and np.isfinite(a).all(), "empty/nonfinite " + prefix)
    return {prefix + "_" + k: float(v) for k, v in zip(
        ("mean", "p50", "p90", "p95", "max"),
        (a.mean(), *np.quantile(a, [.5, .9, .95]), a.max()), strict=True)}


def summarize(rows):
    v = {}
    for key in ("raw_residual", "guarded_residual", "base_residual", "base_energy", "raw_energy", "guarded_energy"):
        a = np.array([r[key] for r in rows], dtype=float)
        check(np.all(np.isfinite(a) & (a >= 0)), key)
        v[key] = a
    check(all(type(r["resolved_gain"]) is bool for r in rows), "gain flags")
    b, g = v["base_residual"], v["guarded_residual"]
    gain = np.divide(b-g, b, where=b > 0, out=np.zeros_like(b))
    result = dict(n=len(rows), useful=sum(r["resolved_gain"] for r in rows),
                  raw_tail=float(np.sort(v["raw_residual"])[-12:].mean()),
                  worst_decile=float(np.sort(g)[-math.ceil(len(g)/10):].mean()),
                  gain_p10=float(np.quantile(gain, .1)), zero_base=int((b == 0).sum()),
                  **stats(gain, "gain"))
    for k, a in v.items():
        result.update(stats(a, k))
    return result


def score(m, ref):
    def rel(k):
        return 1 + (m[k]-ref[k])/max(ref[k], 1e-12)
    raw = sum(map(rel, ("raw_residual_p95", "raw_residual_max", "raw_tail")))/3
    energy = (rel("guarded_energy_mean")+rel("guarded_energy_p95"))/2
    useful = 1 + ref["useful"]/ref["n"] - m["useful"]/m["n"]
    return dict(raw_tail=raw, guarded_energy=energy, guarded_usefulness=useful)


def anchors(snap, cold):
    for k in ("policy", "bank_sha256", "monitor_sha256", "plan_sha256", "task_count", "batch_size"):
        check(snap[k] == cold[k], k)
    check(len(snap["rows"]) == snap["task_count"], "monitor length")
    for a, b in zip(snap["rows"], cold["rows"], strict=True):
        for k in ("carrier", "dt_s", "operator_sha256", "origin", "parent_id", "stage",
                  "stage_id", "operator_id", "recipe_index"):
            check(a[k] == b[k], k)
        for k in ("base_residual", "base_energy"):
            check(math.isclose(a[k], b[k], rel_tol=1e-12), k)


def constraints(current, initial):
    """Diagnostic cold non-regression screen, never a deployment decision."""
    metrics = ("guarded_energy_mean", "guarded_residual_mean", "raw_residual_max")
    check(set(current) == set(initial) and current, "different operators")
    return {"regress_"+k:sum(current[o][k] > initial[o][k]+1e-12 for o in current) for k in metrics}


def monitor(run, t, tables):
    cold = t["initial_monitor"]
    ref = summarize(cold["rows"])
    best, winner = math.inf, None
    history = []
    for event in [dict(step=0, development=cold)] + t["development_steps"]:
        snap, step = event["development"], event["step"]
        anchors(snap, cold)
        m = summarize(snap["rows"])
        comp = score(m, ref)
        value = sum(comp.values())/3
        if step:
            sel = event["selection"]
            check(abs(sel["score"]-value) < 1e-12 and
                  all(abs(sel["components"][k]-v) < 1e-12 for k, v in comp.items()), "score")
            check(event["best"] == (value < best), "scheduler winner")
            if value < best:
                best, winner = value, step
        ops = defaultdict(list)
        for r in snap["rows"]:
            ops[r["operator_id"]].append(r)
        per_op = []
        for op, rows in ops.items():
            o = summarize(rows)
            tables["operators"].append(dict(run=run, step=step, operator=op,
                carrier=rows[0]["carrier"], dt_s=rows[0]["dt_s"], **o))
            per_op.append(o)
        by_id = dict(zip(ops, per_op, strict=True))
        if not step:
            initial_ops = by_id
        screen = constraints(by_id, initial_ops)
        row = dict(run=run, step=step, **screen, selected=step == t["selected_optimizer_step"],
                   presentations=event.get("committed_presentations", 0), score=value,
                   **{"component_"+k:v for k,v in comp.items()}, **m,
                   worst_op_ratio=max(o["guarded_residual_mean"]/max(o["base_residual_mean"], 1e-12) for o in per_op),
                   op_count=len(ops), worst_op_mean=max(o["guarded_residual_mean"] for o in per_op),
                   macro_mean=np.mean([o["guarded_residual_mean"] for o in per_op]),
                   **event.get("scheduler_event", {}))
        history.append(row)
        tables["monitor"].append(row)
    check(winner == t["selected_optimizer_step"], "selected mismatch")
    chosen = next(r for r in history if r["selected"])
    for k in ("score", "guarded_residual_mean", "guarded_residual_p50", "guarded_residual_p90",
              "guarded_residual_p95", "guarded_residual_max", "worst_decile", "worst_op_mean",
              "gain_mean", "gain_p10", "guarded_energy_mean", "guarded_energy_p95", "raw_residual_max"):
        sign = -1 if k.startswith("gain") else 1
        opt = min(history[1:], key=lambda x: sign*x[k])
        tables["retrospective"].append(dict(run=run, metric=k, step=opt["step"], optimum=opt[k],
            selected=chosen[k], final_monitor=history[-1][k], gap=sign*(chosen[k]-opt[k]),
            later_better=sum(r["step"] > winner and sign*r[k] < sign*chosen[k] for r in history)))


def rates(cfg, step, reductions):
    """Base LR after step, for use by step+1."""
    if "scheduler" in cfg:
        c = cfg["scheduler"]
        if step+1 < c["warmup_updates"]:
            return c["start_lr"]+(c["peak_lr"]-c["start_lr"])*step/(c["warmup_updates"]-1)
        return max(c["floor_lr"], c["peak_lr"]*c["reduce_factor"]**reductions)
    n, floor = cfg["warmup_steps"], cfg["min_lr_ratio"]
    fraction = min((step-n)/(cfg["schedule_steps"]-n), 1)
    return cfg["learning_rate"]*((step+1)/n if step < n else
        floor + (1-floor)*.5*(1+math.cos(math.pi*fraction)))


def logs(run, path, t, tables):
    cfg = t["run_config"]
    clip = cfg["optimizer"]["clip_norm"]
    scale = cfg["optimizer"]["groups"][0].get("lr_multiplier", 1.)
    reductions = {e["step"] for e in t["development_steps"] if e.get("scheduler_event", {}).get("reduced_lr")}
    count = 0
    data, blocks, keys = [], [], []
    base = rates(cfg, 0, 0)
    for line in path.open(encoding="utf-8"):
        if not line.startswith("{") or '"unclipped_gradient_l2"' not in line:
            continue
        x = json.loads(line)
        i = x["step"]
        check(i == len(data)+1, "step gap")
        tasks = x["tasks"]
        key = tuple((v["family"], v["dt_s"], v["index"]) for v in tasks)
        keys.append(key)
        op = "|".join(sorted({str(f)+"@"+str(d) for f,d,_ in key}))
        if not blocks or op != blocks[-1][0]["op"] or x["epoch"] != blocks[-1][0]["epoch"]:
            blocks.append([])
        count += i in reductions
        after = rates(cfg, i, count)
        check(math.isclose(after*scale, x["learning_rate"], rel_tol=1e-12), f"LR {run} {i}")
        norm = x["unclipped_gradient_l2"]
        check(math.isfinite(norm) and norm >= 0 and math.isfinite(x["loss"]), "log")
        row = dict(run=run, step=i, epoch=x["epoch"], op=op, n=len(key), loss=x["loss"],
                   norm=norm, clipped=int(norm > clip), factor=clip/norm if norm > clip else 1.,
                   base_applied=base, group0_next=x["learning_rate"], block=len(blocks))
        blocks[-1].append(row)
        data.append(row)
        base = after
    check(len(data) == t["durable_optimizer_steps"], "log length")
    tables["steps"].extend(data)
    for block in blocks:
        if len(block) < 4:
            continue
        k = len(block)//4
        rec = dict(run=run, start=block[0]["step"], op=block[0]["op"], n=len(block))
        for field in ("norm", "loss"):
            for part, sub in (("first", block[:k]), ("last", block[-k:])):
                rec[field+"_"+part] = np.median([r[field] for r in sub])
        tables["blocks"].append(rec)
    s = t["selected_optimizer_step"]
    for op in sorted({r["op"] for r in data}):
        rows = [r for r in data if r["op"] == op]
        tables["fit_order"].append(dict(run=run, op=op, updates=len(rows), first=rows[0]["step"],
             last=rows[-1]["step"], presentations=sum(r["n"] for r in rows),
             clipped=sum(r["clipped"] for r in rows),
             **stats([r["norm"] for r in rows], "norm"), **stats([r["loss"] for r in rows], "loss")))
    for phase, rows in (("all", data), ("through_selected", data[:s]), ("later", data[s:])):
        if not rows:
            continue
        g = np.array([r["norm"] for r in rows])
        tables["clipping"].append(dict(run=run, phase=phase, n=len(rows), threshold=clip,
            clipped=int((g > clip).sum()), fraction=float((g > clip).mean()), **stats(g, "norm"),
            **stats([r["loss"] for r in rows], "loss"),
            lag1_log_norm=np.corrcoef(np.log1p(g[:-1]), np.log1p(g[1:]))[0,1]))
    return keys, data


def norm(x):
    return float(np.linalg.norm(x))


def relative(d, x):
    return norm(d)/norm(x) if norm(x) else None


def state_stats(x, w, m, v, b1, b2, step, eps, wd, lr):
    check(len(x) > 0 and np.isfinite([x,w,m,v]).all() and (v >= 0).all(), "invalid tensors")
    rms = np.sqrt(v/(1-b2**step))
    direction = (m/(1-b1**step))/(rms+eps)
    update = -lr*(direction+wd*w)
    return dict(n=len(w), initial_l2=norm(x), weight_l2=norm(w), delta_l2=norm(w-x),
                relative=relative(w-x, x), same=int((w == x).sum()),
                m_l2=norm(m), v_l2=norm(v), rms_l2=norm(rms), zero_v=int((v == 0).sum()),
                zero_both=int(((v == 0) & (m == 0)).sum()),
                drift_zero_both=int(((v == 0) & (m == 0) & (w != x)).sum()),
                eps_dominated=int((rms <= eps).sum()), mean_abs_direction=float(np.abs(direction).mean()),
                estimated_update_l2=norm(update), estimated_relative=relative(update, w),
                decay_l2=norm(lr*wd*w), unchanged_zero_v=int(((w == x) & (v == 0)).sum()))


def parameters(run, label, c, initial, selected, data, roles, tables):
    manifest = c["run_config"]["optimizer"]
    opt = c["optimizer"]
    step = c["cursor"]["completed_steps"]
    grouped = defaultdict(list)
    names, ids = set(), set()
    for spec, g in zip(manifest["groups"], opt["param_groups"], strict=True):
        check(g.get("param_names", spec["parameters"]) == spec["parameters"], "names")
        scale = spec.get("lr_multiplier", 1.)
        lr = data[step-1]["base_applied"]*scale
        check(math.isclose(g["lr"], data[step-1]["group0_next"]*scale /
              manifest["groups"][0].get("lr_multiplier", 1.), rel_tol=1e-12), "saved LR")
        check(list(g["betas"]) == spec["betas"] and g["weight_decay"] == spec["weight_decay"],
              "Adam settings")
        for name, j in zip(spec["parameters"], g["params"], strict=True):
            check(j not in ids and name not in names, "duplicate mapping")
            ids.add(j)
            names.add(name)
            state = opt["state"][j]
            check(state["step"].item() == step, "Adam step")
            tensors = [initial[name], c["model"][name], state["exp_avg"], state["exp_avg_sq"], selected[name]]
            check(all(a.shape == tensors[0].shape and a.device.type == "cpu" for a in tensors), "shape")
            arrays = [a.detach().numpy().astype(float).ravel() for a in tensors]
            role = roles[name]
            attrs = dict(run=run, label=label, step=step, role=role, optimizer_group=spec["role"],
                         scale=scale, applied=lr, next_lr=g["lr"], wd=g["weight_decay"],
                         beta1=g["betas"][0], beta2=g["betas"][1], eps=g["eps"])
            grouped[role].append((attrs, arrays))
            tables["tensors"].append(dict(**attrs, name=name,
                **state_stats(*arrays[:4], *g["betas"], step, g["eps"], g["weight_decay"], lr)))
    check(names == set(c["model"]) == set(initial) and ids == set(opt["state"]), "coverage")
    for role, parts in grouped.items():
        attr = parts[0][0]
        check(all(a == attr for a,_ in parts), "mixed groups")
        x,w,m,v,s = [np.concatenate(vs) for vs in zip(*(a for _,a in parts), strict=True)]
        tables["groups"].append(dict(**attr, tensor_count=len(parts),
            from_selected=relative(w-s,s), from_selected_l2=norm(w-s),
            **state_stats(x,w,m,v,attr["beta1"],attr["beta2"],step,attr["eps"],attr["wd"],attr["applied"])))
    for prefix in ("decode", "overlap_decoder"):
        # Cauchy bound for entering the negative tail of the hidden SiLU.
        w0 = c["model"][prefix+".0.weight"].double().numpy()
        b0 = c["model"][prefix+".0.bias"].double().numpy()
        row_norms = np.linalg.norm(w0, axis=1)
        check((row_norms > 0).all(), "zero hidden row")
        bounds = np.maximum(0, 5 + b0) / row_norms
        tables["silu"].append(dict(run=run,label=label,head=prefix,bias_min=b0.min(),
            min_input_norm=bounds.min(),median_input_norm=np.median(bounds)))
        weight = c["model"][prefix+".2.weight"].double().numpy()
        bias = c["model"][prefix+".2.bias"].double().numpy()
        for i, (row, b) in enumerate(zip(weight,bias,strict=True)):
            tables["heads"].append(dict(run=run, label=label, head=prefix, channel=i, bias=b,
                row_norm=norm(row), min_hidden_norm_abs3=max(0,3-abs(b))/norm(row) if norm(row) else None))


def pair_order(left, right, tables):
    for i, ((a,x),(b,y)) in enumerate(zip(zip(*left, strict=True),zip(*right, strict=True)), 1):
        tables["paired_order"].append(dict(step=i, same_tasks=a==b, same_operator=x["op"]==y["op"],
            same_loss=x["loss"]==y["loss"], same_norm=x["norm"]==y["norm"],
            same_factor=x["factor"]==y["factor"]))


def audit(root, hp, out):
    out.mkdir(exist_ok=False)
    tables, inputs = defaultdict(list), {}
    runs = {"R2B":root/"runs/r2b-27000", "R2C":root/"runs/r2c-26998", "HP":hp}
    records, orders, models = {}, {}, {}
    def pin(path, expected=None):
        value = digest(path)
        check(expected is None or value == expected, "hash "+path.name)
        inputs[str(path)] = value
        return path

    for run, base in runs.items():
        folder = base/"model"
        t = json.loads(pin(folder/"TRAINING.json").read_text(encoding="utf-8"))
        records[run] = t
        if run != "HP":
            stop = json.loads(pin(folder/"R2_TERMINAL_STOP.json").read_text(encoding="utf-8"))
            check(stop["status"] == t["status"] and stop["optimizer_updates"] == t["durable_optimizer_steps"]
                  and stop["last_checkpoint_sha256"] == t["last_checkpoint_sha256"]
                  and stop["r2_contract_sha256"] == t["run_config"]["r2_contract_sha256"], "terminal")
            monitor(run, t, tables)
        else:
            # Historical decisions and archived aggregates only. Never rank HP development cases or use them for TRAIN criteria.
            for e in t["development_steps"]:
                dev = e["development"]
                logged = {k+"_"+field:value for k in ("guarded_residual","guarded_energy")
                          for field,value in dev["metrics"][k].items()}
                tables["hp_recorded"].append(dict(step=e["step"], best=e["best"],
                    n=dev["task_count"], useful=dev["resolved_useful_count"], **logged,
                    gain_mean=dev["original_residual_gain_fraction"]["mean"],
                    recorded_score=e["selection"]["score"], vetoes=len(e["selection"]["vetoes"])))
            check([e["step"] for e in t["development_steps"] if e["best"]][-1] ==
                  t["selected_optimizer_step"], "HP recorded best")
        log, = base.glob("attempts/*/job.log")
        orders[run] = logs(run, pin(log), t, tables)
        roles = {n:g["role"] for g in records["R2B"]["run_config"]["optimizer"]["groups"]
                 for n in g["parameters"]}
        files = {"initial":"warm_initialization.pt" if run == "HP" else "INITIALIZATION.pt",
                 "selected":"selected.pt", "last":"last.pt"}
        ck = {k:torch.load(pin(folder/f, t[k+"_checkpoint_sha256"]), map_location="cpu", weights_only=True)
              for k,f in files.items()}
        for label in ("selected", "last"):
            c = ck[label]
            step = c["cursor"]["completed_steps"]
            check(step == t["selected_optimizer_step" if label=="selected" else "durable_optimizer_steps"],
                  "checkpoint cursor")
            check(c["run_config"]["optimizer"] == t["run_config"]["optimizer"], "optimizer manifest")
            parameters(run,label,c,ck["initial"]["model"],ck["selected"]["model"],orders[run][1],roles,tables)
            tables["checkpoints"].append(dict(run=run,label=label,step=step,status=t["status"],
                previous_report_step=c["report"].get("selected_optimizer_step"), best=c["best"],
                latest_evaluation=t["development_steps"][-1]["step"], source_step=ck["initial"].get("cursor",{}).get("completed_steps",0),
                signature=json.dumps(c["signature"],sort_keys=True), sha256=t[label+"_checkpoint_sha256"]))
        models[run] = ck["selected"]["model"]
        if t["selected_optimizer_step"] == t["durable_optimizer_steps"]:
            for name,w in ck["last"]["model"].items():
                check(torch.equal(w, models[run][name]), "equal-step weights")
            for j,state in ck["last"]["optimizer"]["state"].items():
                for k,v in state.items():
                    check(torch.equal(v, ck["selected"]["optimizer"]["state"][j][k]), "equal-step Adam")
    for run in ("R2B", "R2C"):
        pin(runs[run]/"model/incumbent.pt", records["HP"]["selected_checkpoint_sha256"])
    check(records["R2B"]["initial_checkpoint_sha256"] == records["R2C"]["initial_checkpoint_sha256"],
          "shared initialization")
    check(records["R2B"]["initial_monitor"]["rows"] == records["R2C"]["initial_monitor"]["rows"],
          "monitor population")
    pair_order(orders["R2B"],orders["R2C"],tables)
    for name, rows in tables.items():
        with (out/(name+".csv")).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader()
            writer.writerows(rows)
    receipt = dict(inputs=inputs, outputs={p.name:digest(p) for p in out.glob("*.csv")},
                   counts={k:len(v) for k,v in tables.items()}, script=digest(Path(__file__)),
                   python=sys.version, torch=str(torch.__version__), numpy=np.__version__, threads=torch.get_num_threads())
    (out/"receipt.json").write_text(json.dumps(receipt, indent=2,ensure_ascii=False),encoding="utf-8")
    print(receipt["counts"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root","hp","out"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    audit(args.root, args.hp, args.out)
