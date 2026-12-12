"""PR68. Read pinned TRAIN JSON only. No tensor, array, model or device access."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import statistics
import time

RUNS = {
    "R2B": ("R2B_27000", 27000, "857d52583d1aaa2f1060568d8015d2fbc7ec0fea",
            "a25c4c07dc9b09c231654d703d4ab4aea9b289585e23856e2190a9f11341c6c5"),
    "R2C": ("R2C", 26998, "4d977b56fd81d9485a98b98943a7e2e3e1293311",
            "5c0cd546a6c2396ee2d61b1f47c712c311aaeb19f951ecd3208638c06c2a6368"),
}
DENY = {"B08", "B20", "B23"}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(obj):
    return sha(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def semantic(x):
    if isinstance(x, dict):
        return {k: semantic(v) for k, v in x.items() if not (k == "path" and "sha256" in x)}
    if isinstance(x, list):
        return [semantic(v) for v in x]
    return x


def table(path, rows):
    rows = iter(rows)
    first = next(rows)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


class Sources:
    def __init__(self):
        self.log = []

    def read(self, path, pin=None):
        require(path.suffix in {".json", ".jsonl"}, "metadata only")
        data = path.read_bytes()
        value = sha(data)
        expected = pin["sha256"] if isinstance(pin, dict) else pin
        require(expected is None or value == expected, f"SHA256 {path.name} {value}")
        self.log.append(dict(path=str(path), sha256=value, size=len(data)))
        if path.suffix == ".jsonl":
            return [json.loads(line) for line in data.splitlines()]
        return json.loads(data)


def flatten(window):
    rows = {}
    batch = 0
    for step, group in enumerate(window, 1):
        require(0 < len(group) <= 4, "accumulation")
        for part in group:
            batch += 1
            require(0 < len(part["recipes"]) <= 2, "batch")
            for slot, (idx, r) in enumerate(zip(part["indices"], part["recipes"], strict=True)):
                key = r["recipe_id"]
                require(key not in rows and r["carrier"] not in DENY, "duplicate or protected")
                rows[key] = dict(r, loader=part["loader_group"], idx=idx, step=step,
                                 batch=batch, slot=slot, position=len(rows) + 1)
    return rows


def count(rows, key):
    return Counter(str(r[key]) for r in rows)


def verify_commits(plan, plan_sha, ledger, end):
    identity = digest(dict(identity_revision=2, plan=semantic(plan)))
    require(ledger["plan_identity"] == identity and len(ledger["commits"]) == end, "identity")
    for i, c in enumerate(ledger["commits"]):
        group = plan["window"][i]
        boundary = dict(schema="vkm.amhf.hp-coverage-boundary/1", plan_identity=identity,
                        commit_id=f"{plan_sha}:{i}:{i+1}", update_start=i, update_end=i+1)
        require(all(c[k] == v for k, v in boundary.items() if k != "schema")
                and c["checkpoint_plan_sha256"] == plan_sha and c["status"] == "COMMITTED"
                and c["cursor"]["update_offset"] == i+1
                and c["cursor"]["schedule_sha256"] == plan["coverage"]["schedule_sha256"]
                and c["new_recipes"] == c["presentations"] == sum(len(a["indices"]) for a in group)
                and c["payload_sha256"] == digest(dict(boundary=boundary, actual_updates=[group])),
                f"commit {i+1}")
    return identity


def read_run(root, name, src):
    folder, n, head, pin = RUNS[name]
    tag = f"{name}_{n}"
    home = root / folder
    model = root / "runs" / f"{name.lower()}-{n}" / "model"
    folder = home / f"contracts_{tag}"
    con = src.read(folder / f"R2_RUN_CONTRACT_QUALIFIED_{tag}.json", pin)
    data = src.read(folder / f"R2_DATA_ONLY_CONTRACT_{tag}.json", con["derived_from"])
    prep = src.read(home / f"PREPARED_{tag}.json", con["prepared_training_plan"])
    require(con["public_commit"] == head and all(data[k] == con[k] for k in (
        "prepared_training_plan", "numerical_monitor", "training_initialization",
        "model_seed", "sampler_seed", "scheduled_presentations", "max_optimizer_updates")), "contract")
    folder = home / f"prepared_{tag}"
    plan = src.read(folder / "TRAINING_PLAN.json", prep["training_plan"])
    prog = src.read(folder / "PROGRAM.json", prep["program"])
    audit = src.read(folder / "WINDOW_AUDIT.json", prep["window_audit"])
    initial = src.read(home / f"COVERAGE_LEDGER_{tag}.json", prep["coverage_ledger"])
    stop = src.read(model / "R2_TERMINAL_STOP.json")
    ledger = src.read(model / "RUNTIME_COVERAGE_LEDGER.json")
    train = src.read(model / "TRAINING.json")
    end = stop["optimizer_updates"]
    require(stop["r2_contract_sha256"] == pin and stop["status"] == train["status"]
            and end == train["durable_optimizer_steps"] and stop["last_checkpoint_sha256"]
            == train["last_checkpoint_sha256"]
            and con["training_initialization"]["sha256"] == train["initial_checkpoint_sha256"]
            and con["numerical_monitor"]["sha256"] == prep["monitor"]["sha256"]
            and train["full_domain_bank_sha256"] == prep["bank"]["sha256"]
            and plan["bank"] == prog["bank"] == prep["bank"]
            and plan["monitor"] == prog["monitor"] == prep["monitor"]
            and con["model_seed"] == plan["model_seed"] and con["sampler_seed"] == plan["seed"]
            and con["bank_producer_checkpoint_sha256"] == plan["frozen_checkpoint"]["sha256"]
            and plan["scheduled_updates"] == len(plan["window"]) == con["max_optimizer_updates"]
            and plan["scheduled_presentations"] == con["scheduled_presentations"] == n, "run binding")
    identity = verify_commits(plan, prep["training_plan"]["sha256"], ledger, end)
    require(initial["plan_identity"] == identity, "preparation ledger")
    rows = flatten(plan["window"])
    done = {k: v for k, v in rows.items() if v["step"] <= end}
    actual = ledger["committed"]
    require(sorted(done) == actual["unique_recipes"] and len(done) == actual["presentations"]
            and count(done.values(), "parent_id") == actual["parents"], "actual scope")
    focus = plan["focus"]
    parents = count(rows.values(), "parent_id")
    require(len(rows) == n == audit["unique_recipes"] and max(parents.values()) <= 2
            and len(parents) == prep["selected_parents"] == audit["unique_parents"]
            and count(rows.values(), "focus_assignment") == Counter(focus["quota_assigned"])
            and count(rows.values(), "loader") == focus["operator_counts"]
            and Counter(t for r in rows.values() for t in r["focus_tags"]) == Counter(focus["tag_counts"])
            and audit["quota_assigned"] == focus["quota_assigned"]
            and {k: max(0, v-focus["quota_assigned"][k]) for k, v in focus["quota_requested"].items()}
            == focus["quota_deficits"] == prep["quota_deficits"], "quota or parent")
    prefix = list(rows.values())[:4096]
    links = len(count(prefix, "operator_id"))
    pc = len(count(prefix, "parent_id"))
    require(dict(operator_links=links, unique_parents=pc, presentations=4096,
                 passes=links >= 24 and pc >= 1000) == prep["first_4096"] == audit["first_4096"], "prefix")
    for w in audit["windows"]:
        part = [r for g in plan["window"][w["update_start"]:w["update_end"]]
                for a in g for r in a["recipes"]]
        for field, key in [("operator_id", "operator_counts"), ("stage", "stage_counts"),
                           ("origin", "origin_counts"), ("focus_assignment", "quota_assignments")]:
            require(count(part, field) == w[key], "window " + field)
    summary = dict(head=head, planned=n, committed=len(done), updates=end,
                   last_commit_sha_equals_terminal=(ledger["commits"][-1]["checkpoint_sha256"]
                                                    == stop["last_checkpoint_sha256"]),
                   selected_step=train["selected_optimizer_step"], terminal=stop["status"],
                   first_4096=audit["first_4096"], microbatches=max(r["batch"] for r in rows.values()),
                   batch_sizes=Counter(count(rows.values(), "batch").values()),
                   group_sizes=Counter(count(rows.values(), "step").values()),
                   planned_updates=len(plan["window"]), parent_multiplicity=Counter(parents.values()))
    return dict(rows=rows, done=done, summary=summary, prep=prep, prog=prog, plan=plan, con=con)


def check_exclusion(root, src, b, c):
    ref = c["prep"]["recipe_exclusion"]
    doc = src.read(root / "R2C/R2C_RECIPE_EXCLUSION.json", ref)
    screen = doc["evidence"]["full_screen"]
    checks = src.read(root / "recovery/screen_r2b/runs/full-857d5258/SCREEN.jsonl", screen)
    src.read(root / "runs/r2b-27000/model/R2_TERMINAL_STOP.json", doc["evidence"]["r2b_terminal_stop"])
    removed = {r["recipe_id"]: r for r in doc["recipes"]}
    post = c["plan"]["focus"]["post_selection_exclusion"]
    require(c["prog"] == dict(b["prog"], recipe_exclusion=ref)
            and c["con"]["training_initialization"] == b["con"]["training_initialization"]
            and c["plan"]["focus_request"] == dict(b["plan"]["focus_request"],
                post_selection_exclusion=dict(recipe_ids=sorted(removed), sha256=ref["sha256"]))
            and post["sha256"] == ref["sha256"] and post["recipe_ids"] == sorted(removed)
            and post["replacement"] == "NONE" and post["selected_before_exclusion"] == len(b["rows"])
            and post["quota_assigned_before_exclusion"] == b["plan"]["focus"]["quota_assigned"]
            and len(removed) == len(doc["recipes"]) == screen["failing_recipes"] == 2, "exclusion")
    batches = [a for g in b["plan"]["window"] for a in g]
    failures = {}
    for test, part in zip(checks, batches, strict=True):
        require(test["indices"] == part["indices"] and test["status"] in {"PASS", "FAIL"}
                and (test["status"] == "FAIL") == bool(test.get("failures")), "screen order")
        for r in part["recipes"]:
            require(all(test[k] == r[k] for k in ("carrier", "dt_s")), "screen carrier")
        for bad in test.get("failures", []):
            rid = part["recipes"][part["indices"].index(bad["index"])]["recipe_id"]
            r = b["rows"][rid]
            ex = removed[rid]
            require(all(r[k] == ex[k] for k in ("carrier", "dt_s", "parent_id", "stage"))
                    and r["step"] == ex["r2b_update"] and r["idx"] == ex["loader_index"]
                    and bad["diagnostics"]["residual_min_abs_nonzero"] == 5e-324
                    and bad["diagnostics"]["whitening_valid"] is False, "exclusion witness")
            failures[rid] = bad["iterate_sha256"]
    require(failures.keys() == removed.keys() and screen["recipes_screened"] == len(b["rows"])
            and min(x["r2b_update"] for x in removed.values()) == b["summary"]["updates"]+1, "screen")
    return failures


def bins(rows, key, omit=()):
    groups = defaultdict(list)
    for rid, r in rows.items():
        if rid not in omit:
            groups[r[key]].append(rid)
    return {i: tuple(v) for i, v in groups.items()}


def inversions(order):
    tree = [0] * (len(order)+1)
    result = 0
    for seen, rank in enumerate(order):
        i = rank
        result += seen
        while i:
            result -= tree[i]
            i -= i & -i
        while rank < len(tree):
            tree[rank] += 1
            rank += rank & -rank
    return result


def compare(before, after, removed, committed):
    require(set(before)-set(after) == set(removed) and not after.keys()-before.keys(), "set delta")
    rank = {k: i for i, k in enumerate((r for r in before if r in after), 1)}
    result = dict(pair_inversions=inversions([rank[k] for k in after]))
    packed = {}
    for key in ("batch", "step"):
        raw, old, new = bins(before, key), bins(before, key, removed), bins(after, key)
        packed[key] = raw, old, new
        for label, groups in [("raw", raw), ("filtered", old)]:
            changed = [i for i in groups.keys() | new.keys() if groups.get(i) != new.get(i)]
            result[f"{key}_{label}_changed_at_index"] = len(changed)
            result[f"{key}_{label}_first_change"] = min(changed, default=None)
        result[key+"_filtered_set_changed_at_index"] = sum(
            set(old.get(i, ())) != set(new.get(i, ())) for i in old.keys() | new.keys())
    # Retain original batch boundaries after deletions, dropping empty batches.
    def nested(rows):
        by_step = defaultdict(list)
        for group in bins(rows, "batch", removed).values():
            by_step[rows[group[0]]["step"]].append(group)
        return by_step
    left, right = nested(before), nested(after)
    result["step_nested_changed"] = sum(left[k] != right[k] for k in left.keys() | right.keys())
    diffs = []
    for rid, old in before.items():
        new = after.get(rid, {})
        line = dict(recipe_id=rid, carrier=old["carrier"], dt_s=old["dt_s"], deleted=not new,
                    b_committed=old["step"] <= committed, b_filtered_position=rank.get(rid))
        for field in ("position", "batch", "slot", "step"):
            line["b_"+field], line["c_"+field] = old[field], new.get(field)
        if new:
            require(all(new[k] == v for k, v in old.items()
                        if k not in ("position", "batch", "slot", "step")), "recipe drift")
            line.update(raw_moved=old["position"] != new["position"],
                        filtered_moved=rank[rid] != new["position"])
            for key, (raw, a, b) in packed.items():
                x, y = old[key], new[key]
                line[key+"_moved"] = x != y
                line[key+"_raw_peers"] = set(raw[x]) != set(b[y])
                line[key+"_filtered_peers"] = set(a[x]) != set(b[y])
                line[key+"_filtered_order"] = a[x] != b[y]
        diffs.append(line)
    flags = [k for k in next(x for x in diffs if not x["deleted"])
             if k.endswith(("_moved", "_peers", "_order"))]
    for line in diffs:
        for k in flags:
            line.setdefault(k, None)
    for name, part in (("survivors", diffs), ("b_committed", [x for x in diffs if x["b_committed"]])):
        result[name] = {k: sum(bool(x[k]) for x in part) for k in flags}
    result["first_filtered_position_change"] = min(
        (x["c_position"] for x in diffs if x["filtered_moved"]), default=None)
    result["same_step_prefix_overlap"] = sum(
        x["b_committed"] and (x["c_step"] or math.inf) <= committed for x in diffs)
    result["c_prefix_size"] = sum(r["step"] <= committed for r in after.values())
    result["max_filtered_shift"] = max(abs(rank[k]-v["position"]) for k, v in after.items())
    return result, diffs


PARENT_KEYS = """carrier dt_s lineage parent_id state_sha256 operator_sha256 origin direction
complexity candidate_id rhs_sha256 teacher_sha256 rhs_units coordinate_space source_space
kind variant physical_axis physical_force_l2_N nodal_support wavelength_m spectral_band
spectral_ratio_to_projected_upper projected_rank projected_extremes rayleigh_value
relative_ritz_residual absolute_ritz_residual ritz_index ritz_tolerance ritz_status
near_null_candidate interface_mass_fraction basis_orthogonality_error response_amplification""".split()
LINK_KEYS = ("operator_id", "operator_sha256", "carrier", "lineage", "state_sha256",
             "rhs_sha256", "parent_id", "candidate_id", "teacher_sha256", "descriptor",
             "stage_id", "recipe_id")


def tags(p, norm, hard):
    tests = dict(predictor=p["origin"] == "accepted_predictor", small_parent=p["rhs_norm"] < 1,
                 small_stage=norm < 1, hard=hard, interface_krylov=p["origin"] in
                 {"interface", "krylov_spectral"})
    return [k for k, v in tests.items() if v]


def family_rows(base, f, loader, src):
    op = f["operator_id"]
    require(f["split"] == "train" and f["family"] not in DENY
            and set(f["hp_layers"]) == {"CORE", "EXTENDED", "HARD"}
            and f["hp_layer_policy"] == "STAGE_AWARE", "TRAIN only")
    parents, stages = {}, defaultdict(list)
    excluded = set(f.get("excluded_parent_ids", []))
    for ref in f["hp_shards"] + f["hp_stage_appends"]:
        filename = ref["name"]
        require(Path(filename).name == filename and filename.endswith(".json")
                and filename.startswith((f"HP_SHARD-{op}-", f"HP_STAGE_SHARD-{op}-")), "shard")
        block = src.read(base / filename, ref)
        require(block["operator_id"] == op, "operator mismatch")
        for p in block.get("parents", []):
            if "vector_row" not in p or p["parent_id"] in excluded:
                continue
            require(p["split"] == "train" and p["status"] == "STRICT_TEACHER"
                    and p["carrier"] == f["family"] and p["dt_s"] == f["dt_s"]
                    and p["operator_sha256"] == f["matrix"]["matrix_digest"]
                    and p["lineage"] == f["group"] and p["parent_id"] not in parents, "parent")
            meta = {k: p.get(k) for k in PARENT_KEYS}
            cert = p["certificate"]
            meta.update(operator_id=op, loader=loader, parent_layer=p.get("layer", "CORE"),
                        rhs_norm=p["readback"]["rhs_norm"], descriptor=(p.get("predictor_descriptor")
                        or {}).get("sha256"), dofs=f["matrix"]["shape"][0], nnz=f["matrix"]["nnz"],
                        rank_sketch=f["direction_effective_rank_sketch"],
                        scaled_response_rayleigh=cert.get("scaled_response_rayleigh"),
                        certified_amplification=cert.get("response_amplification"),
                        cancellation=cert.get("cancellation_amplification"))
            parents[p["parent_id"]] = meta
        for st in block["stages"]:
            if (st["parent_id"] not in excluded and st["certificate"]["resolved"]
                    and "duplicate_of" not in st):
                stages[st["parent_id"]].append(st)
    require(len(parents) == f["parent_tasks"] and stages.keys() <= parents.keys(), "source parents")
    idx = len(parents)
    for pid, p in parents.items():
        for st in stages[pid]:
            proof = st["certificate"]
            norm = proof["stage_rhs_norm"]
            require(all(0 < x < math.inf for x in (norm, p["rhs_norm"]))
                    and 0 <= proof["original_closure_stage_relative"] < 1e-10, "stage norm")
            hard = str(st["stage"]).startswith("model_")
            yield dict(p, idx=idx, stage=st["stage"], stage_id=st["stage_id"],
                       iterate_sha256=st["iterate_sha256"], layer="HARD" if hard else p["parent_layer"],
                       recipe_id=digest([pid, st["stage_id"]]), focus_tags=tags(p, norm, hard),
                       stage_rhs_norm=norm, correction_norm=proof["correction_norm"],
                       relative_stage_norm=norm/p["rhs_norm"])
            idx += 1
    require(idx == f["tasks"], "source stages")


def train_metadata(src, root, prep):
    path = Path(prep["bank"]["path"])
    require(path.name == "HP_SNAPSHOT-" + prep["bank"]["sha256"] + ".json", "snapshot")
    bank = src.read(path, prep["bank"])
    monitor = src.read(root / "inputs/R2_MONITOR.json", prep["monitor"])
    families = bank["families"]
    require(bank["status"] == "DATA_ONLY" and monitor["source_split"] == "train"
            and monitor["snapshot_sha256"] == prep["bank"]["sha256"]
            and {f["operator_id"] for f in families} == set(bank["split_manifest"]["train"])
            and all(f["family"] not in DENY and f["split"] == "train" for f in families), "view")
    blocked = {(r["operator_id"], r["parent_id"]) for r in monitor["fit_excluded_parents"]}
    observed = {r["stage_id"]: r for r in monitor["monitor_recipes"]}
    require(len(blocked) == len(monitor["fit_excluded_parents"])
            and len(observed) == monitor["monitor_count"]
            and {(r["operator_id"], r["parent_id"]) for r in observed.values()} <= blocked, "monitor")
    fit, withheld, matched = {}, [], set()
    for i, (f, bind) in enumerate(zip(families, monitor["fit_bindings"], strict=True)):
        local = []
        for r in family_rows(path.parent, f, i, src):
            if (r["operator_id"], r["parent_id"]) in blocked:
                withheld.append(r)
                if r["stage_id"] in observed:
                    m = observed[r["stage_id"]]
                    require(m["recipe_index"] == r["idx"] and all(r[k] == m[k] for k in
                            ("parent_id", "operator_id", "operator_sha256", "stage", "carrier")), "monitor id")
                    matched.add(r["stage_id"])
            else:
                require(r["recipe_id"] not in fit, "duplicate recipe")
                fit[r["recipe_id"]] = r
                local.append(r)
        require(bind["operator_id"] == f["operator_id"] and len(local) == bind["fit_eligible_stages"]
                and len(count(local, "parent_id")) == bind["fit_parents"], f"fit link {i}")
    require(len(fit) == monitor["fit_eligible_stage_count"] == prep["fit_eligibility"]["recipes"]
            and len(count(fit.values(), "parent_id")) == monitor["fit_parent_count"]
            and len(withheld) == monitor["excluded_source_stage_counts"]["eligible"]
            and len(fit)+len(withheld) == bank["supervised_recipes"] and observed.keys() == matched
            and {(r["operator_id"], r["parent_id"]) for r in withheld} == blocked, "fit closure")
    return fit, withheld, monitor


def intersect(a, b, keys=LINK_KEYS):
    return {k: len(({r[k] for r in a} & {r[k] for r in b}) - {None, ""}) for k in keys}


def components(rows):
    # All stages of one operator share its node. Join links by every observed identity.
    parent, seen = {}, {}

    def find(op):
        parent.setdefault(op, op)
        while parent[op] != op:
            parent[op] = parent[parent[op]]
            op = parent[op]
        return op

    for r in rows:
        a = find(r["operator_id"])
        for k in LINK_KEYS[1:]:
            if r.get(k):
                b = find(seen.setdefault((k, r[k]), a))
                if a != b:
                    parent[max(a, b)] = min(a, b)
                    a = min(a, b)
    return {k: find(k) for k in parent}


def split(fit, withheld, removed):
    from itertools import chain
    mapping = components(chain(fit.values(), withheld))
    blocked = {mapping[r["operator_id"]] for r in withheld}
    clean = defaultdict(list)
    dev = []
    for rid, r in fit.items():
        comp = mapping[r["operator_id"]]
        r["component"] = comp
        if rid in removed:
            r["strict"] = r["outer"] = "excluded_precision"
        elif comp in blocked:
            r["strict"], r["outer"] = "quarantine", "inner_fit"
            dev.append(r)
        else:
            clean[comp].append(r)
    require(len(clean) == 2 and dev, "expected two monitor-free components")
    train, check = sorted(clean.values(), key=lambda x: -len(x))
    for label, rows in (("train", train), ("check", check)):
        for r in rows:
            r["strict"], r["outer"] = label, "outer_check"
    overlaps = {"strict_train_check": intersect(train, check),
                "strict_monitor": intersect(train+check, withheld),
                "outer_inner": intersect(train+check, dev),
                "original_fit_monitor": intersect(fit.values(), withheld)}
    for k, v in overlaps.items():
        if k != "original_fit_monitor":
            require(not any(v.values()), k)
        else:
            require(not any(v[x] for x in LINK_KEYS[4:]), "monitor alias leakage")
    require(len(dev)+len(train)+len(check)+len(removed) == len(fit), "partition")
    return dict(components=len(set(mapping.values())), monitor_components=len(blocked),
                overlaps=overlaps), train, check, dev


def validate_fit(fit, b, c, failures):
    for rid, r in b["rows"].items():
        meta = fit[rid]
        require(all(meta[k] == v for k, v in r.items() if k in meta)
                and r["goal_qualified"] is False
                and (r["focus_assignment"] == "base" or r["focus_assignment"] in r["focus_tags"]),
                "metadata mismatch " + rid)
        if rid in failures:
            require(meta["iterate_sha256"] == failures[rid], "bad iterate binding")
    supply = b["plan"]["focus"]["supply"]
    require(supply == c["plan"]["focus"]["supply"], "different supply")
    for tag, exp in supply.items():
        rows = [r for r in fit.values() if tag == "base" or tag in r["focus_tags"]]
        require(exp == dict(parents=len(count(rows, "parent_id")), recipes=len(rows)), "supply " + tag)


def quantiles(rows, k):
    vals = sorted(r[k] for r in rows if r[k] is not None)
    if not vals:
        return dict(n=0)
    require(all(math.isfinite(x) for x in vals), k)
    return dict(n=len(vals), minimum=vals[0], q05=vals[math.ceil(.05*len(vals))-1],
                median=statistics.median(vals), q95=vals[math.ceil(.95*len(vals))-1], maximum=vals[-1])


def describe(rows):
    parents = count(rows, "parent_id")
    unique = list({r["parent_id"]: r for r in rows}.values())
    links = count(rows, "operator_id")
    return dict(n=len(rows), parents=len(parents), multiplicity=Counter(parents.values()),
                effective_parents=len(rows)**2/sum(x*x for x in parents.values()),
                links=len(links), matrices=len(count(rows, "operator_sha256")),
                carriers=len(count(rows, "carrier")), lineages=len(count(rows, "lineage")),
                largest_three_links=sum(sorted(links.values(), reverse=True)[:3]),
                max_link=max(links.values()), min_link=min(links.values()),
                categories={k: count(rows, k) for k in ("stage", "origin", "layer", "direction",
                    "complexity", "dt_s", "spectral_band", "ritz_status", "rhs_units", "coordinate_space")},
                membership=Counter(t for r in rows for t in r["focus_tags"]),
                unique_parent_spectral=count(unique, "spectral_band"),
                parent_norm_once=quantiles(unique, "rhs_norm"),
                metrics={k: quantiles(rows, k) for k in ("rhs_norm", "stage_rhs_norm",
                    "relative_stage_norm", "correction_norm", "physical_force_l2_N",
                    "rayleigh_value", "relative_ritz_residual", "spectral_ratio_to_projected_upper",
                    "certified_amplification", "scaled_response_rayleigh", "cancellation")})


def export(out, fit, b, c, train, check, dev):
    scopes = dict(FIT=list(fit.values()), B_plan=[fit[k] for k in b["rows"]],
                  B_committed=[fit[k] for k in b["done"]], C_committed=[fit[k] for k in c["done"]],
                  C_at_B_stop=[fit[k] for k, v in c["rows"].items() if v["step"] <= b["summary"]["updates"]],
                  strict_train=train, strict_check=check, inner_fit=dev, outer_check=train+check)
    for name, run in (("B", b), ("C", c)):
        scopes[name+"_selected"] = [fit[k] for k, v in run["done"].items()
                                    if v["step"] <= run["summary"]["selected_step"]]
    result = {k: describe(v) for k, v in scopes.items()}
    for key, rows in scopes.items():
        result[key]["lineage_sizes_desc"] = sorted(count(rows, "lineage").values(), reverse=True)
        result[key]["sum_dofs"] = sum(r["dofs"] for r in rows)
        result[key]["sum_nnz"] = sum(r["nnz"] for r in rows)
    for k, rows in scopes.items():
        result[k]["C_overlap"] = sum(r["recipe_id"] in c["rows"] for r in rows)
    group_stats = []
    for scope, rows in scopes.items():
        for field in ("operator_id", "operator_sha256", "lineage", "stage", "origin", "complexity",
                      "spectral_band", "direction", "dt_s", "layer", "carrier"):
            groups = defaultdict(list)
            for r in rows:
                groups[r[field]].append(r)
            for key, items in groups.items():
                group_stats.append(dict(scope=scope, field=field, value=key, n=len(items),
                    parents=len(count(items, "parent_id")), links=len(count(items, "operator_id")),
                    matrices=len(count(items, "operator_sha256")), total_dofs=sum(r["dofs"] for r in items),
                    total_nnz=sum(r["nnz"] for r in items), hard=count(items, "layer")["HARD"],
                    rhs_median=statistics.median(r["rhs_norm"] for r in items),
                    stage_median=statistics.median(r["stage_rhs_norm"] for r in items)))
    table(out/"distributions.csv", group_stats)
    table(out/"train_metadata.csv", (dict(r, focus_tags="|".join(r["focus_tags"])) for r in fit.values()))
    table(out/"partition.csv", (dict(recipe_id=k, stage_id=r["stage_id"], parent_id=r["parent_id"],
          operator_id=r["operator_id"], matrix=r["operator_sha256"], lineage=r["lineage"],
          component=r["component"], strict=r["strict"], outer=r["outer"],
          in_B_done=k in b["done"], in_C_done=k in c["done"]) for k, r in fit.items()))
    return result


def quota(run):
    focus = run["plan"]["focus"]
    done = list(run["done"].values())
    return dict(requested=focus["quota_requested"], assigned=focus["quota_assigned"],
                deficits=focus["quota_deficits"], tags=focus["tag_counts"],
                committed=count(done, "focus_assignment"), supply=focus["supply"])


def write_json(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)


def replay(source, fit, b, c, removed):
    """Replay only the two pure planning modules, verified before import."""
    import runpy
    from types import SimpleNamespace
    import numpy as np

    pins = {"hp_focus": "ddc328bd787128c0c623af86a25cd512cc7241db16505190e06af75dc1260294",
            "sampling": "42f8d876536ddb6b4b88646c32b75ddfa53d913e35b55accfefdec167596c189"}

    def load(name):
        path = source / "scripts" / "amhf_p12" / (name + ".py")
        require(sha(path.read_bytes().replace(b"\r\n", b"\n")) == pins[name], name + " version")
        return SimpleNamespace(**runpy.run_path(str(path)))

    focus, sampler = load("hp_focus"), load("sampling")
    items = [focus.FocusRecipe(r["loader"], r["idx"], r["parent_id"], tuple(r["focus_tags"]), key)
             for key, r in fit.items()]
    prog = b["prog"]
    chosen, report = focus.select_focus(items, prog["focus_recipes"], seed=prog["seed"],
                                        cycle=0, parent_cap=prog["parent_cap"])
    require(all(report[k] == b["plan"]["focus"][k] for k in ("quota_assigned", "quota_requested",
            "supply", "quota_deficits", "parent_cap", "tag_counts")), "replay quotas")
    for run in (b, c):
        plan = run["plan"]
        labels, groups = defaultdict(list), {}
        expected = {}
        for rid, r in fit.items():
            loader = r["loader"]
            key = loader, r["idx"]
            if key not in chosen or (run is c and rid in removed):
                continue
            lane = chosen[key]
            expected[rid] = lane
            groups[loader] = sampler.OperatorStratum(r["lineage"], r["operator_sha256"], r["dt_s"],
                                                    r["carrier"], "train", r["operator_id"])
            labels[loader].append(sampler.RecipeStratum(r["origin"], f"focus/{lane}/{r['complexity']}",
                                  r["direction"], r["stage"], r["parent_id"], r["idx"]))
        require(expected == {k: v["focus_assignment"] for k, v in run["rows"].items()}, "replay selection")
        order, cov = sampler.hierarchical_epoch(list(labels.values()), prog["seed"], 0, prog["batch_size"],
                      prog["accumulation"], operator_groups=list(groups.values()),
                      max_updates=plan["updates_limit"], bank_sha256=plan["bank"]["sha256"])
        target = [[(a["loader_group"], list(a["indices"])) for a in g] for g in plan["window"]]
        require([[(j, list(ids)) for j, ids in g] for g in order] == target
                and cov["schedule_sha256"] == plan["coverage"]["schedule_sha256"], "replay order")
    return dict(status="MATCH_BOTH", numpy=np.__version__, sources=pins)


def audit(root, out, source=None):
    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=False)
    src = Sources()
    b, c = [read_run(root, name, src) for name in RUNS]
    failures = check_exclusion(root, src, b, c)
    delta, diffs = compare(b["rows"], c["rows"], failures, b["summary"]["updates"])
    table(out/"delta.csv", diffs)
    fit, withheld, monitor = train_metadata(src, root, c["prep"])
    validate_fit(fit, b, c, failures)
    replay_result = replay(source, fit, b, c, failures) if source else dict(status="NOT_RUN")
    partition, train, check, dev = split(fit, withheld, failures)
    table(out/"inputs.csv", src.log)
    table(out/"schedule.csv", (dict(run=name, committed=rid in run["done"], **row)
          for name, run in (("B", b), ("C", c)) for rid, row in run["rows"].items()))
    summary = dict(runs={k: dict(v["summary"], quota=quota(v)) for k, v in (("B", b), ("C", c))},
                   delta=delta, replay=replay_result, split=partition, monitor={k: monitor[k] for k in (
                   "monitor_count", "monitor_operator_links", "excluded_source_stage_counts")},
                   monitor_excluded_parents=len(monitor["fit_excluded_parents"]),
                   distributions=export(out, fit, b, c, train, check, dev),
                   scope="TRAIN metadata only. Retrospective. No model evaluation.")
    write_json(out/"PUBLIC_SUMMARY.json", summary)
    hashes = {}
    for p in out.iterdir():
        with p.open("rb") as f:
            hashes[p.name] = hashlib.file_digest(f, "sha256").hexdigest()
    write_json(out/"receipt.json", dict(status="ready_for_review", python=platform.python_version(),
               module=sha(Path(__file__).read_bytes()), hashes=hashes, input_reads=len(src.log),
               elapsed_s=time.monotonic()-start, model="NOT_RUN", ci="NOT_RUN"))
    print(json.dumps(delta, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--source", type=Path, help="PR68 checkout for exact sampler replay")
    args = cli.parse_args()
    audit(args.root, args.out, args.source)
