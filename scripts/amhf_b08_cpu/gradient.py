"""Replay C1 on four fixed TRAIN groups. No optimizer, no state writes."""
import csv
import time
import sys
import json
from pathlib import Path
from capture import setup, get_batch, read, production_gradient_route, np, torch, save
from scripts.amhf_p12.hp_objective import c1_weights, _mean_nonnegative, C1_REVISION

GROUPS = (1104, 447, 241, 2918)
PLAN = "a6714eae374591a4a997ef40d596dc001145564b49896387273ad45471fd69d5"


def gradient(v, params, retain):
    if not v.requires_grad:
        return np.zeros(sum(p.numel() for p in params))
    return np.concatenate([g.detach().numpy().reshape(-1).astype(float) if g is not None
                           else np.zeros(p.numel()) for p, g in zip(
                               params, torch.autograd.grad(v, params, allow_unused=True, retain_graph=retain))])


def replay(batch, model, micro, directory):
    params = tuple(model.parameters())
    received, activation = [], []
    def feature(module, inputs, out):
        x = inputs[0].detach()
        if not x.numel():
            return
        activation.append([x.numel(), (x.abs() >= 8).sum().item(), x.abs().max().item()])
    hooks = [m.register_forward_hook(feature) for m in model.modules() if type(m) is torch.nn.SiLU]
    try:
        loss = batch.loss(model, micro["indices"], epoch=1, reuse_actions=True, hp_config=C1_REVISION,
                          hp_observer=lambda step, obj: received.append(obj))
    finally:
        for hook in hooks:
            hook.remove()
    obs, = received
    rows = []
    terms = list(c1_weights())
    for i, recipe in enumerate(micro["recipes"]):
        if recipe["goal_qualified"] or batch.family.sample_metadata(micro["indices"][i])["stage_id"] != recipe["stage_id"]:
            raise ValueError("unexpected goal mask or stage")
        row = dict(stage=recipe["stage"], kind=recipe["origin"], **{
            k: getattr(obs, k).ratio[i].item() for k in ("raw_parent","raw_stage","guarded_parent","guarded_stage")})
        for term in terms:
            row[term] = obs.terms[term][i].item()
            row[term+"_on"] = int(obs.enabled[term][i])
        rows.append(row)
    g = np.stack([gradient(_mean_nonnegative(obs.terms[k]), params, True) for k in terms])
    total = gradient(loss,params,False)
    directory.with_suffix(".json").write_text(json.dumps(rows,allow_nan=False))
    save(directory.with_suffix(".npz"), terms=g, total=total, loss=loss.item(), activation=activation)


def main(root,out):
    dst = out/"gradient"
    dst.mkdir(exist_ok=True)
    order = read(root/"R2C/prepared_R2C_26998/TRAINING_PLAN.json", PLAN)["window"]
    plan, models = setup(root, ["init","R2B","R2C"])
    first = models["init"]
    (dst/"names.json").write_text(json.dumps([(n,p.numel()) for n,p in first.named_parameters()]))
    (dst/"weights.json").write_text(json.dumps(c1_weights()))
    for index in GROUPS:
        group = order[index]
        item = group[0]["recipes"][0]
        batch = get_batch(root, (item["carrier"], item["dt_s"]), first, plan)
        for label, model in models.items():
            t = time.perf_counter()
            model.train()
            state = [p.detach().clone() for p in model.state_dict().values()]
            with production_gradient_route(model):
                for i, micro in enumerate(group):
                    if any(row["operator_sha256"] != batch.scope["operator_sha256"] for row in micro["recipes"]):
                        raise ValueError("group mismatch")
                    base = dst / f"{index}_{label}_{i}"
                    if not base.with_suffix(".npz").exists():
                        replay(batch, model, micro, base)
            if not all(torch.equal(a,b) for a,b in zip(state, model.state_dict().values(), strict=True)):
                raise ValueError("state mutated")
            print(index, label, len(group), time.perf_counter()-t, flush=True)
        del batch


if __name__ == "__main__":
    main(*map(Path,sys.argv[1:]))
