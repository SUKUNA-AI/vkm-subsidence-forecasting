"""Forward-only signed SiLU counts and the actual C1 reference norms on TRAIN."""
import sys
from pathlib import Path
from capture import setup, get_batch, read, production_gradient_route, torch
from gradient import GROUPS, PLAN
from geometry import write_csv


@torch.no_grad()
def probe(root, out):
    order = read(root / "R2C/prepared_R2C_26998/TRAINING_PLAN.json", PLAN)["window"]
    plan, models = setup(root, ["init", "R2B", "R2C"])
    rows, scales = [], []

    def observe(name):
        def hook(module, inputs, output):
            x = inputs[0]
            if x.numel():
                if not torch.isfinite(x).all():
                    raise ArithmeticError(name)
                rows.append(dict(group=group, micro=j, model=label, layer=name,
                                 count=x.numel(), left5=int((x <= -5).sum()),
                                 left8=int((x <= -8).sum()), right8=int((x >= 8).sum())))
        return hook

    for group in GROUPS:
        item = order[group][0]["recipes"][0]
        batch = get_batch(root, (item["carrier"], item["dt_s"]), models["init"], plan)
        for j, micro in enumerate(order[group]):
            if any(row["operator_sha256"] != batch.scope["operator_sha256"] for row in micro["recipes"]):
                raise ValueError(group)
            carrier, prepared, target, rhs, base, residual, phy = batch.prepare(
                models["init"], micro["indices"], epoch=1)
            star = target - base
            astar = phy.operator(star)
            for i in range(len(star)):
                scales.append(dict(group=group, micro=j, index=i, stage=float(residual[i].norm()),
                                   parent=float(rhs[i].norm()), weighted=float((phy.root_invdiag*residual)[i].norm()),
                                   motion=float(star[i].norm()), energy=float((star[i]@astar[i]).sqrt())))
            for label, model in models.items():
                model.train()
                hooks = [layer.register_forward_hook(observe(name)) for name, layer in model.named_modules()
                         if type(layer) is torch.nn.SiLU]
                try:
                    with production_gradient_route(model):
                        batch._decoded_modes(model, carrier, prepared, phy)
                finally:
                    for h in hooks:
                        h.remove()
        print(group, len(scales), flush=True)
        del batch
    if len(scales) != 26 or not rows:
        raise ValueError("Incomplete TRAIN probe")
    write_csv(out / "activation.csv", rows)
    write_csv(out / "reference_norms.csv", scales)


if __name__ == "__main__":
    probe(*map(Path, sys.argv[1:]))
