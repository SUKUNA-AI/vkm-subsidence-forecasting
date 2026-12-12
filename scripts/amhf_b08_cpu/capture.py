"""Frozen CPU replay. Outputs are restricted to the private research store."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from contextlib import nullcontext

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
from scipy import sparse
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "src")]
from scripts.amhf_p11.train_residual_pse import UnifiedPhysicsPSE
from scripts.amhf_p12 import native_bank, sparse_train as st
from scripts.amhf_p12.hp_gradient_route import production_gradient_route
from vkm_world.representations.world0.forecast_learning import best_residual_modes, measure_seed_gain

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.set_float32_matmul_precision("highest")

PLAN = "129823e393766bb9de534f973aa1958041fb1ff704c29bf4ba1c66b50f806cae"
DEV = "864e3e8a98d44c64b66d3288bc630b5786e52203093a6167ab73932ad4a9b458"
MONITOR = "b7af1324a303706a7e493301f4c8a2565ddfe2fd499693df84081d8bf411f401"
BANK = "c68e3ed5ef78718a19039c060f7b5e6acdb774a50500ed72ae381faf9d7783ef"
PINS = {
    "init": ("r2c-26998", "INITIALIZATION", "c96703c5a0c3c5a6d17c48f9ef83b8ab0080b6dee45839474e787e83d18d8d90"),
    "HP": ("r2c-26998", "incumbent", "e66962c3c95ca0da797a57c1a2387c96adc81cd6cb3506f70c6fea278732ed3f"),
    "R2B": ("r2b-27000", "selected", "79b5c35aefdd7029a54c84e62d25e61c03a76283330dc9cd79018861b1ab48cc"),
    "R2C": ("r2c-26998", "selected", "166367d57c713b0f575bf22a404520bb632dd6edeba9276b411931cef8b29329"),
    "R2B_last": ("r2b-27000", "last", "48ae56084fd639d48921e25d009e0050788f1126734e5041bbe856e1f932f08f"),
}
EXTRA = dict(best_mechanics="e1ff8c97a0987f7738cf7d46b43897f8538394bc2afda4f77b4d9be7bcb86c0c",
             best_stability="33ee9e73fca2bad86cd2dfa6b063aa14b3c3c3f0872e5acfed313ac909aad0fb",
             best_typical="461d7c89826a35e5215e8616b171b922697ace3c027b894cda5e1b1d54ec878f",
             last="b6551f0e077e104d16f318512653b6a5a46c60a96b8a59f097481310dbd91eda",
             incumbent="badbd35627dd21a31ff10cc581150200d905d9874eec1ce7876f05867eb1d1ba",
             warm_initialization="44d11d49c41651fddcf74df6fa3509094b4d4df3802f6cc7e71b3963570a0d76")


def verify(path, pin):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != pin:
            raise ValueError(f"Pin mismatch: {path.name}")
    return path


def read(path, pin):
    return json.loads(verify(path, pin).read_bytes())


def setup(root, names, hp_long=None):
    plan = read(root / "inputs/P12_PLAN.json", PLAN)
    models = {}
    for name in names:
        if name in PINS:
            sub, stem, pin = PINS[name]
            path = root / "runs" / sub / "model" / (stem + ".pt")
        else:
            stem = name.removeprefix("HP_")
            pin, path = EXTRA[stem], hp_long / (stem + ".pt")
        chk = torch.load(verify(path, pin), weights_only=True, map_location="cpu")
        model = UnifiedPhysicsPSE(**plan["model"])
        if model.signature != chk["signature"] or model.schema.manifest() != chk.get("model_schema", chk["schema"]):
            raise ValueError(name)
        model.load_state_dict(chk["model"], strict=True)
        models[name] = model.eval()
    return plan, models


def get_batch(root, key, model, plan):
    if key == ("B08", 1972350):
        bank, split = verify(root / "inputs/DEVELOPMENT_BANK.json", DEV), "dev"
    else:
        bank = Path(json.loads((root / "R2C/PREPARED_R2C_26998.json").read_bytes())["bank"]["path"])
        verify(bank, BANK)
        split = "train"
        if key not in {(x["carrier"], x["dt_s"]) for x in read(
                root / "inputs/R2_MONITOR.json", MONITOR)["fit_bindings"]}:
            raise ValueError("Outside permitted TRAIN links")
    family, = native_bank.load_family(bank, split, operator_keys={key})
    if (family.record["family"], family.dt_s) != key or family.record["split"] != split:
        raise ValueError("Unexpected operator")
    return st.NativeSparseBatch(family, model, torch.device("cpu"), plan, st.ResidentCache(2**31),
                                partition_size=48, goal_floor_m=1.e-8, native_curriculum=st.NATIVE_CURRICULUM,
                                execution_policy="resident-fp32-hp")


def save(path, **arrays):
    if not all(np.isfinite(a).all() for a in arrays.values()):
        raise ArithmeticError(path)
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as stream:
        np.savez(stream, **arrays)
    tmp.rename(path)


def capture(batch, indices, epoch, models, out):
    out.mkdir(exist_ok=True, parents=True)
    family = batch.family
    A = family.matrix
    first = next(iter(models.values()))
    _, _, phys, (seed, _), domain, _ = batch.workset(first)
    mech = domain.mechanics
    desc = {"matrix": batch.scope["operator_sha256"], "n": A.shape[0], "nnz": A.nnz,
            "dt_s": family.dt_s, "indices": indices, "torch": str(torch.__version__)}
    meta = out / "input.json"
    if meta.exists() and json.loads(meta.read_bytes()) != desc:
        raise ValueError("Incompatible prior identity")
    if not meta.exists():
        for k, a in dict(A=A, P=mech.decoder.protected, L=mech.decoder.lift,
                         G=getattr(family, "goals", None)).items():
            if a is not None:
                sparse.save_npz(out / (k + ".npz"), sparse.csr_matrix(a), compressed=False)
        save(out / "layout.npz", owner=mech.owner, ptr=mech.decoder.layout.d_ptr,
             U=family.U, Q=family.Q)
        meta.write_text(json.dumps(desc))
    for start in range(0, len(indices), 2):
        chunk = indices[start:start+2]
        prefix = out / str(start)
        if all((out / f"{start}_{name}.npz").exists() for name in models):
            continue
        carrier, prepared, target, rhs, base, residual, phy = batch.prepare(first, chunk, epoch=epoch)
        b, x, y = rhs.numpy(), base.numpy(), target.numpy()
        inp = prefix.with_suffix(".npz")
        if not inp.exists():
            t = time.perf_counter()
            residuals = [bi - A @ xi for bi, xi in zip(b, x)]
            local = [mech.complement_rhs(ri, mech.local_precondition(ri))[0] for ri in residuals]
            global_ = [mech.complement_rhs(ri, seed.global_action(ri, operator_sha256=seed.operator_sha256))[0]
                       for ri in residuals]
            save(inp, b=b, base=x, target=y, local=local, coarse=global_, r_torch=residual.numpy(),
                 classical_s=time.perf_counter()-t)
        else:
            with np.load(inp) as old:
                for k, a in (("b", b), ("base", x), ("target", y)):
                    np.testing.assert_array_equal(old[k], a)
        for label, model in models.items():
            dest = out / f"{start}_{label}.npz"
            if dest.exists():
                continue
            with (nullcontext() if label == "legacy" else production_gradient_route(model)):
                t = time.perf_counter()
                f, c = batch._decoded_modes(model, carrier, prepared, phy)
                elapsed = time.perf_counter() - t
            weights = st._mode_scales(phy, residual, f, c, packed=True).numpy()
            rows = [best_residual_modes(A, bi, xi, (fi, ci)) for bi, xi, fi, ci in zip(b, x, f.numpy(), c.numpy())]
            guard = base + torch.as_tensor(np.stack([z[0] for z in rows]))
            coeff = [[z[1]["fine_weight"], z[1]["coarse_weight"]] for z in rows]
            cols = {}
            for arm, v in (("base", base), ("raw", base+f+c), ("guarded", guard)):
                cols.update({arm+"_"+k: val.sqrt().numpy() for k, val in phy.errors(v, rhs, target).items()})
            useful = [measure_seed_gain(A, bi, xi, gi, min_gain=1e-8)["accepted"] for bi, xi, gi in zip(b, x, guard.numpy())]
            save(dest, fine=f.numpy(), coarse=c.numpy(), coeff=coeff, train_coeff=weights,
                 useful=useful, forward_s=elapsed, **cols)
        print(out.name, start, round(elapsed, 2), flush=True)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("split", choices=["b08", "monitor"])
    parser.add_argument("--hp-long", type=Path)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    dev = args.split == "b08"
    names = list(PINS) if dev else list(PINS)[:4]
    if dev and args.hp_long:
        names += ["HP_"+k for k in EXTRA]
    plan, models = setup(args.root, names, args.hp_long)
    if dev:
        models["legacy"] = models["HP"]
        groups = {("B08", 1972350): list(range(32))}
    else:
        groups = {}
        for row in read(args.root / "inputs/R2_MONITOR.json", MONITOR)["monitor_recipes"]:
            groups.setdefault((row["carrier"], row["dt_s"]), []).append(row["recipe_index"])
    for i, (key, indices) in enumerate(groups.items()):
        if i % args.parts == args.part:
            batch = get_batch(args.root, key, models["HP"], plan)
            capture(batch, indices, None if dev else 1, models, args.out / args.split / ("%s_%d" % key))
            del batch


if __name__ == "__main__":
    main()
