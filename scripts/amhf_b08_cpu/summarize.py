"""Verify the frozen CPU campaign and export only aggregated figures and metrics."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PRIMARY = ["init", "HP", "R2B", "R2C"]
NAMES = ["Старт", "HP", "R2B", "R2C"]
COLORS = ["#718298", "#157773", "#5362b0", "#ce552c"]
KEY = ["operator", "index"]
TERMS = ["raw", "guarded", "growth", "weighted", "energy", "motion", "goal"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#c0cad6", "font.size": 10, "text.color": "#142b45",
                     "axes.labelcolor": "#142b45", "axes.titleweight": "bold",
                     "xtick.color": "#38506b", "ytick.color": "#38506b"})


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(out, key):
    return pd.read_csv(out / (key + ".csv"), float_precision="round_trip")


def summarize(out, dest, state):
    dest.mkdir(exist_ok=True, parents=True)
    records, summaries, portions = {}, [], []
    for split, n, k in [("b08", 32, 14), ("monitor", 120, 6)]:
        df = read(out, split + "_paired")
        df["active"] = df.active.astype(str).str.zfill(2)
        require(not df.duplicated(KEY + ["model"]).any(), "duplicate model/task")
        grouped = df.groupby(KEY)
        require(len(grouped) == n and df.model.nunique() == k and grouped.size().eq(k).all(), "missing arm")
        for field in ("matrix", "rhs_sha", "x_sha", "target_sha", "r_sha"):
            require(grouped[field].nunique().eq(1).all(), field)
        require(np.isfinite(df[["base", "raw", "guard", "guard_q", "closure", "teacher_closure"]]).all().all(),
                "invalid paired metric")
        require(df.closure.max() <= 1e-10 and df.teacher_closure.max() <= 1e-10, "teacher closure")
        require(df.guard_q.between(0., 1.).all(), "force gain")
        table = df[df.model.isin(PRIMARY)].copy()
        records[split] = table
        for model, t in df.groupby("model"):
            summaries.append(dict(split=split, model=model, tasks=len(t), median_raw=t.raw.median(),
                                  median_guard=t.guard.median(), mean_guard=t.guard.mean(),
                                  p95_guard=t.guard.quantile(.95), max_guard=t.guard.max(),
                                  both=int(t.active.eq("11").sum()), local_only=int(t.active.eq("10").sum()),
                                  coarse_only=int(t.active.eq("01").sum()), neither=int(t.active.eq("00").sum()),
                                  median_scale=t.raw_scale.median(), median_gain=t.gain.median(),
                                  median_q=t.guard_q.median(), mean_q2=t.guard_q.pow(2).mean(),
                                  mean_line_q2=t.scale_q.pow(2).mean(), mean_span_q2=t.span_q.pow(2).mean()))
        cross = read(out, split + "_cross").set_index(KEY)
        require(cross.index.is_unique and len(cross) == n, "missing swap")
        for model in ["HP", "R2C"]:
            arm = table[table.model == model].set_index(KEY).loc[cross.index]
            np.testing.assert_allclose(arm.guard_q, cross[model + "_" + model], atol=2e-12, rtol=0.)
        np.testing.assert_allclose(cross.local_delta + cross.coarse_delta,
                                   cross.R2C_R2C**2 - cross.HP_HP**2, atol=1e-15, rtol=0.)
        bands = read(out, split + "_bands")
        np.testing.assert_allclose(bands.A_low + bands.A_middle + bands.A_high,
                                   bands.stage_res**2, atol=3e-14, rtol=0.)
        for model, t in bands.groupby("model"):
            require(len(t) == n and not t.duplicated(KEY).any(), "spectrum")
            portions.append(dict(split=split, model=model, **t.filter(regex="^[AH]_").mean().to_dict()))
    require(set(records["b08"].matrix).isdisjoint(records["monitor"].matrix), "same operator")
    b = records["b08"]
    require(b.oracle_gap.notna().all(), "incomplete oracle")
    compare = b.pivot(index="index", columns="model", values=[
        "base", "raw", "guard", "gain", "guard_q", "local_q", "coarse_q", "scale_q", "span_q",
        "raw_scale", "cos_sum", "l1", "l2", "active", "sigma_min", "correlation",
        "guarded_energy", "guarded_motion", "guarded_surface", "oracle_gap"])
    compare.columns = ["_".join(v) for v in compare.columns]
    require(compare.index.tolist() == list(range(32)), "B08 order")
    compare.to_csv(out/"comparison32.csv")
    pd.DataFrame(summaries).to_csv(dest/"models.csv", float_format="%.10g", index=False)
    pd.DataFrame(portions).to_csv(dest/"bands.csv", float_format="%.10g", index=False)
    graphs(records, read(out, "b08_bands"), read(out, "pcg"), state, dest)
    gradients(out, dest)


def write(fig, path):
    fig.savefig(path, dpi=155, bbox_inches="tight", facecolor="white", metadata={"Software": "Matplotlib"})
    plt.close(fig)


def graphs(records, bands, pcg, state, dest):
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.7), layout="constrained")
    for ax, (split, field, title) in zip(axes.flat, [
            ("b08","raw_scale","B08   ·   Амплитуда в силах   ‖Ad‖ / ‖r‖"),
            ("b08","guard_q","B08   ·   Остаток после защиты   q"),
            ("b08","guard","B08   ·   Невязка к нагрузке   R"),
            ("monitor","guard_q","TRAIN   ·   Остаток после защиты   q")]):
        frame = records[split]
        for m, label, color in zip(PRIMARY, NAMES, COLORS):
            # Quantiles only. No individual task identifiers or raw records in PUBLIC.
            vals = frame.loc[frame.model == m, field]
            probs = np.arange(.05, 1., .05)
            ax.plot(vals.quantile(probs), probs*100, lw=2.2, color=color, label=label)
        if field == "raw_scale":
            ax.set_xscale("log")
            ax.axvline(1., color="#445566", ls=":", lw=1)
            ax.legend(frameon=False, loc="upper left", ncol=2)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylabel("Процентиль, %")
        ax.grid(alpha=.22)
    write(fig, dest/"distribution.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    names = ["HP", "HP_local", "R2C", "R2C_local"]
    stack = bands.groupby("model")[["A_low","A_middle","A_high"]].mean().loc[names]
    left = np.zeros(4)
    for col, label, color in zip(stack, ["Нижнее","Среднее","Верхнее"], ["#315778","#35a49b","#f9ad55"]):
        axes[0].barh(range(4), stack[col], left=left, color=color, label=label, height=.56)
        left += stack[col].to_numpy()
    axes[0].set_yticks(range(4), ["HP", "HP, лок.", "R2C", "R2C, лок."])
    axes[0].invert_yaxis()
    axes[0].set_title("B08   ·   Вклады окон A в среднее q²", loc="left", fontsize=11)
    axes[0].set_xlabel("Доля от квадрата входной невязки")
    axes[0].legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -.2), ncol=3, fontsize=9)
    for key, name, color in zip(["anchor","classical","HP","R2C"],
                                 ["База","Два решателя","HP","R2C"], [COLORS[0],*COLORS[2:3],COLORS[1],COLORS[3]]):
        curve = pcg[pcg.model == key].groupby("k").q_b
        require(len(curve) == 25 and curve.size().eq(32).all(), "unequal PCG horizons")
        axes[1].plot(curve.median(), lw=2., label=name, color=color)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Шаги PCG после начальной поправки")
    axes[1].set_title("B08   ·   Медиана R, логарифмическая шкала", loc="left", fontsize=11)
    axes[1].grid(alpha=.22)
    axes[1].legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -.2), ncol=4, fontsize=9)
    write(fig, dest/"spectra.png")

    hist = read(state, "monitor")
    hist = hist[(hist.run=="R2C") & (hist.step>0)].sort_values("step")
    require(len(hist)==14 and hist.step.iloc[-1]==3386, "incomplete monitor")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.3), layout="constrained")
    for ax, pairs, title in zip(axes,
            [[("score", "Оценка")], [("guarded_residual_p50","Медиана R"),
              ("guarded_residual_p95","P95 R"), ("macro_mean","По операторам")]],
            ["Оценка отбора R2C", "Невязка TRAIN относительно шага 256"]):
        for (field, label), cl in zip(pairs, COLORS[1:]):
            scale = hist[field].iloc[0] if field != "score" else 1.
            ax.plot(hist.step, hist[field]/scale, ".-", label=label, color=cl, lw=1.8, ms=8)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("Шаг оптимизатора")
        ax.grid(alpha=.22)
    axes[1].legend(frameon=False, fontsize=9)
    write(fig, dest/"selection.png")


def gradients(out, dest):
    z = read(out, "gradient_cosines")
    terms = read(out, "gradient_terms")
    groups = read(out, "gradient_groups")
    require(len(groups)==12 and len(terms)==12*8*7 and len(z)==12*8*49, "missing VJP")
    require(not z.duplicated(["model","group","block","i","j"]).any(), "duplicate VJP")
    t = terms.groupby(["model","block","term"])
    stats = t.agg(weight=("weight","first"), enabled=("enabled","sum"), zero=("zero","sum"),
                  loss_share=("contribution","mean"), norm=("norm","median"),
                  weighted_norm=("weighted_norm","median"), alignment=("alignment","median"))
    stats.to_csv(dest/"vjp.csv",float_format="%.9g")
    means = z.groupby(["model","block","i","j"]).cosine.agg(["count","mean","median"])
    means.to_csv(dest/"cosines.csv",float_format="%.9g")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.65), layout="constrained")
    for model, ax in zip(["init","R2B","R2C"],axes):
        m = means.loc[(model,"all"),"median"].unstack().reindex(index=TERMS, columns=TERMS).to_numpy()
        ax.imshow(m, cmap="RdBu", vmin=-1., vmax=1.)
        ax.set_xticks(range(7), TERMS, rotation=45, ha="right")
        ax.set_yticks(range(7), TERMS)
        ax.set_title("Старт" if model=="init" else model)
        for (i,j), v in np.ndenumerate(m):
            ax.text(j, i, "—" if np.isnan(v) else f"{v:.2f}", ha="center", va="center",
                    fontsize=8, color="white" if abs(v)>.62 else "#152b45")
    fig.suptitle("TRAIN   ·   Медиана косинуса градиентов C1 на группах с ненулевой парой", fontsize=13)
    write(fig,dest/"cosines.png")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "dest", "state"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    summarize(args.out, args.dest, args.state)
