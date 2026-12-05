"""Turn the raw benchmark output into tables and figures.

    python scripts/analyze.py

Reads results/tuning.csv, results/test_runs.csv, results/per_user/*.npz and
results/diversity_*.csv. Writes results/summary.md and results/figures/*.png.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recengine.data import leave_one_out, load_ml1m  # noqa: E402

R = Path("results")
FIG = R / "figures"
ORDER = ["Pop", "ItemKNN", "BPR-MF", "iALS", "NeuMF", "EASE", "Markov", "SASRec"]

plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False})


def best_params(tuning: pd.DataFrame, model: str) -> dict:
    df = tuning[tuning.model == model]
    row = df.loc[df["NDCG@10"].idxmax()]
    p = json.loads(row.params)
    if not pd.isna(row.epoch):
        p["epochs"] = int(row.epoch)
    return p


def final_runs(tuning, runs):
    """Test rows that belong to the tuned config of each model (all seeds)."""
    keep = []
    for model in runs.model.unique():
        bp = best_params(tuning, model)
        for _, r in runs[runs.model == model].iterrows():
            p = json.loads(r.params)
            p.pop("seed", None)
            if p == bp:
                keep.append(r)
    return pd.DataFrame(keep)


def fmt(mean, std, n):
    return f"{mean:.4f}" if n == 1 else f"{mean:.4f} ± {std:.4f}"


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    tuning = pd.read_csv(R / "tuning.csv")
    runs = final_runs(tuning, pd.read_csv(R / "test_runs.csv"))
    models = [m for m in ORDER if m in set(runs.model)]

    cols = ["HR@10", "NDCG@10", "MRR", "sampled_HR@10", "sampled_NDCG@10",
            "Coverage@10", "Novelty@10", "ILD@10", "fit_seconds"]
    g = runs.groupby("model")[cols]
    mean, std, n = g.mean(), g.std().fillna(0), g.size()
    mean.loc[models].to_csv(R / "summary.csv")

    header = ["Model", "HR@10", "NDCG@10", "MRR", "sampled HR@10", "sampled NDCG@10",
              "Coverage@10", "Novelty@10", "ILD@10", "fit (s)", "seeds"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for m in sorted(models, key=lambda m: mean.loc[m, "NDCG@10"]):
        c = [fmt(mean.loc[m, k], std.loc[m, k], n[m]) for k in cols[:5]]
        c += [f"{mean.loc[m, k]:.3f}" for k in cols[5:8]]
        c += [f"{mean.loc[m, 'fit_seconds']:.0f}", str(n[m])]
        lines.append(f"| {m} | " + " | ".join(c) + " |")

    # --- significance: paired Wilcoxon on per-user NDCG@10, seed 0 ---------------
    per_user = {m: np.load(R / "per_user" / f"{m}_seed0.npz") for m in models}
    best = max(models, key=lambda m: mean.loc[m, "NDCG@10"])
    seq_models = {"Markov", "SASRec"}
    nonseq = [m for m in models if m not in seq_models]
    best_ns = max(nonseq, key=lambda m: mean.loc[m, "NDCG@10"])
    refs = [best] + ([best_ns] if best_ns != best else [])
    sig = ["", "Paired Wilcoxon signed-rank tests on per-user NDCG@10 (seed 0, "
           f"{len(per_user[best]['NDCG@10'])} users). Diff = reference minus model.", ""]
    head = "| Model | " + " | ".join(f"diff vs {r} | p" for r in refs) + " |"
    sig += [head, "|---|" + "---|---|" * len(refs)]
    for m in models:
        cells = []
        for ref in refs:
            if m == ref:
                cells += ["-", "-"]
                continue
            a, b = per_user[ref]["NDCG@10"], per_user[m]["NDCG@10"]
            p = stats.wilcoxon(a, b, zero_method="zsplit").pvalue
            cells += [f"{np.mean(a - b):+.4f}", f"{p:.1g}"]
        sig.append(f"| {m} | " + " | ".join(cells) + " |")

    # --- full vs sampled ranking ---------------------------------------------
    protocols = {"full ranking": "NDCG@10", "1000 candidates": "sampled1000_NDCG@10",
                 "500 candidates": "sampled500_NDCG@10", "100 candidates": "sampled_NDCG@10"}
    by_model = runs.groupby("model")
    rank_tab = pd.DataFrame({name: by_model[col].mean().loc[models].rank(ascending=False).astype(int)
                             for name, col in protocols.items()})
    taus = ["", "Kendall tau between the model ranking under full evaluation and under sampling:", ""]
    for name, col in protocols.items():
        if name == "full ranking":
            continue
        vals = runs.groupby("model")[col].mean().loc[models]
        tau = stats.kendalltau(mean.loc[models, "NDCG@10"], vals).statistic
        taus.append(f"- {name}: tau = {tau:.2f}")

    hr_tab = pd.DataFrame({
        "HR@10 (full)": mean.loc[models, "HR@10"],
        "HR@10 (1000 cand.)": runs.groupby("model")["sampled1000_HR@10"].mean().loc[models],
        "HR@10 (500 cand.)": runs.groupby("model")["sampled500_HR@10"].mean().loc[models],
        "HR@10 (100 cand.)": mean.loc[models, "sampled_HR@10"],
    })

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    x = np.arange(4)
    labels = ["100", "500", "1000", "all (3706)"]
    for m in models:
        y = [runs[runs.model == m][c].mean() for c in
             ["sampled_HR@10", "sampled500_HR@10", "sampled1000_HR@10", "HR@10"]]
        axes[0].plot(x, y, marker="o", label=m)
        r = [rank_tab.loc[m, k] for k in
             ["100 candidates", "500 candidates", "1000 candidates", "full ranking"]]
        axes[1].plot(x, r, marker="o", label=m)
    axes[0].set(xticks=x, xticklabels=labels, xlabel="candidates ranked per user", ylabel="HR@10",
                title="HR@10 shrinks as the candidate set grows")
    axes[1].set(xticks=x, xticklabels=labels, xlabel="candidates ranked per user",
                ylabel="rank by NDCG@10 (1 = best)", title="Model ranking per protocol")
    axes[1].invert_yaxis()
    axes[1].legend(fontsize=7, loc="center left", bbox_to_anchor=(1, 0.5))
    fig.tight_layout()
    fig.savefig(FIG / "sampled_vs_full.png")
    plt.close(fig)

    # --- accuracy by user activity ------------------------------------------
    ratings, _ = load_ml1m("data/ml-1m")
    split = leave_one_out(ratings)
    hist = np.asarray(split.matrix(include_valid=True).sum(1)).ravel()
    edges = [0, 50, 100, 200, 400, np.inf]
    names = ["<50", "50-99", "100-199", "200-399", "400+"]
    bucket = np.digitize(hist, edges[1:-1])
    act = pd.DataFrame({m: [per_user[m]["NDCG@10"][bucket == b].mean() for b in range(5)]
                        for m in models}, index=names)
    act["users"] = [int((bucket == b).sum()) for b in range(5)]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for m in models:
        ax.plot(names, act[m], marker="o", label=m)
    ax.set(xlabel="interactions in the user's history", ylabel="NDCG@10 (test)",
           title="Accuracy by user activity")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "by_activity.png")
    plt.close(fig)

    # --- learning curves of the neural models -------------------------------
    neural = [m for m in ["BPR-MF", "NeuMF", "SASRec"] if m in set(tuning.model)]
    if neural:
        fig, axes = plt.subplots(1, len(neural), figsize=(3.2 * len(neural), 3))
        axes = np.atleast_1d(axes)
        for ax, m in zip(axes, neural):
            for params, df in tuning[tuning.model == m].groupby("params"):
                p = json.loads(params)
                lab = ", ".join(f"{k}={v}" for k, v in p.items()
                                if k in ("factors", "reg", "gmf_dim", "d", "dropout"))
                ax.plot(df.epoch, df["NDCG@10"], marker=".", label=lab)
            ax.set(title=m, xlabel="epoch", ylabel="val NDCG@10")
            ax.legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(FIG / "learning_curves.png")
        plt.close(fig)

    # --- diversity ------------------------------------------------------------
    div_lines = []
    for f in sorted(R.glob("diversity_*.csv")):
        d = pd.read_csv(f)
        m = d.model.iloc[0]
        fig, ax = plt.subplots(figsize=(4.6, 3.4))
        ax.plot(d["ILD@10"], d["NDCG@10"], marker="o")
        for _, r in d.iterrows():
            ax.annotate(f"{r['lambda']:g}", (r["ILD@10"], r["NDCG@10"]), fontsize=7,
                        xytext=(3, 3), textcoords="offset points")
        ax.set(xlabel="intra-list diversity (genres)", ylabel="NDCG@10",
               title=f"MMR on {m}: accuracy vs diversity (labels = lambda)")
        fig.tight_layout()
        fig.savefig(FIG / f"diversity_{m}.png")
        plt.close(fig)
        div_lines += ["", f"MMR re-ranking on {m}:", "",
                      d.round(4).to_markdown(index=False)]

    out = ["# Results (generated by scripts/analyze.py)", "",
           "Test split, models retrained on train+valid with the tuned config.", "", *lines,
           *sig, *taus, "", "HR@10 under each protocol:", "", hr_tab.round(4).to_markdown(),
           "", "Rank of each model under each protocol:", "", rank_tab.to_markdown(),
           "", "NDCG@10 by user activity (seed 0):", "", act.round(4).to_markdown(),
           *div_lines, ""]
    (R / "summary.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
