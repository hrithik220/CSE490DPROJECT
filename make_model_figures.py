"""CSE490D -- The Predictability Trap: poster figures that depend on the models.

These figures are produced after ml_implementation.py and simulation.py have
written their outputs.

Usage:
    python make_model_figures.py
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import ACCENT, FIG_DIR, GREY, INK, LINE, OUTPUT_DIR, SECOND, SOFT
from eda_analysis import fig_model_comparison, fig_predictability_vs_turnover, fig_simulation

plt.rcParams.update(
    {
        "font.family": "cmr10",
        "font.size": 20,
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "text.color": INK,
        "axes.labelcolor": INK,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    }
)


def main() -> None:
    # ---- Figure 3: predictability vs turnover -------------------------
    scores = pd.read_parquet(OUTPUT_DIR / "passes_with_predictability.parquet")
    rates, counts = fig_predictability_vs_turnover(scores)
    print("Figure 3 (predictability vs turnover):")
    print(rates.to_string())

    # ---- Figure 6: team-level predictability ---------------------------
    team = (
        scores.groupby("team")
        .agg(
            predictability=("predictability_score", "mean"),
            turnover_rate=("turnover", "mean"),
            n=("turnover", "size"),
        )
        .reset_index()
        .query("n >= 300")
        .sort_values("predictability", ascending=False)
    )
    from eda_analysis import fig_team_predictability

    fig_team_predictability(team)
    team.to_csv(OUTPUT_DIR / "team_predictability.csv", index=False)
    print(f"\nFigure 6: {len(team)} teams")

    # ---- Figure 7: model comparison ------------------------------------
    res = pd.read_csv(OUTPUT_DIR / "experimental_results.csv")
    b = res[res["task"] == "B_turnover"].copy()
    base_auc = float(b[b["model"] == "Most-frequent class"]["roc_auc"].iloc[0])
    b["roc_auc_baseline"] = base_auc
    b = b[b["model"] != "Most-frequent class"].copy()
    b.loc[b["model"] == "Random forest", "model"] = "Proposed: Random forest"
    b.loc[b["model"] == "Logistic regression", "model"] = "Logistic regression"
    fig_model_comparison(b)
    print("\nFigure 7 (model comparison):")
    print(b[["model", "roc_auc", "f1", "precision", "recall"]].to_string(index=False))

    # ---- Figure 8: simulation ------------------------------------------
    sim = pd.read_csv(OUTPUT_DIR / "simulation_results.csv")
    fig_simulation(sim)
    print("\nFigure 8 (simulation):")
    print(sim[["scenario", "turnover_rate_pct", "ci_low_pct", "ci_high_pct"]].to_string(index=False))

    # ---- Feature importance figure -------------------------------------
    imp = pd.read_csv(OUTPUT_DIR / "feature_importance.csv")
    top = imp.head(12).iloc[::-1]
    fig = plt.figure(figsize=(10.8, 4.8))
    ax = fig.add_axes([0.28, 0.13, 0.68, 0.72])
    colors = [ACCENT if i == len(top) - 1 else GREY for i in range(len(top))]
    ax.barh(range(len(top)), top["importance"], color=colors, height=0.66, zorder=2)
    for i, (v, e) in enumerate(zip(top["importance"], top["std"])):
        ax.text(v + 0.0004, i, f"{v:.4f}", va="center", fontsize=16)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top["feature"], fontsize=17)
    ax.set_xlabel("Permutation importance (drop in ROC-AUC when the feature is shuffled)")
    ax.grid(axis="x", color=LINE, lw=0.9, alpha=0.7, zorder=0)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(LINE)
    ax.tick_params(length=0, pad=6, colors=SOFT)
    ax.set_title(
        "Which features drive turnover prediction (Random forest)",
        loc="left", fontsize=22, pad=8, x=-0.40,
    )
    fig.savefig(FIG_DIR / "fig9_feature_importance.pdf")
    plt.close(fig)
    print("\nFigure 9 (feature importance):")
    print(imp.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
