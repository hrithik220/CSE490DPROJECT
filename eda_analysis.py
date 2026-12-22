"""CSE490D -- The Predictability Trap: exploratory data analysis.

Produces every figure and table that appears on the poster.  All numbers are
computed from the real StatsBomb event data, never simulated.

Usage:
    python eda_analysis.py
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Arc, Rectangle

from config import (
    ACCENT,
    FIG_DIR,
    FIGURE_WIDTH,
    GREY,
    INK,
    LINE,
    OUTPUT_DIR,
    PITCH_LENGTH,
    PITCH_WIDTH,
    SECOND,
    SOFT,
    TABLE_DIR,
    zone_centre,
)

plt.rcParams.update(
    {
        "font.family": "cmr10",
        "font.size": 20,
        "axes.unicode_minus": False,
        "axes.formatter.use_mathtext": True,
        "pdf.fonttype": 42,
        "text.color": INK,
        "axes.labelcolor": INK,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    }
)

PITCH_L, PITCH_W = PITCH_LENGTH, PITCH_WIDTH


def load() -> pd.DataFrame:
    path = OUTPUT_DIR / "passes_featured.parquet"
    if not path.exists():
        raise FileNotFoundError(
            "Run feature_engineering.py first to build outputs/passes_featured.parquet"
        )
    return pd.read_parquet(path)


def _clean_axes(ax, keep=("left", "bottom")):
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(side in keep)
    for side in keep:
        ax.spines[side].set_color(LINE)
        ax.spines[side].set_linewidth(1.3)
    ax.tick_params(length=0, pad=6, colors=SOFT)


# ---------------------------------------------------------------------------
# Figure 1 -- where passes happen on the pitch
# ---------------------------------------------------------------------------
def draw_pitch(ax, lw: float = 2.0) -> None:
    """Draw a StatsBomb pitch (120 x 80) with the goal to the right."""
    style = dict(fill=False, ec=GREY, lw=lw)
    ax.add_patch(Rectangle((0, 0), PITCH_L, PITCH_W, **style))
    ax.add_patch(Rectangle((0, 0), 16.5, 40.3, **style))
    ax.add_patch(Rectangle((0, 0), 5.5, 18.3, **style))
    ax.add_patch(Rectangle((103.5, 0), 16.5, 40.3, **style))
    ax.add_patch(Rectangle((114.5, 0), 5.5, 18.3, **style))
    ax.add_patch(Arc((60, 0), 24, 24, theta1=0, theta2=360, ec=GREY, lw=lw))
    ax.add_patch(Arc((60, PITCH_W), 24, 24, theta1=0, theta2=360, ec=GREY, lw=lw))
    ax.add_patch(Rectangle((0, 34.75), 5.5, 10.5, **style))
    ax.add_patch(Rectangle((114.5, 34.75), 5.5, 10.5, **style))
    ax.plot([60, 60], [0, PITCH_W], color=GREY, lw=lw)


def fig_pass_distribution(df: pd.DataFrame) -> None:
    """Fig 1: density of pass origins on the pitch."""
    fig = plt.figure(figsize=(FIGURE_WIDTH, 5.6))
    ax = fig.add_axes([0.02, 0.11, 0.96, 0.79])
    draw_pitch(ax)

    hist, xe, ye = np.histogram2d(
        df["x1"].to_numpy(),
        df["y1"].to_numpy(),
        bins=[24, 16],
        range=[[0, PITCH_L], [0, PITCH_W]],
    )
    hist = hist.T[::-1, :]  # y axis upwards
    im = ax.imshow(
        hist,
        extent=[0, PITCH_L, 0, PITCH_W],
        origin="upper",
        cmap="Blues",
        alpha=0.85,
        aspect="equal",
        zorder=1,
    )

    ax.annotate(
        "",
        xy=(116, 40),
        xytext=(104, 40),
        arrowprops=dict(arrowstyle="-|>", color=SECOND, lw=4),
    )
    ax.text(100, 47, "attacking\ndirection", color=SECOND, fontsize=19, ha="center")
    ax.set_xlim(-1, PITCH_L + 1)
    ax.set_ylim(-1, PITCH_W + 1)
    ax.axis("off")
    ax.set_title(
        "Where passes are played (attack to the right)",
        loc="left",
        fontsize=23,
        pad=6,
        x=-0.01,
    )
    cax = fig.add_axes([0.02, 0.02, 0.28, 0.018])
    cbar = fig.colorbar(im, cax=cax, orientation="horizontal")
    cbar.set_label("passes per cell (darker = more)", fontsize=17, color=SOFT)
    cbar.ax.tick_params(length=0, labelsize=15, colors=SOFT)
    cbar.outline.set_visible(False)
    fig.savefig(FIG_DIR / "fig1_pass_distribution.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2 -- pitch passing network
# ---------------------------------------------------------------------------
def fig_pitch_network(df: pd.DataFrame, match_id: int | None = None) -> None:
    """Fig 2: the 5 x 10 pitch passing network of one team in one match.

    Only the strongest routes are drawn so that the structure stays readable
    from a viewing distance.
    """
    if match_id is None:
        sub = df[df["team"] == df["team"].mode().iloc[0]]
        match_id = sub["match_id"].mode().iloc[0]
        sub = sub[sub["match_id"] == match_id]
    else:
        sub = df[df["match_id"] == match_id]
    team = sub["team"].mode().iloc[0]
    sub = sub[sub["team"] == team]

    mat = np.zeros((50, 50))
    for z, t in zip(sub["pass_zone"].dropna(), sub["target_zone"].dropna()):
        mat[int(z), int(t)] += 1

    # This figure is drawn on a wider canvas than the others so that its
    # single-line title fits without running past the right-hand edge.
    # Scaling it down on the poster keeps the text legible because the
    # figure is vector artwork.
    fig = plt.figure(figsize=(13.6, 5.6))
    ax = fig.add_axes([0.02, 0.11, 0.96, 0.79])
    draw_pitch(ax)

    vmax = mat.max() if mat.max() > 0 else 1
    # Keep only the strongest routes (top 12 % of the link weights).
    threshold = np.quantile(mat[mat > 0], 0.88) if (mat > 0).any() else 0
    for i in range(50):
        for j in range(50):
            if mat[i, j] < threshold or mat[i, j] <= 0:
                continue
            x1, y1 = zone_centre(i)
            x2, y2 = zone_centre(j)
            w = 0.6 + 3.2 * (mat[i, j] / vmax)
            alpha = 0.30 + 0.60 * (mat[i, j] / vmax)
            ax.annotate(
                "",
                xy=(x2, y2),
                xytext=(x1, y1),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color=ACCENT,
                    lw=w,
                    alpha=alpha,
                    shrinkA=10,
                    shrinkB=10,
                ),
                zorder=2,
            )
    out = mat.sum(axis=1)
    for z in range(50):
        x, y = zone_centre(z)
        size = 10 + 110 * (out[z] / vmax if vmax > 0 else 0)
        ax.scatter([x], [y], s=size, color=SECOND, ec="white", lw=1.8, zorder=4)

    ax.set_xlim(-1, PITCH_L + 1)
    ax.set_ylim(-1, PITCH_W + 1)
    ax.axis("off")
    # The title is kept on a single line, but the figure canvas is wide
    # enough (see FIGURE_WIDTH) for the whole line to fit without running
    # past the right-hand edge when the figure is scaled for a poster.
    ax.set_title(
        f"Pitch passing network: {team}, match {match_id} "
        f"(node size = passes from zone; strongest 12% of routes shown)",
        loc="left",
        fontsize=21,
        pad=6,
        x=-0.01,
    )
    fig.savefig(FIG_DIR / "fig2_pitch_network.pdf")
    plt.close(fig)
    return team, match_id


# ---------------------------------------------------------------------------
# Figure 3 -- predictability distribution and turnover rate by predictability
# ---------------------------------------------------------------------------
def fig_predictability_vs_turnover(scores: pd.DataFrame) -> None:
    """Fig 3: the core figure of the poster."""
    fig = plt.figure(figsize=(FIGURE_WIDTH, 4.9))
    ax = fig.add_axes([0.085, 0.20, 0.52, 0.66])

    q = scores["predictability_score"].quantile([1 / 3, 2 / 3]).to_numpy()
    lab = ["Low", "Medium", "High"]
    grp = pd.cut(
        scores["predictability_score"],
        bins=[-np.inf, q[0], q[1], np.inf],
        labels=lab,
    )
    rates = scores.groupby(grp, observed=True)["turnover"].mean() * 100
    counts = scores.groupby(grp, observed=True).size()

    bars = ax.bar(
        range(3),
        rates.to_numpy(),
        width=0.5,
        color=[GREY, ACCENT, SECOND],
        zorder=2,
    )
    for i, (r, c) in enumerate(zip(rates.to_numpy(), counts.to_numpy())):
        ax.text(i, r + 0.35, f"{r:.2f}%", ha="center", va="bottom", fontsize=21)
        ax.text(i, 0.35, f"n={c:,}", ha="center", va="bottom", fontsize=17, color="white")
    ax.set_xticks(range(3), [f"{l}\npredictability" for l in lab])
    ax.set_ylabel("Turnover rate after the pass (%)")
    ax.set_ylim(0, max(rates.to_numpy()) * 1.30)
    ax.grid(axis="y", color=LINE, lw=0.9, alpha=0.7, zorder=0)
    _clean_axes(ax, keep=("bottom",))

    # Right panel: the score distribution
    ax2 = fig.add_axes([0.70, 0.20, 0.27, 0.66])
    ax2.hist(
        scores["predictability_score"],
        bins=45,
        color=ACCENT,
        alpha=0.85,
        zorder=2,
    )
    ymax = ax2.get_ylim()[1]
    for xq, name in zip(q, lab):
        ax2.axvline(xq, color=SECOND, lw=2.5, ls="--")
        ax2.text(
            xq, ymax * (0.97 if name == "Low" else 0.82 if name == "Medium" else 0.67),
            name, color=SECOND, fontsize=17, ha="center", va="top",
        )
    ax2.set_ylim(0, ymax * 1.05)
    ax2.set_xlabel("Predictability score")
    ax2.set_ylabel("Passes")
    ax2.grid(axis="y", color=LINE, lw=0.9, alpha=0.7, zorder=0)
    _clean_axes(ax2, keep=("bottom",))

    fig.savefig(FIG_DIR / "fig3_predictability_turnover.pdf")
    plt.close(fig)
    return rates, counts


# ---------------------------------------------------------------------------
# Figure 4 -- turnover rate by pitch zone
# ---------------------------------------------------------------------------
def fig_turnover_by_zone(df: pd.DataFrame) -> None:
    """Fig 4: where on the pitch are passes most dangerous."""
    z = df.groupby("pass_zone")["turnover"].agg(["mean", "size"])
    z = z[z["size"] >= 200]
    zones = z.index.to_numpy()
    rates = z["mean"].to_numpy() * 100
    counts = z["size"].to_numpy()

    fig = plt.figure(figsize=(FIGURE_WIDTH, 4.3))
    ax = fig.add_axes([0.085, 0.24, 0.895, 0.60])
    ax.bar(range(len(zones)), rates, width=0.72, color=ACCENT, zorder=2)
    # The value labels are rotated so that they cannot collide with each
    # other or with the zone index on the axis below.
    for i, (r, c) in enumerate(zip(rates, counts)):
        ax.text(i, r + 0.18, f"{r:.1f}", ha="center", va="bottom",
                fontsize=15, color=SOFT, rotation=90)
    ax.set_xticks(range(len(zones)))
    ax.set_xticklabels([str(v) for v in zones], fontsize=15)
    ax.set_xlabel("Pitch zone (row-column index of the 5 x 10 grid, attack to the right)")
    ax.set_ylabel("Turnover rate (%)")
    ax.grid(axis="y", color=LINE, lw=0.9, alpha=0.7, zorder=0)
    _clean_axes(ax, keep=("bottom",))
    fig.savefig(FIG_DIR / "fig4_turnover_by_zone.pdf")
    plt.close(fig)
    return z


# ---------------------------------------------------------------------------
# Figure 5 -- feature correlation heat map
# ---------------------------------------------------------------------------
def fig_correlation(df: pd.DataFrame, cols: list[str]) -> None:
    """Fig 5: correlation between the features and the turnover label."""
    corr = df[cols + ["turnover"]].corr(numeric_only=True)["turnover"].drop("turnover")
    corr = corr.sort_values(key=np.abs, ascending=False)

    fig = plt.figure(figsize=(FIGURE_WIDTH, 4.6))
    ax = fig.add_axes([0.30, 0.13, 0.66, 0.70])
    vals = corr.to_numpy()
    im = ax.imshow(
        vals.reshape(-1, 1),
        cmap="RdBu_r",
        vmin=-max(abs(vals)) if len(vals) else 1,
        vmax=max(abs(vals)) if len(vals) else 1,
        aspect="auto",
    )
    ax.set_yticks(range(len(corr)))
    ax.set_yticklabels(corr.index, fontsize=18)
    ax.set_xticks([])
    for i, v in enumerate(vals):
        ax.text(0, i, f"{v:+.3f}", ha="center", va="center", fontsize=17,
                color="white" if abs(v) > 0.08 else INK)
    ax.set_title(
        "Correlation between each feature and the turnover label",
        loc="left",
        fontsize=22,
        pad=8,
        x=-0.62,
    )
    fig.savefig(FIG_DIR / "fig5_feature_correlation.pdf")
    plt.close(fig)
    return corr


# ---------------------------------------------------------------------------
# Figure 6 -- team-level predictability
# ---------------------------------------------------------------------------
def fig_team_predictability(team_df: pd.DataFrame) -> None:
    """Fig 6: predictability and turnover rate per team."""
    team_df = team_df.sort_values("predictability", ascending=False)
    fig = plt.figure(figsize=(FIGURE_WIDTH, 5.4))
    ax = fig.add_axes([0.085, 0.24, 0.895, 0.62])

    x = np.arange(len(team_df))
    ax.bar(x, team_df["predictability"], width=0.62, color=ACCENT, zorder=2,
           label="Mean predictability score")
    ax.set_ylabel("Mean predictability score", color=ACCENT)
    ax.tick_params(axis="y", colors=ACCENT)
    ax.set_xticks(x)
    ax.set_xticklabels(team_df["team"], rotation=45, ha="right", fontsize=15)
    ax.grid(axis="y", color=LINE, lw=0.9, alpha=0.7, zorder=0)
    _clean_axes(ax, keep=("bottom",))

    ax2 = ax.twinx()
    ax2.plot(x, team_df["turnover_rate"] * 100, color=SECOND, lw=2.6, marker="o",
             ms=6, label="Turnover rate", zorder=3)
    ax2.set_ylabel("Turnover rate (%)", color=SECOND)
    ax2.tick_params(axis="y", colors=SECOND)
    for side in ("top", "left"):
        ax2.spines[side].set_visible(False)
    ax2.spines["right"].set_color(LINE)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", frameon=False, fontsize=18,
              labelcolor=INK)
    fig.savefig(FIG_DIR / "fig6_team_predictability.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 7 -- model comparison
# ---------------------------------------------------------------------------
def fig_model_comparison(results: pd.DataFrame) -> None:
    """Fig 7: turnover-prediction model comparison."""
    order = results.sort_values("roc_auc")
    fig = plt.figure(figsize=(FIGURE_WIDTH, 4.3))
    ax = fig.add_axes([0.085, 0.26, 0.895, 0.58])
    colors = [ACCENT if "Proposed" in m else GREY for m in order["model"]]
    ax.barh(range(len(order)), order["roc_auc"], color=colors, height=0.6, zorder=2)
    for i, (v, b) in enumerate(zip(order["roc_auc"], order["roc_auc_baseline"])):
        ax.text(v + 0.004, i, f"{v:.3f}", va="center", fontsize=19)
        ax.plot([b], [i], marker="D", color=SECOND, ms=7, zorder=3)
    ax.axvline(0.5, color=SOFT, lw=1.6, ls="--", zorder=1)
    ax.text(0.5, len(order) - 0.3, " chance (0.5)", color=SOFT, fontsize=17, va="top")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order["model"], fontsize=19)
    ax.set_xlabel("ROC-AUC on unseen matches (higher is better)")
    ax.set_xlim(0, 1.0)
    ax.grid(axis="x", color=LINE, lw=0.9, alpha=0.7, zorder=0)
    _clean_axes(ax, keep=("left",))
    ax.legend(
        handles=[
            plt.Line2D([], [], marker="D", ls="", color=SECOND, label="Random-guess baseline"),
        ],
        loc="lower right",
        frameon=False,
        fontsize=17,
    )
    fig.savefig(FIG_DIR / "fig7_model_comparison.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 8 -- simulation
# ---------------------------------------------------------------------------
def fig_simulation(sim: pd.DataFrame) -> None:
    """Fig 8: Monte-Carlo turnover rate under different predictability levels."""
    fig = plt.figure(figsize=(FIGURE_WIDTH, 4.5))
    ax = fig.add_axes([0.10, 0.22, 0.86, 0.62])
    names = sim["scenario"].tolist()
    means = sim["turnover_rate_pct"].to_numpy()
    lo = sim["ci_low_pct"].to_numpy()
    hi = sim["ci_high_pct"].to_numpy()
    colors = [GREY, ACCENT, SECOND, "#3F7D3F"]
    ax.bar(range(len(names)), means, width=0.55, color=colors, zorder=2)
    ax.errorbar(
        range(len(names)),
        means,
        yerr=[means - lo, hi - means],
        fmt="none",
        ecolor=INK,
        elinewidth=2,
        capsize=7,
        zorder=3,
    )
    for i, (m, h) in enumerate(zip(means, hi)):
        ax.text(i, h + 0.22, f"{m:.2f}%", ha="center", va="bottom", fontsize=20)
    ax.set_xticks(range(len(names)), names)
    ax.set_ylabel("Simulated turnover rate (%)")
    ax.set_xlabel("Passing predictability scenario (10,000 simulated possessions each)")
    ax.grid(axis="y", color=LINE, lw=0.9, alpha=0.7, zorder=0)
    _clean_axes(ax, keep=("bottom",))
    fig.savefig(FIG_DIR / "fig8_simulation.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def feature_summary_table(df: pd.DataFrame, cols: list[str], labels: list[str]) -> pd.DataFrame:
    rows = []
    for c, lab in zip(cols, labels):
        s = pd.to_numeric(df[c], errors="coerce")
        rows.append(
            {
                "Feature": lab,
                "Mean": round(float(s.mean()), 2),
                "SD": round(float(s.std()), 2),
                "Min": round(float(s.min()), 2),
                "Max": round(float(s.max()), 2),
                "Missing %": round(100 * float(s.isna().mean()), 1),
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(TABLE_DIR / "feature_summary.csv", index=False)
    return out


def main() -> None:
    df = load()
    print("Loaded", df.shape)

    fig_pass_distribution(df)
    print("figure 1 done")

    team, mid = fig_pitch_network(df)
    print("figure 2 done:", team, mid)

    zones = fig_turnover_by_zone(df)
    print("figure 4 done")

    corr_cols = [
        "transition_prob_so_far",
        "same_zone_repeat",
        "pass_distance",
        "progress",
        "possession_pass_number",
        "net_entropy",
        "net_top_route_share",
        "net_clustering",
        "net_density",
        "distance_to_goal",
        "time_since_prev_event",
        "team_zone_share_so_far",
    ]
    corr = fig_correlation(df, corr_cols)
    print("figure 5 done")
    corr.to_csv(TABLE_DIR / "feature_correlation.csv")

    labels = [
        "Transition prob. (zone->zone)",
        "Same-zone repeat count",
        "Pass distance (m)",
        "Forward progress (m)",
        "Pass no. in possession",
        "Network entropy (bits)",
        "Top-route share",
        "Clustering coefficient",
        "Network density",
        "Distance to goal (m)",
        "Time since prev. event (s)",
        "Zone share so far",
    ]
    summ = feature_summary_table(df, corr_cols, labels)
    print(summ.to_string(index=False))

    stats = json.loads((OUTPUT_DIR / "dataset_stats.json").read_text(encoding="utf-8"))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
