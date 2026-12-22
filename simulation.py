"""CSE490D -- The Predictability Trap: Monte-Carlo simulation.

Objective
---------
Explore how different levels of passing predictability could affect turnover
vulnerability under explicitly stated assumptions.  The simulation is a
*scenario analysis*, not a measurement: every number it produces is labelled
as simulated and is never presented as an observed match result.

Model
-----
A possession is modelled as a sequence of passes.  At each pass the ball
either

  * is retained (probability ``1 - turnover_prob``), or
  * is turned over (probability ``turnover_prob``).

``turnover_prob`` is a function of the predictability of the pass:

    turnover_prob = p_base * (1 + k * (predictability - p_ref) / p_ref)

where
    p_base      calibrated turnover probability at the reference predictability,
    p_ref       the mean predictability of real data,
    k           the sensitivity of risk to predictability.

The *empirical* value of ``k`` is taken from the observed association in the
real data (ml_implementation.py, Task C).  In this dataset that association
is slightly negative, so the calibrated simulation explores a *negative*
sensitivity, and a positive sensitivity is explored only as a clearly labelled
counterfactual scenario.  This avoids hard-coding the hypothesis we set out
to test.

Scenarios
---------
A. Low predictability        (score at the 10th percentile of real data)
B. Moderate predictability   (score at the 50th percentile of real data)
C. High predictability       (score at the 90th percentile of real data)
D. Adaptive passing           (predictability falls when risk rises)

Usage:
    python simulation.py
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import ACCENT, FIG_DIR, OUTPUT_DIR, SEED

RNG = np.random.default_rng(SEED)
N_RUNS = 10_000
MAX_PASSES = 12  # average possession length of the real data is close to this


def load_parameters() -> dict:
    """Read the calibrated parameters from the real-data outputs."""
    summary = json.loads((OUTPUT_DIR / "relationship_summary.json").read_text(encoding="utf-8"))
    scores = pd.read_parquet(OUTPUT_DIR / "passes_with_predictability.parquet")

    q10 = float(scores["predictability_score"].quantile(0.10))
    q50 = float(scores["predictability_score"].quantile(0.50))
    q90 = float(scores["predictability_score"].quantile(0.90))
    p_ref = q50
    base_rate = float(scores["turnover"].mean())

    # Empirical sensitivity: change in turnover probability per unit of
    # relative change in predictability, estimated from the observed
    # High-minus-Low difference in turnover rate.
    high_minus_low = summary["high_minus_low_turnover_pp"] / 100.0
    high_mean = summary["group_stats"][2]["mean_predictability"]
    low_mean = summary["group_stats"][0]["mean_predictability"]
    rel_gap = (high_mean - low_mean) / p_ref
    k_empirical = high_minus_low / rel_gap if rel_gap != 0 else 0.0

    return {
        "p_base": base_rate,
        "p_ref": p_ref,
        "k_empirical": float(k_empirical),
        "q10": q10,
        "q50": q50,
        "q90": q90,
        "mean_high_minus_low_pp": high_minus_low * 100,
        "n_calibration_passes": int(len(scores)),
    }


def simulate_possession(predictability: float, k: float, p_base: float, p_ref: float,
                        rng: np.random.Generator) -> bool:
    """Play one possession; return True if the possession was lost."""
    for _ in range(MAX_PASSES):
        # Risk grows with predictability relative to the reference level.
        prob = p_base * (1.0 + k * (predictability - p_ref) / p_ref)
        prob = float(np.clip(prob, 0.0, 1.0))
        if rng.random() < prob:
            return True
    return False


def simulate_vectorised(predictability: float, k: float, params: dict,
                        adaptive: bool = False, seed: int = SEED) -> dict:
    """Vectorised Monte-Carlo over ``N_RUNS`` independent possessions.

    Each possession is a chain of at most ``MAX_PASSES`` passes.  At every
    pass the ball is retained with probability ``1 - prob`` and turned over
    with probability ``prob``.  A possession ends at the first turnover or
    after ``MAX_PASSES`` passes.
    """
    rng = np.random.default_rng(seed)
    alive = np.ones(N_RUNS, dtype=bool)
    turnovers = np.zeros(N_RUNS, dtype=bool)
    passes = np.zeros(N_RUNS, dtype=int)
    p = np.full(N_RUNS, float(predictability))

    for _step in range(MAX_PASSES):
        if adaptive:
            risk = params["p_base"] * (1.0 + k * (p - params["p_ref"]) / params["p_ref"])
            p = np.maximum(
                0.02,
                p * (1.0 - 0.35 * np.maximum(0.0, risk - params["p_base"]) / params["p_base"]),
            )
        prob = np.clip(
            params["p_base"] * (1.0 + k * (p - params["p_ref"]) / params["p_ref"]),
            0.0, 1.0,
        )
        draw = rng.random(N_RUNS)
        lost = alive & (draw < prob)
        turnovers |= lost
        alive &= ~lost
        passes += alive | lost
        if not alive.any():
            break

    rate = 100.0 * turnovers.sum() / passes.sum()
    return {
        "turnover_rate_pct": float(rate),
        "mean_passes_per_possession": float(passes.sum() / N_RUNS),
    }


def run_scenario(name: str, predictability: float, k: float, params: dict,
                 adaptive: bool = False, seed: int = SEED) -> dict:
    """Run ``N_RUNS`` simulated possessions for one scenario."""
    out = simulate_vectorised(predictability, k, params, adaptive, seed)
    return {
        "scenario": name,
        "predictability": round(predictability, 4),
        "k": round(k, 4),
        "turnover_rate_pct": round(out["turnover_rate_pct"], 4),
        "n_possessions": N_RUNS,
        "mean_passes_per_possession": round(out["mean_passes_per_possession"], 3),
    }


def bootstrap_ci(name: str, predictability: float, k: float, params: dict,
                 n_boot: int = 300, adaptive: bool = False) -> tuple[float, float]:
    """Bootstrap the simulated turnover rate by re-running with fresh seeds."""
    rates = [
        simulate_vectorised(predictability, k, params, adaptive, seed=SEED + 1000 + i)[
            "turnover_rate_pct"
        ]
        for i in range(n_boot)
    ]
    lo, hi = np.percentile(rates, [2.5, 97.5])
    return float(lo), float(hi)


def main() -> None:
    params = load_parameters()
    print("Calibrated parameters:")
    print(json.dumps(params, indent=2))

    k_emp = params["k_empirical"]
    k_cf = abs(k_emp)  # counterfactual: same magnitude, positive direction

    scenarios = [
        ("A. Low predictability", params["q10"], k_emp, False),
        ("B. Moderate predictability", params["q50"], k_emp, False),
        ("C. High predictability", params["q90"], k_emp, False),
        ("D. Adaptive passing", params["q90"], k_emp, True),
    ]
    rows = []
    for name, pred, k, adaptive in scenarios:
        res = run_scenario(name, pred, k, params, adaptive)
        lo, hi = bootstrap_ci(name, pred, k, params, adaptive=adaptive)
        res["ci_low_pct"] = round(lo, 4)
        res["ci_high_pct"] = round(hi, 4)
        rows.append(res)
        print(f"{name}: {res['turnover_rate_pct']:.3f}% "
              f"[{lo:.3f}, {hi:.3f}]  mean passes/possession={res['mean_passes_per_possession']}")

    sim = pd.DataFrame(rows)
    sim.to_csv(OUTPUT_DIR / "simulation_results.csv", index=False)

    # Counterfactual: the same magnitude of sensitivity but in the direction
    # our original hypothesis H1 predicted.  Clearly labelled as hypothetical.
    cf_rows = []
    for name, pred in [
        ("A. Low predictability", params["q10"]),
        ("B. Moderate predictability", params["q50"]),
        ("C. High predictability", params["q90"]),
    ]:
        res = run_scenario(name + " (H1 counterfactual)", pred, k_cf, params)
        res["ci_low_pct"] = np.nan
        res["ci_high_pct"] = np.nan
        cf_rows.append(res)
    cf = pd.DataFrame(cf_rows)
    cf.to_csv(OUTPUT_DIR / "simulation_counterfactual.csv", index=False)
    print("\nCounterfactual (H1 direction, hypothetical):")
    print(cf[["scenario", "turnover_rate_pct"]].to_string(index=False))

    # ---- figure ----------------------------------------------------------
    fig = plt.figure(figsize=(10.8, 4.5))
    ax = fig.add_axes([0.10, 0.24, 0.50, 0.60])
    names = sim["scenario"].tolist()
    means = sim["turnover_rate_pct"].to_numpy()
    lo = sim["ci_low_pct"].to_numpy()
    hi = sim["ci_high_pct"].to_numpy()
    colors = ["#A4A4A8", ACCENT, "#C2500C", "#3F7D3F"]
    ax.bar(range(len(names)), means, width=0.55, color=colors, zorder=2)
    ax.errorbar(
        range(len(names)), means,
        yerr=[np.maximum(means - lo, 0), np.maximum(hi - means, 0)],
        fmt="none", ecolor="#18181C", elinewidth=2, capsize=7, zorder=3,
    )
    for i, (m, h) in enumerate(zip(means, hi)):
        ax.text(i, h + 0.02, f"{m:.2f}%", ha="center", va="bottom", fontsize=20)
    ax.set_xticks(range(len(names)), [n.split(". ")[1] for n in names])
    ax.set_ylabel("Simulated turnover rate (%)")
    ax.grid(axis="y", color="#C8C8CC", lw=0.9, alpha=0.7, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#C8C8CC")

    ax2 = fig.add_axes([0.68, 0.24, 0.29, 0.60])
    ax2.plot(
        [params["q10"], params["q50"], params["q90"]],
        cf["turnover_rate_pct"].to_numpy()[:3],
        color="#C2500C", lw=2.6, marker="o", ms=8, ls="--",
        label="H1 counterfactual",
    )
    ax2.plot(
        [params["q10"], params["q50"], params["q90"]],
        [sim["turnover_rate_pct"].iloc[0], sim["turnover_rate_pct"].iloc[1],
         sim["turnover_rate_pct"].iloc[2]],
        color=ACCENT, lw=2.6, marker="o", ms=8, label="Calibrated (observed)",
    )
    ax2.set_xlabel("Predictability score")
    ax2.set_ylabel("Simulated turnover (%)")
    ax2.set_xticks([params["q10"], params["q50"], params["q90"]])
    ax2.set_xticklabels(["low", "medium", "high"], fontsize=17)
    ax2.grid(color="#C8C8CC", lw=0.9, alpha=0.7)
    for side in ("top", "right"):
        ax2.spines[side].set_visible(False)
    ax2.legend(frameon=False, fontsize=16, loc="upper left")
    fig.savefig(FIG_DIR / "fig8_simulation.pdf")
    plt.close(fig)
    print("\nSaved Figures/fig8_simulation.pdf")


if __name__ == "__main__":
    main()
