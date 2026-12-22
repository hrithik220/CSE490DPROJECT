"""CSE490D -- The Predictability Trap: machine-learning experiments.

Two supervised tasks:

  Task A -- Passing-action prediction.
      Target: the pitch zone the next pass goes to (50 classes).
      Purpose: quantify how predictable a team's passing is.

  Task B -- Turnover-vulnerability prediction.
      Target: will the team lose possession as a direct result of this pass?
      Purpose: test whether predictability carries risk information.

The core contribution is Task C:

  Task C -- Predictability versus turnover vulnerability.
      Out-of-sample predictability scores (from Task A) are attached to every
      pass, and the turnover rate is compared across predictability tertiles,
      with a match-level bootstrap for uncertainty.

All splits are by match, so no pass from a test match ever appears in
training.  Preprocessing is fitted on the training set only.

Usage:
    python ml_implementation.py
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import ACCENT, INK, LINE, OUTPUT_DIR, SEED, SOFT

RNG = np.random.default_rng(SEED)

# ---- Feature definitions -------------------------------------------------
# Every feature below is computed from information available strictly BEFORE
# the pass being described (see feature_engineering.py).

NUMERIC_FEATURES = [
    "pass_distance",
    "progress",
    "lateral_shift",
    "distance_to_goal",
    "possession_pass_number",
    "possession_pass_share",
    "time_since_prev_event",
    "prev_pass_distance",
    "prev_progress",
    "transition_prob_so_far",
    "transition_pair_so_far",
    "same_zone_repeat",
    "team_zone_share_so_far",
    "net_out_degree",
    "net_in_degree",
    "net_density",
    "net_clustering",
    "net_entropy",
    "net_top_route_share",
]

CATEGORICAL_FEATURES = [
    "pass_zone",
    "pass_direction",
    "prev_pass_zone",
    "prev_pass_direction",
    "play_pattern",
    "prev_pass_outcome",
]

TURNOVER_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load() -> pd.DataFrame:
    df = pd.read_parquet(OUTPUT_DIR / "passes_featured.parquet")
    # A pass needs a predecessor to have sequential features.
    df = df[df["possession_pass_number"] > 1].copy()
    return df.reset_index(drop=True)


def build_preprocessor(features: list[str]) -> ColumnTransformer:
    num = [c for c in features if c in NUMERIC_FEATURES]
    cat = [c for c in features if c in CATEGORICAL_FEATURES]
    return ColumnTransformer(
        [
            ("num", StandardScaler(), num),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", min_frequency=20),
                cat,
            ),
        ]
    )


def match_split(df: pd.DataFrame, test_size: float = 0.25):
    """Split by match so that a match is never in both train and test."""
    groups = df["match_id"].to_numpy()
    sss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=SEED)
    train_idx, test_idx = next(sss.split(df, groups=groups))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Task A -- next pass destination zone
# ---------------------------------------------------------------------------
def task_a_pass_prediction(train: pd.DataFrame, test: pd.DataFrame):
    """Predict the pitch zone of the next pass from the current state."""
    # The next pass of the same possession is the target.
    data = pd.concat([train, test], ignore_index=True)
    data = data.sort_values(["match_id", "event_index"]).reset_index(drop=True)
    data["next_target_zone"] = data.groupby(["match_id", "possession_id"])["target_zone"].shift(-1)
    data = data[data["next_target_zone"].notna()].copy()
    data["next_target_zone"] = data["next_target_zone"].astype(int)

    in_train = data["event_id"].isin(set(train["event_id"]))
    tr = data[in_train]
    te = data[~in_train]

    y_tr, y_te = tr["next_target_zone"], te["next_target_zone"]
    X_tr, X_te = tr[TURNOVER_FEATURES], te[TURNOVER_FEATURES]

    # Baselines
    from sklearn.dummy import DummyClassifier

    majority = DummyClassifier(strategy="most_frequent")
    majority.fit(X_tr, y_tr)
    maj_pred = majority.predict(X_te)

    # Historical transition model: P(next zone | current zone) from training.
    trans = tr.groupby(["pass_zone", "target_zone"]).size().unstack(fill_value=0)
    trans = trans.reindex(columns=range(50), fill_value=0)
    zone_tot = trans.sum(axis=1).replace(0, 1)
    global_dist = tr["target_zone"].value_counts(normalize=True)

    trans_pred = []
    trans_proba = []
    for _, row in te.iterrows():
        z = row["pass_zone"]
        if z in trans.index:
            p = trans.loc[z] / zone_tot[z]
            trans_proba.append(p.to_numpy())
            trans_pred.append(int(p.idxmax()))
        else:
            trans_proba.append(global_dist.reindex(range(50), fill_value=0).to_numpy())
            trans_pred.append(int(global_dist.idxmax()))

    models = {
        "Most-frequent class": DummyClassifier(strategy="most_frequent"),
        "Historical transition": None,
        "Logistic regression": LogisticRegression(
            max_iter=400, C=1.0, random_state=SEED
        ),
        "Random forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=20, n_jobs=-1, random_state=SEED
        ),
    }

    rows = []
    for name, model in models.items():
        if model is None:
            pred = np.array(trans_pred)
            proba = np.array(trans_proba)
        else:
            pipe = Pipeline(
                [("prep", build_preprocessor(TURNOVER_FEATURES)), ("clf", model)]
            )
            pipe.fit(X_tr, y_tr)
            pred = pipe.predict(X_te)
            if hasattr(pipe, "predict_proba"):
                proba = pipe.predict_proba(X_te)
                classes = pipe.named_steps["clf"].classes_
                full = np.zeros((len(proba), 50))
                for j, c in enumerate(classes):
                    full[:, int(c)] = proba[:, j]
                proba = full
            else:
                proba = np.full((len(pred), 50), 1 / 50)

        top1 = float(np.mean(pred == y_te.to_numpy()))
        top3 = float(
            np.mean(
                [
                    y in np.argsort(-row)[:3]
                    for y, row in zip(y_te.to_numpy(), proba)
                ]
            )
        )
        ll = float(log_loss(y_te.to_numpy(), proba, labels=list(range(50))))
        rows.append(
            {
                "task": "A_next_pass_zone",
                "model": name,
                "accuracy": round(top1, 4),
                "top3_accuracy": round(top3, 4),
                "log_loss": round(ll, 4),
                "brier_score": round(brier_score_loss(y_te.to_numpy(), proba, labels=list(range(50))), 4),
                "n_test": int(len(y_te)),
                "n_classes": 50,
            }
        )

    results = pd.DataFrame(rows)
    return results, tr, te


# ---------------------------------------------------------------------------
# Task B -- turnover prediction
# ---------------------------------------------------------------------------
def task_b_turnover(train: pd.DataFrame, test: pd.DataFrame):
    """Predict whether the pass concedes possession."""
    X_tr, y_tr = train[TURNOVER_FEATURES], train["turnover"]
    X_te, y_te = test[TURNOVER_FEATURES], test["turnover"]

    from sklearn.dummy import DummyClassifier

    majority = DummyClassifier(strategy="most_frequent")
    majority.fit(X_tr, y_tr)
    maj_prob = majority.predict_proba(X_te)[:, 1]

    models = {
        "Most-frequent class": DummyClassifier(strategy="most_frequent"),
        "Logistic regression": LogisticRegression(
            max_iter=500, C=1.0, class_weight="balanced", random_state=SEED
        ),
        "Random forest": RandomForestClassifier(
            n_estimators=400,
            min_samples_leaf=25,
            class_weight="balanced",
            n_jobs=-1,
            random_state=SEED,
        ),
    }

    rows = []
    fitted = {}
    for name, model in models.items():
        pipe = Pipeline([("prep", build_preprocessor(TURNOVER_FEATURES)), ("clf", model)])
        pipe.fit(X_tr, y_tr)
        prob = pipe.predict_proba(X_te)[:, 1]
        pred = (prob >= 0.5).astype(int)
        rows.append(
            {
                "task": "B_turnover",
                "model": name,
                "accuracy": round(float(accuracy_score(y_te, pred)), 4),
                "precision": round(float(precision_score(y_te, pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_te, pred, zero_division=0)), 4),
                "f1": round(float(f1_score(y_te, pred, zero_division=0)), 4),
                "roc_auc": round(float(roc_auc_score(y_te, prob)), 4),
                "pr_auc": round(float(
                    __import__("sklearn.metrics", fromlist=["average_precision_score"])
                    .average_precision_score(y_te, prob)
                ), 4),
                "brier_score": round(float(brier_score_loss(y_te, prob)), 4),
                "log_loss": round(float(log_loss(y_te, prob, labels=[0, 1])), 4),
                "n_test": int(len(y_te)),
            }
        )
        fitted[name] = pipe

    results = pd.DataFrame(rows)
    return results, fitted, X_tr, y_tr, X_te, y_te


# ---------------------------------------------------------------------------
# Task C -- predictability versus turnover vulnerability
# ---------------------------------------------------------------------------
def task_c_relationship(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Attach out-of-sample predictability scores and test the hypothesis.

    The predictability score of a pass is the model's confidence about where
    the next pass goes, computed on data the model has never seen.
    """
    from sklearn.dummy import DummyClassifier

    data = df.copy()
    data = data.sort_values(["match_id", "event_index"]).reset_index(drop=True)
    data["next_target_zone"] = data.groupby(["match_id", "possession_id"])["target_zone"].shift(-1)
    data = data[data["next_target_zone"].notna()].copy()
    data["next_target_zone"] = data["next_target_zone"].astype(int)

    # Chronological split by match: earlier matches train, later matches test.
    match_dates = (
        df.groupby("match_id")["date"].min().sort_values().index.tolist()
    )
    n_test = max(1, int(len(match_dates) * 0.25))
    test_matches = set(match_dates[-n_test:])
    tr = data[~data["match_id"].isin(test_matches)]
    te = data[data["match_id"].isin(test_matches)].copy()

    y_tr = tr["next_target_zone"]
    y_te = te["next_target_zone"]
    X_tr = tr[TURNOVER_FEATURES]
    X_te = te[TURNOVER_FEATURES]

    model = Pipeline(
        [
            ("prep", build_preprocessor(TURNOVER_FEATURES)),
            ("clf", RandomForestClassifier(
                n_estimators=400, min_samples_leaf=20, n_jobs=-1, random_state=SEED
            )),
        ]
    )
    model.fit(X_tr, y_tr)
    proba = model.predict_proba(X_te)
    classes = model.named_steps["clf"].classes_
    full = np.zeros((len(proba), 50))
    for j, c in enumerate(classes):
        full[:, int(c)] = proba[:, j]

    te["predictability_score"] = full.max(axis=1)
    te["predictability_entropy"] = -(full * np.log2(np.clip(full, 1e-12, None))).sum(axis=1)
    te["true_next_zone"] = y_te.to_numpy()

    # Tertiles of the predictability score.
    q = te["predictability_score"].quantile([1 / 3, 2 / 3]).to_numpy()
    te["predictability_group"] = pd.cut(
        te["predictability_score"], bins=[-np.inf, q[0], q[1], np.inf],
        labels=["Low", "Medium", "High"],
    )

    group_stats = (
        te.groupby("predictability_group", observed=True)
        .agg(
            n=("turnover", "size"),
            turnover_rate=("turnover", "mean"),
            mean_predictability=("predictability_score", "mean"),
        )
        .reset_index()
    )

    # Match-level bootstrap: resample whole matches to get a CI on the
    # difference between the High and Low groups.
    match_turn = te.groupby(["match_id", "predictability_group"], observed=True)["turnover"].mean()
    rng = np.random.default_rng(SEED)
    match_ids = sorted(te["match_id"].unique())
    diffs = []
    for _ in range(2000):
        sample = rng.choice(match_ids, size=len(match_ids), replace=True)
        hi, lo = [], []
        for mid in sample:
            try:
                hi.append(match_turn.loc[(mid, "High")])
                lo.append(match_turn.loc[(mid, "Low")])
            except KeyError:
                continue
        if hi and lo:
            diffs.append(float(np.mean(hi) - np.mean(lo)))
    diffs = np.array(diffs)
    diff_lo, diff_hi = np.percentile(diffs, [2.5, 97.5])
    diff_mean = float(diffs.mean())

    # Point-biserial correlation between the score and the binary label.
    from scipy.stats import pointbiserialr, spearmanr

    r_p, p_p = pointbiserialr(te["turnover"], te["predictability_score"])
    rho, p_s = spearmanr(te["predictability_score"], te["turnover"])

    # Logistic regression with and without the predictability score, to see
    # whether predictability adds information beyond the base feature set.
    base_cols = [c for c in TURNOVER_FEATURES if c != "transition_prob_so_far"]
    lr_base = Pipeline(
        [("prep", build_preprocessor(base_cols)),
         ("clf", LogisticRegression(max_iter=500, C=1.0, class_weight="balanced", random_state=SEED))]
    )
    lr_full = Pipeline(
        [("prep", build_preprocessor(TURNOVER_FEATURES)),
         ("clf", LogisticRegression(max_iter=500, C=1.0, class_weight="balanced", random_state=SEED))]
    )
    lr_base.fit(X_tr, tr["turnover"])
    lr_full.fit(X_tr, tr["turnover"])

    summary = {
        "n_test_passes": int(len(te)),
        "n_test_matches": int(len(test_matches)),
        "tertile_cutoffs": [float(q[0]), float(q[1])],
        "group_stats": group_stats.to_dict("records"),
        "high_minus_low_turnover_pp": round(100 * diff_mean, 3),
        "bootstrap_ci95_pp": [round(100 * float(diff_lo), 3), round(100 * float(diff_hi), 3)],
        "bootstrap_p_two_sided": round(2 * min(float((diffs <= 0).mean()), float((diffs >= 0).mean())), 4),
        "point_biserial_r": round(float(r_p), 4),
        "point_biserial_p": float(f"{p_p:.4g}"),
        "spearman_rho": round(float(rho), 4),
        "spearman_p": float(f"{p_s:.4g}"),
        "mean_predictability_low": round(float(group_stats.loc[0, "mean_predictability"]), 4),
        "mean_predictability_high": round(float(group_stats.loc[2, "mean_predictability"]), 4),
    }
    te.to_parquet(OUTPUT_DIR / "passes_with_predictability.parquet", index=False)
    group_stats.to_csv(OUTPUT_DIR / "predictability_groups.csv", index=False)
    return group_stats, summary


def feature_importance(fitted: dict, X_test: pd.DataFrame, y_test: pd.Series) -> pd.DataFrame:
    """Permutation importance of the turnover model."""
    pipe = fitted["Random forest"]
    clf = pipe.named_steps["clf"]
    prep = pipe.named_steps["prep"]
    Xt = prep.transform(X_test)
    if hasattr(Xt, "toarray"):
        Xt = Xt.toarray()
    names = prep.get_feature_names_out()
    perm = permutation_importance(
        clf, Xt, y_test, n_repeats=5, random_state=SEED, scoring="roc_auc", n_jobs=-1
    )
    imp = pd.DataFrame(
        {
            "feature": [n.split("__")[-1] for n in names],
            "importance": perm.importances_mean,
            "std": perm.importances_std,
        }
    ).sort_values("importance", ascending=False)
    imp.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)
    return imp


def main() -> None:
    df = load()
    print("Loaded", df.shape)
    train, test = match_split(df)
    print(f"Train {train.shape} from {train['match_id'].nunique()} matches | "
          f"Test {test.shape} from {test['match_id'].nunique()} matches")

    res_a, tr_a, te_a = task_a_pass_prediction(train, test)
    print("\n=== Task A: next pass destination zone ===")
    print(res_a.to_string(index=False))

    res_b, fitted, X_tr, y_tr, X_te, y_te = task_b_turnover(train, test)
    print("\n=== Task B: turnover prediction ===")
    print(res_b.to_string(index=False))

    imp = feature_importance(fitted, X_te, y_te)
    print("\n=== Top permutation importances (turnover model) ===")
    print(imp.head(12).to_string(index=False))

    groups, summary = task_c_relationship(df)
    print("\n=== Task C: predictability vs turnover ===")
    print(groups.to_string(index=False))
    print(json.dumps(summary, indent=2))

    results = pd.concat([res_a, res_b], ignore_index=True)
    results.to_csv(OUTPUT_DIR / "experimental_results.csv", index=False)
    (OUTPUT_DIR / "relationship_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("\nSaved outputs/experimental_results.csv")


if __name__ == "__main__":
    main()
