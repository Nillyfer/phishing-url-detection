"""Feature subsets, feature selection and PCA: how few features do the models need?

Everything is scored on the VALIDATION set; the test set stays untouched.

For every seed x feature pool:
  1. Rank the pool's features on the TRAINING part only, two ways:
       rf   embedded: impurity importance of a default Random Forest
       auc  filter:   single-feature ROC-AUC, as max(AUC, 1 - AUC)
  2. Top-k: train LR, RF and SVM on the k best-ranked features, k = 1, 2, 3, ... all.
  3. PCA:   StandardScaler -> PCA(n components, fit on training only) -> model.
  4. Score each on validation (same metrics as the other scripts) and time the fit.

Feature pools (leaky = the three dataset-wide statistics in config.LEAKY_FEATURES):
  url / removed   URL features only, no leaky features   (detect before loading the page)
  all / removed   URL + webpage features, no leaky features (the main setting)
  all / kept      everything, leaky features included      (shows one leaky feature is enough)

Hyperparameters: each model keeps the tuned values saved for the pool it is drawn
from (same seed, feature set and leaky setting) - no new tuning. SVM keeps its tuned
C, but gamma is left at the kernel default 1 / n_features so the kernel width follows
the number of inputs (the tuned gammas were already close to 1 / n_features).

Ranking on the training part only matters: reports/single_feature_auc.csv was
computed on the whole dataset (test rows included) and is only a leakage check.

Saves:
  reports/fs_feature_ranking.csv   rank of every feature, per seed x pool x ranking
  reports/fs_results.csv           every run (one row per seed x pool x method x model x k)
  reports/fs_summary.csv           mean ± std over seeds
  reports/fs_selected.csv          smallest k within TOLERANCE of the full-feature F1

Run from the repo root (the SVM dominates: ~2.5 h for all seeds in one process,
~1 h with the three seeds run in parallel as below):
    python -m src.feature_selection                # all seeds
    python -m src.feature_selection --seed 42      # one seed (other seeds' saved rows are kept)
    python -m src.feature_selection --summary      # only redo summary + selection from saved runs
    for s in 42 7 123; do python -m src.feature_selection --seed $s & done; wait
    python -m src.feature_selection --summary
"""
import argparse
import fcntl
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import config as C
from src import train_lr, train_rf, train_svm
from src.evaluate import evaluate
from src.load import load_clean

POOLS = [("url", True), ("all", True), ("all", False)]     # (feature_set, drop_leaky)
RANKINGS = ["rf", "auc"]
K_GRID = [1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 40]              # plus the full pool size
PCA_GRID = [1, 2, 3, 5, 7, 10, 15, 20, 30]
MODELS = ["LogReg", "RandomForest", "SVM"]
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "FN", "FP", "train_time_s"]
TOLERANCE = 0.001       # "as good as all features" = mean val F1 within 0.1 points of it

RANKING_CSV = C.REPORTS_DIR / "fs_feature_ranking.csv"
RESULTS_CSV = C.REPORTS_DIR / "fs_results.csv"
SUMMARY_CSV = C.REPORTS_DIR / "fs_summary.csv"
SELECTED_CSV = C.REPORTS_DIR / "fs_selected.csv"


# ------------------------------------------------------------ data
def seed_parts(df: pd.DataFrame, seed: int, feats: list):
    """Train and validation parts of one saved split (test is never returned)."""
    split = df[f"split_{seed}"]
    tr, va = split == "train", split == "val"
    return df.loc[tr, feats], df.loc[va, feats], df.loc[tr, C.TARGET], df.loc[va, C.TARGET]


# ------------------------------------------------------------ ranking (training data only)
def rank_features(X_train, y_train, seed: int, method: str) -> pd.Series:
    """Score per feature, sorted best first."""
    if method == "rf":
        rf = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
        rf.fit(X_train, y_train)
        score = pd.Series(rf.feature_importances_, index=X_train.columns)
    elif method == "auc":
        # max(AUC, 1 - AUC): a feature that is LOW for phishing is just as useful
        score = pd.Series({f: roc_auc_score(y_train, X_train[f]) for f in X_train.columns})
        score = np.maximum(score, 1 - score)
    else:
        raise ValueError(method)
    # Stable tie-break on the name so equal scores rank the same way every run
    return score.sort_index().sort_values(ascending=False, kind="stable")


# ------------------------------------------------------------ models (tuned, no new search)
def make_model(model: str, feature_set: str, drop_leaky: bool, seed: int):
    """Fresh model with the tuned hyperparameters of the pool it is drawn from."""
    if model == "LogReg":
        return train_lr.make_model(seed, C=train_lr.tuned_C(feature_set, drop_leaky, seed))
    if model == "RandomForest":
        return train_rf.make_model(seed, **train_rf.tuned_params(feature_set, drop_leaky, seed))
    if model == "SVM":
        c = train_svm.tuned_params(feature_set, drop_leaky, seed)["C"]
        return train_svm.make_model(seed, C=c, gamma=None)      # gamma = 1 / n_inputs
    raise ValueError(model)


def fit_and_score(model_name, model, X_train, y_train, X_val, y_val) -> dict:
    start = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start
    if model_name == "SVM":
        y_score = train_svm.decision_scores(model, X_val)
    else:
        y_score = model.predict_proba(X_val)[:, 1]
    return {**evaluate(y_val, model.predict(X_val), y_score), "train_time_s": round(train_time, 2)}


# ------------------------------------------------------------ one seed x pool
def run_pool(df, seed: int, feature_set: str, drop_leaky: bool):
    leaky = "removed" if drop_leaky else "kept"
    feats = C.feature_set(feature_set, drop_leaky)
    X_train, X_val, y_train, y_val = seed_parts(df, seed, feats)
    n_pool = len(feats)
    base = {"seed": seed, "feature_set": feature_set, "leaky_features": leaky, "pool_size": n_pool}
    print(f"\n=== seed {seed} | pool {feature_set} / leaky {leaky} ({n_pool} features) ===")

    rank_rows, rows = [], []

    # ---- top-k by each ranking
    for method in RANKINGS:
        ranking = rank_features(X_train, y_train, seed, method)
        rank_rows += [{**base, "ranking": method, "rank": i + 1, "feature": f, "score": s}
                      for i, (f, s) in enumerate(ranking.items())]
        print(f"  top 5 by {method}: {', '.join(ranking.index[:5])}")

        ks = [k for k in K_GRID if k < n_pool] + [n_pool]
        for k in ks:
            cols = list(ranking.index[:k])
            for model_name in MODELS:
                model = make_model(model_name, feature_set, drop_leaky, seed)
                s = fit_and_score(model_name, model, X_train[cols], y_train, X_val[cols], y_val)
                rows.append({**base, "method": f"top_k_{method}", "model": model_name, "k": k,
                             "features": "|".join(cols), "explained_var": np.nan, **s})
            last = rows[-3:]
            print(f"  top-{k:<3} ({method}) F1: "
                  + "  ".join(f"{r['model']} {r['f1']:.4f}" for r in last))

    # ---- PCA (scaler + PCA learn from training data only, inside the pipeline)
    for n in [n for n in PCA_GRID if n < n_pool]:
        var = None
        for model_name in MODELS:
            pca = PCA(n_components=n, random_state=seed)
            model = make_pipeline(StandardScaler(), pca,
                                  make_model(model_name, feature_set, drop_leaky, seed))
            s = fit_and_score(model_name, model, X_train, y_train, X_val, y_val)
            var = float(pca.explained_variance_ratio_.sum())
            rows.append({**base, "method": "pca", "model": model_name, "k": n,
                         "features": "", "explained_var": var, **s})
        last = rows[-3:]
        print(f"  PCA {n:<3} (var {var:.2f}) F1: "
              + "  ".join(f"{r['model']} {r['f1']:.4f}" for r in last))

    return rank_rows, rows


# ------------------------------------------------------------ save helpers
def _merge_save(new: pd.DataFrame, path, seeds: list) -> pd.DataFrame:
    """Write `new`, keeping saved rows for seeds not run this time.

    A file lock makes this safe when several seeds run in parallel processes
    (python -m src.feature_selection --seed 42 & ... --seed 7 & ...).
    """
    with open(path.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            old = pd.read_csv(path)
            new = pd.concat([old[~old.seed.isin(seeds)], new], ignore_index=True)
        new = new.sort_values("seed", key=lambda s: s.map(C.SEEDS.index), kind="stable")
        new.to_csv(path, index=False)
        fcntl.flock(lock, fcntl.LOCK_UN)
    return new


GROUP = ["feature_set", "leaky_features", "method", "model", "k"]


def summarize(table: pd.DataFrame) -> pd.DataFrame:
    """Mean and std over seeds of every metric, per pool x method x model x k."""
    summary = table.groupby(GROUP, sort=False)[METRICS].agg(["mean", "std"])
    summary.columns = [f"{m}_{stat}" for m, stat in summary.columns]
    summary["n_seeds"] = table.groupby(GROUP, sort=False)["seed"].nunique()
    ev = table.groupby(GROUP, sort=False)["explained_var"].mean()
    summary["explained_var_mean"] = ev
    return summary.reset_index()


def select_k(summary: pd.DataFrame, tol: float = TOLERANCE) -> pd.DataFrame:
    """Smallest k whose mean val F1 is within `tol` of the same model on the full pool.

    The full-pool reference is the top-k run with k = pool size (all features, no PCA).
    """
    full = summary[summary.method.str.startswith("top_k")]
    pool_size = {("url", "removed"): len(C.feature_set("url", True)),
                 ("all", "removed"): len(C.feature_set("all", True)),
                 ("all", "kept"): len(C.feature_set("all", False))}
    out = []
    for (fs, lk, method, model), g in summary.groupby(
            ["feature_set", "leaky_features", "method", "model"], sort=False):
        n = pool_size[(fs, lk)]
        ref = full[(full.feature_set == fs) & (full.leaky_features == lk) & (full.model == model)
                   & (full.k == n)]
        ref_f1 = ref.f1_mean.mean()                 # same model, all features (avg of both rankings)
        ref_fn = ref.FN_mean.mean()
        ref_t = ref.train_time_s_mean.mean()
        ok = g[g.f1_mean >= ref_f1 - tol].sort_values("k")
        best = ok.iloc[0] if len(ok) else g.sort_values("f1_mean").iloc[-1]
        out.append({"feature_set": fs, "leaky_features": lk, "method": method, "model": model,
                    "pool_size": n, "full_f1": ref_f1, "full_FN": ref_fn, "full_train_time_s": ref_t,
                    "chosen_k": int(best.k), "within_tolerance": bool(len(ok)),
                    "f1_mean": best.f1_mean, "f1_std": best.f1_std,
                    "FN_mean": best.FN_mean, "FP_mean": best.FP_mean,
                    "train_time_s_mean": best.train_time_s_mean})
    return pd.DataFrame(out)


def report(table: pd.DataFrame) -> None:
    seeds = [s for s in C.SEEDS if s in set(table.seed)]
    summary = summarize(table)
    summary.to_csv(SUMMARY_CSV, index=False)
    print(f"\nSaved summary (seeds {seeds}) to {SUMMARY_CSV.relative_to(C.ROOT)}")

    sel = select_k(summary)
    sel.to_csv(SELECTED_CSV, index=False)
    print(f"Saved selection to {SELECTED_CSV.relative_to(C.ROOT)}")
    print(f"\n=== Smallest k within {TOLERANCE} F1 of all features (validation, mean over seeds) ===")
    pretty = sel.copy()
    for c in ["full_f1", "f1_mean"]:
        pretty[c] = pretty[c].map("{:.4f}".format)
    for c in ["full_FN", "FN_mean", "FP_mean"]:
        pretty[c] = pretty[c].map("{:.0f}".format)
    for c in ["full_train_time_s", "train_time_s_mean"]:
        pretty[c] = pretty[c].map("{:.1f}".format)
    print(pretty.to_string(index=False))


# ------------------------------------------------------------ main
def run_and_save(seeds: list) -> pd.DataFrame:
    df = load_clean()
    all_rank, all_rows = [], []
    for seed in seeds:
        for feature_set, drop_leaky in POOLS:
            r, rows = run_pool(df, seed, feature_set, drop_leaky)
            all_rank += r
            all_rows += rows
            # Save after every pool so a crash part-way loses little
            _merge_save(pd.DataFrame(all_rank), RANKING_CSV, sorted({x["seed"] for x in all_rank}))
            table = _merge_save(pd.DataFrame(all_rows), RESULTS_CSV,
                                sorted({x["seed"] for x in all_rows}))
    print(f"\nSaved rankings to {RANKING_CSV.relative_to(C.ROOT)}")
    print(f"Saved every run to {RESULTS_CSV.relative_to(C.ROOT)}")
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=C.SEEDS,
                        help="run a single seed (default: all seeds)")
    parser.add_argument("--summary", action="store_true",
                        help="skip training; rebuild summary and selection from fs_results.csv")
    args = parser.parse_args()

    if args.summary:
        table = pd.read_csv(RESULTS_CSV)
    else:
        table = run_and_save([args.seed] if args.seed is not None else C.SEEDS)
    report(table)


if __name__ == "__main__":
    main()
