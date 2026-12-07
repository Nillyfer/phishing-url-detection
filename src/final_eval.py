"""Final evaluation on the held-out TEST set.

This is the only script that touches the test set, and every choice it uses was
made earlier on training / validation data only:
  - hyperparameters: the tuned values saved by tune_lr / tune_rf / tune_svm
  - feature subsets:  chosen in notebook 05 (src/feature_selection.py), on validation
For every seed (42, 7, 123) each model is refit on TRAIN + VALIDATION (more data,
same hyperparameters) and scored once on TEST.

Configurations (feature set, leaky setting, features):
  url / kept, url / removed, webpage, all / kept, all / removed      full feature sets
  all_top15, all_top20   top 15 / 20 of all features (leaky removed) by RF importance
  url_top10              top 10 URL features (leaky removed) by RF importance
  URLSimilarityIndex     that one leaky feature alone
Subset rankings are recomputed on each seed's train + validation data, with the same
procedure as feature_selection.py (default RF impurity importance). Subset models use
the same settings as there (tuned values of the pool; SVM gamma = 1 / n_features).
Plus a baseline that always predicts "legitimate".

McNemar's exact test (two-sided) on the test predictions, per seed:
  - between every pair of models on the same configuration
  - between each subset and the full feature set it was drawn from, same model

Saves:
  reports/final_test_results.csv    every run (seed x configuration x model)
  reports/final_test_summary.csv    mean ± std over seeds
  reports/final_test_mcnemar.csv    McNemar tests
  reports/final_test_features.csv   features used by each subset run

Run from the repo root (~10 min with the seeds in parallel):
    for s in 42 7 123; do python -m src.final_eval --seed $s & done; wait
    python -m src.final_eval --summary
    python -m src.final_eval                 # all seeds in one process (~25 min)
"""
import argparse
import time
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from src import config as C
from src import feature_selection as FS
from src import train_lr, train_rf, train_svm
from src.evaluate import evaluate
from src.load import load_clean

MODELS = ["LogReg", "RandomForest", "SVM"]
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "FN", "FP", "train_time_s"]

# name -> (feature_set, drop_leaky, subset); subset None = all features of the set,
# ("rf", k) = top k by RF importance, a list = exactly those features
CONFIGS = {
    "url / kept":         ("url", False, None),
    "url / removed":      ("url", True, None),
    "webpage":            ("webpage", True, None),     # no leaky features in this set
    "all / kept":         ("all", False, None),
    "all / removed":      ("all", True, None),
    "all_top15":          ("all", True, ("rf", 15)),
    "all_top20":          ("all", True, ("rf", 20)),
    "url_top10":          ("url", True, ("rf", 10)),
    "URLSimilarityIndex": ("all", False, ["URLSimilarityIndex"]),
}
# subset -> the full configuration it is compared with in McNemar's test
SUBSET_OF = {"all_top15": "all / removed", "all_top20": "all / removed",
             "url_top10": "url / removed", "URLSimilarityIndex": "all / kept"}

RESULTS_CSV = C.REPORTS_DIR / "final_test_results.csv"
SUMMARY_CSV = C.REPORTS_DIR / "final_test_summary.csv"
MCNEMAR_CSV = C.REPORTS_DIR / "final_test_mcnemar.csv"
FEATURES_CSV = C.REPORTS_DIR / "final_test_features.csv"


# ------------------------------------------------------------ models
def full_model(model: str, feature_set: str, drop_leaky: bool, seed: int):
    """Model with exactly the tuned hyperparameters used in notebooks 02-04."""
    if model == "LogReg":
        return train_lr.make_model(seed, C=train_lr.tuned_C(feature_set, drop_leaky, seed))
    if model == "RandomForest":
        return train_rf.make_model(seed, **train_rf.tuned_params(feature_set, drop_leaky, seed))
    if model == "SVM":
        return train_svm.make_model(seed, **train_svm.tuned_params(feature_set, drop_leaky, seed))
    raise ValueError(model)


def scores_of(model_name, model, X):
    if model_name == "SVM":
        return train_svm.decision_scores(model, X)
    return model.predict_proba(X)[:, 1]


# ------------------------------------------------------------ McNemar
def mcnemar(y, pred_a, pred_b) -> dict:
    """Exact McNemar test: do A and B make different numbers of errors?

    b = rows A gets right and B gets wrong, c = the reverse. Under H0 (same error
    rate) b ~ Binomial(b + c, 0.5). Two-sided exact p-value.
    """
    ok_a, ok_b = pred_a == y, pred_b == y
    b, c = int((ok_a & ~ok_b).sum()), int((~ok_a & ok_b).sum())
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return {"a_right_b_wrong": b, "a_wrong_b_right": c, "p_value": p}


# ------------------------------------------------------------ one seed
def run_one_seed(df: pd.DataFrame, seed: int):
    split = df[f"split_{seed}"]
    trval, test = split.isin(["train", "val"]), split == "test"
    y_tr, y_te = df.loc[trval, C.TARGET], df.loc[test, C.TARGET].values
    print(f"\n=== seed {seed}: fit on train+val ({trval.sum():,} rows), score on test ({test.sum():,} rows) ===")

    rows, feat_rows, preds = [], [], {}

    # Baseline: always "legitimate"
    base = evaluate(y_te, np.zeros_like(y_te))
    rows.append({"seed": seed, "config": "baseline", "feature_set": "-", "leaky_features": "-",
                 "n_features": 0, "model": "Always legitimate", **base, "train_time_s": 0.0})

    rankings = {}
    for name, (feature_set, drop_leaky, subset) in CONFIGS.items():
        leaky = "removed" if drop_leaky else "kept"
        pool = C.feature_set(feature_set, drop_leaky)
        if subset is None:
            feats = pool
        elif isinstance(subset, list):
            feats = subset
        else:
            method, k = subset
            key = (feature_set, drop_leaky, method)
            if key not in rankings:     # rank once per pool, on train + validation only
                rankings[key] = FS.rank_features(df.loc[trval, pool], y_tr, seed, method)
            feats = list(rankings[key].index[:k])
        if subset is not None:
            feat_rows += [{"seed": seed, "config": name, "rank": i + 1, "feature": f}
                          for i, f in enumerate(feats)]

        X_tr, X_te = df.loc[trval, feats], df.loc[test, feats]
        for model_name in MODELS:
            if subset is None:
                model = full_model(model_name, feature_set, drop_leaky, seed)
            else:
                model = FS.make_model(model_name, feature_set, drop_leaky, seed)
            start = time.time()
            model.fit(X_tr, y_tr)
            train_time = time.time() - start
            y_pred = model.predict(X_te)
            s = evaluate(y_te, y_pred, scores_of(model_name, model, X_te))
            preds[(name, model_name)] = y_pred
            rows.append({"seed": seed, "config": name, "feature_set": feature_set,
                         "leaky_features": leaky, "n_features": len(feats), "model": model_name,
                         **s, "train_time_s": round(train_time, 2)})
        last = rows[-3:]
        print(f"  {name:<20} ({len(feats):>2} feats)  "
              + "  ".join(f"{r['model']} F1 {r['f1']:.4f} FN {r['FN']:>4}" for r in last))

    # McNemar: model vs model on the same configuration
    tests = []
    for name in CONFIGS:
        for a, b in combinations(MODELS, 2):
            tests.append({"seed": seed, "comparison": "model vs model", "config_a": name,
                          "model_a": a, "config_b": name, "model_b": b,
                          **mcnemar(y_te, preds[(name, a)], preds[(name, b)])})
    # McNemar: subset vs the full feature set it came from, same model
    for sub, full in SUBSET_OF.items():
        for m in MODELS:
            tests.append({"seed": seed, "comparison": "subset vs full", "config_a": sub,
                          "model_a": m, "config_b": full, "model_b": m,
                          **mcnemar(y_te, preds[(sub, m)], preds[(full, m)])})
    return rows, tests, feat_rows


# ------------------------------------------------------------ summary
def summarize(table: pd.DataFrame) -> pd.DataFrame:
    keys = ["config", "feature_set", "leaky_features", "n_features", "model"]
    summary = table.groupby(keys, sort=False)[METRICS].agg(["mean", "std"])
    summary.columns = [f"{m}_{stat}" for m, stat in summary.columns]
    return summary.reset_index()


def report() -> None:
    table = pd.read_csv(RESULTS_CSV)
    seeds = [s for s in C.SEEDS if s in set(table.seed)]
    # n_features is the same for every seed; take it out of the keys if it ever differs
    summary = summarize(table)
    summary.to_csv(SUMMARY_CSV, index=False)

    print(f"\n=== TEST set, mean ± std over seeds {seeds} (fit on train + validation) ===")
    pretty = summary[["config", "n_features", "model"]].copy()
    for m in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        pretty[m] = [f"{a:.4f} ± {s:.4f}" for a, s in zip(summary[f"{m}_mean"], summary[f"{m}_std"].fillna(0))]
    for m in ["FN", "FP"]:
        pretty[m] = [f"{a:.0f} ± {s:.0f}" for a, s in zip(summary[f"{m}_mean"], summary[f"{m}_std"].fillna(0))]
    print(pretty.to_string(index=False))
    print(f"\nSaved summary to {SUMMARY_CSV.relative_to(C.ROOT)}")

    mc = pd.read_csv(MCNEMAR_CSV)
    mc["significant_0.05"] = mc.p_value < 0.05
    sig = (mc.groupby(["comparison", "config_a", "model_a", "config_b", "model_b"], sort=False)
             .agg(a_right_b_wrong=("a_right_b_wrong", "sum"), a_wrong_b_right=("a_wrong_b_right", "sum"),
                  seeds_significant=("significant_0.05", "sum"), max_p=("p_value", "max"))
             .reset_index())
    print(f"\n=== McNemar (exact, two-sided), summed over seeds; seeds_significant = seeds with p < 0.05 ===")
    print(sig.to_string(index=False, float_format="{:.3g}".format))


# ------------------------------------------------------------ main
def run_and_save(seeds: list) -> None:
    df = load_clean()
    for seed in seeds:
        rows, tests, feats = run_one_seed(df, seed)
        FS._merge_save(pd.DataFrame(rows), RESULTS_CSV, [seed])
        FS._merge_save(pd.DataFrame(tests), MCNEMAR_CSV, [seed])
        FS._merge_save(pd.DataFrame(feats), FEATURES_CSV, [seed])
    print(f"\nSaved every run to {RESULTS_CSV.relative_to(C.ROOT)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=C.SEEDS,
                        help="run a single seed (default: all seeds)")
    parser.add_argument("--summary", action="store_true",
                        help="skip training; print the summary from the saved results")
    args = parser.parse_args()
    if not args.summary:
        run_and_save([args.seed] if args.seed is not None else C.SEEDS)
    if args.summary or args.seed is None:
        report()


if __name__ == "__main__":
    main()
