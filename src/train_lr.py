"""Step 14 - Logistic Regression: train and score on the validation set.

Untuned uses the default C = 1. Tuned uses the best C that `python -m src.tune_lr`
saved to reports/logreg_best_C.csv (run the tuning once; afterwards this is instant).

Run from the repo root:
    python -m src.train_lr                 # untuned, all seeds, with mean ± std summary
    python -m src.train_lr --tuned         # tuned C, all seeds
    python -m src.train_lr --seed 42       # one seed only
    python -m src.train_lr --verbose       # also print confusion matrices

In code:
    from src.train_lr import fit_model
    model = fit_model("url", drop_leaky=True, seed=42, tuned=True)
"""
import argparse
import time

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import config as C
from src.evaluate import evaluate, print_confusion
from src.load import load_split

MODEL_NAME = "LogReg"
FEATURE_SETS = ["url", "webpage", "all"]
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "FN", "FP"]
DEFAULT_C = 1.0
BEST_C_CSV = C.REPORTS_DIR / f"{MODEL_NAME.lower()}_best_C.csv"   # written by src.tune_lr


def make_model(seed: int, C: float = DEFAULT_C):
    # Scaler + model in one pipeline: the scaler only learns from training data
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=C, max_iter=2000, random_state=seed),
    )


# ------------------------------------------------------------ tuned C
def load_best_C() -> pd.DataFrame:
    """The saved tuning results: one row per seed x feature set x leaky setting."""
    if not BEST_C_CSV.exists():
        raise FileNotFoundError(
            f"{BEST_C_CSV.relative_to(C.ROOT)} not found. Run `python -m src.tune_lr` once first.")
    return pd.read_csv(BEST_C_CSV)


def tuned_C(feature_set: str, drop_leaky: bool, seed: int, best: pd.DataFrame = None) -> float:
    """Best C found by the grid search for this feature set, leaky setting and seed."""
    best = load_best_C() if best is None else best
    leaky = "removed" if drop_leaky else "kept"
    match = best[(best.seed == seed) & (best.feature_set == feature_set)
                 & (best.leaky_features == leaky)]
    if match.empty:
        raise KeyError(f"No tuned C for seed={seed}, {feature_set}, leaky {leaky}. "
                       f"Run `python -m src.tune_lr --seed {seed}`.")
    return float(match["best_C"].iloc[0])


def fit_model(feature_set: str = "all", drop_leaky: bool = False,
              seed: int = C.RANDOM_STATE, tuned: bool = True):
    """Train one LR on the training part and return the fitted pipeline.

    tuned=True uses the saved best C (no grid search), tuned=False uses C = 1.
    """
    c = tuned_C(feature_set, drop_leaky, seed) if tuned else DEFAULT_C
    X_train, _, _, y_train, _, _ = load_split(feature_set, drop_leaky=drop_leaky, seed=seed)
    return make_model(seed, C=c).fit(X_train, y_train)


# ------------------------------------------------------------ train + score
def run_one_seed(seed: int, verbose: bool = False, tuned: bool = False):
    """Train one model per feature set x leaky setting, scored on validation.

    tuned=False: C = 1 for every run. tuned=True: the saved best C for each run.

    Returns (rows, models):
        rows:   list of dicts, one per run (scores + settings)
        models: dict {(feature_set, "kept"/"removed"): fitted pipeline}
    """
    best = load_best_C() if tuned else None
    rows, models = [], {}
    for feature_set in FEATURE_SETS:
        for drop_leaky in [False, True]:
            leaky = "removed" if drop_leaky else "kept"
            X_train, X_val, X_test, y_train, y_val, y_test = load_split(
                feature_set, drop_leaky=drop_leaky, seed=seed)

            c = tuned_C(feature_set, drop_leaky, seed, best) if tuned else DEFAULT_C
            model = make_model(seed, C=c)
            start = time.time()
            model.fit(X_train, y_train)
            train_time = time.time() - start

            # Phishing probability: needed for ROC-AUC and PR-AUC
            y_score = model.predict_proba(X_val)[:, 1]
            scores = evaluate(y_val, model.predict(X_val), y_score)

            if verbose:
                label = f"{feature_set} | {'no leaky' if drop_leaky else 'with leaky'} | C = {c:g}"
                print_confusion(scores, title=f"{MODEL_NAME} - seed {seed} - {label} (validation)")

            models[(feature_set, leaky)] = model
            rows.append({
                "model": MODEL_NAME,
                "tuned": tuned,
                "C": c,
                "seed": seed,
                "feature_set": feature_set,
                "leaky_features": leaky,
                "n_features": X_train.shape[1],
                **scores,
                "train_time_s": round(train_time, 2),
            })
    return rows, models


def summarize(table: pd.DataFrame) -> pd.DataFrame:
    """Mean and std of each metric over seeds, per feature set x leaky setting."""
    summary = (table.groupby(["feature_set", "leaky_features"], sort=False)[METRICS]
                    .agg(["mean", "std"]))
    summary.columns = [f"{m}_{stat}" for m, stat in summary.columns]
    return summary.reset_index()


def run_and_save(seeds: list, tuned: bool = False, verbose: bool = False) -> pd.DataFrame:
    """Run every seed, print the tables and save them to reports/.

    Untuned -> logreg_results.csv / logreg_summary.csv
    Tuned   -> logreg_tuned_results.csv / logreg_tuned_summary.csv
    """
    kind = "tuned" if tuned else "untuned (C = 1)"
    print(f"Running {MODEL_NAME}, {kind}, on seeds: {seeds}\n")

    results = []
    for seed in seeds:
        rows, _ = run_one_seed(seed, verbose, tuned)
        results += rows
    table = pd.DataFrame(results)

    # Per-run table
    print(f"=== {MODEL_NAME} ({kind}), validation set, every run ===")
    print(table[["seed", "feature_set", "leaky_features", "n_features", "C"] + METRICS
                + ["train_time_s"]].to_string(index=False, float_format="{:.4f}".format))

    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"{MODEL_NAME.lower()}{'_tuned' if tuned else ''}"
    out = C.REPORTS_DIR / f"{stem}_results.csv"
    # Keep the saved rows of seeds not run this time, so a single-seed run
    # (--seed 42) never wipes the results of the other seeds
    if out.exists():
        old = pd.read_csv(out)
        table = pd.concat([old[~old.seed.isin(seeds)], table], ignore_index=True)
        table = table.sort_values("seed", key=lambda s: s.map(C.SEEDS.index), kind="stable")
    table.to_csv(out, index=False)
    print(f"\nSaved every run to {out.relative_to(C.ROOT)}")

    # Mean ± std across all seeds in the file (only meaningful with more than one seed)
    seeds = [s for s in C.SEEDS if s in set(table.seed)]
    if len(seeds) > 1:
        summary = summarize(table)

        print(f"\n=== {MODEL_NAME} ({kind}), validation set, mean ± std over seeds {seeds} ===")
        pretty = summary[["feature_set", "leaky_features"]].copy()
        if tuned:
            pretty["C per seed"] = (table.groupby(["feature_set", "leaky_features"], sort=False)["C"]
                                         .agg(lambda s: ", ".join(f"{c:g}" for c in s)).values)
        for m in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]:
            pretty[m] = [f"{a:.4f} ± {s:.4f}" for a, s in zip(summary[f"{m}_mean"], summary[f"{m}_std"])]
        for m in ["FN", "FP"]:
            pretty[m] = [f"{a:.0f} ± {s:.0f}" for a, s in zip(summary[f"{m}_mean"], summary[f"{m}_std"])]
        print(pretty.to_string(index=False))

        out_sum = C.REPORTS_DIR / f"{stem}_summary.csv"
        summary.to_csv(out_sum, index=False)
        print(f"\nSaved summary to {out_sum.relative_to(C.ROOT)}")
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=C.SEEDS,
                        help="run a single seed (default: all seeds)")
    parser.add_argument("--tuned", action="store_true",
                        help="use the best C saved by `python -m src.tune_lr` (default: C = 1)")
    parser.add_argument("--verbose", action="store_true",
                        help="print a confusion matrix for every run")
    args = parser.parse_args()

    seeds = [args.seed] if args.seed is not None else C.SEEDS
    run_and_save(seeds, tuned=args.tuned, verbose=args.verbose)


if __name__ == "__main__":
    main()
