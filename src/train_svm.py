"""SVM (RBF kernel, approximated): train and score on the validation set.

Same setup as train_lr.py / train_rf.py (same splits, seeds, feature sets, metrics
and output layout) so the three models can be compared row by row.

Why an approximation: an exact RBF-kernel SVM (sklearn SVC) scales roughly with the
square of the number of rows or worse, which is impractical on ~165k training rows.
Instead the pipeline is
    StandardScaler -> Nystroem (RBF kernel, 300 components) -> LinearSVC
Nystroem maps each row into 300 new features whose dot products approximate the
RBF kernel, so a fast linear SVM on top behaves like a kernel SVM, on the FULL
training data. (Alternatives tried: plain LinearSVC is linear like LR; exact RBF on
a 25k subsample uses only 15% of the data and scored worse.)

Untuned: C = 1, gamma = 1 / n_features (the kernel's default width).
Tuned uses the best C and gamma that `python -m src.tune_svm` saved to
reports/svm_best_params.csv (run the tuning once; afterwards this is quick).

LinearSVC gives a decision score (distance from the boundary), not a probability.
The score is used for ROC-AUC / PR-AUC; the default threshold is 0, not 0.5.

Run from the repo root:
    python -m src.train_svm                 # untuned, all seeds, with mean ± std summary
    python -m src.train_svm --tuned         # tuned parameters, all seeds
    python -m src.train_svm --seed 42       # one seed only
    python -m src.train_svm --verbose       # also print confusion matrices

In code:
    from src.train_svm import fit_model
    model = fit_model("url", drop_leaky=True, seed=42, tuned=True)
"""
import argparse
import time

import pandas as pd
from sklearn.kernel_approximation import Nystroem
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src import config as C
from src.evaluate import evaluate, print_confusion
from src.load import load_split

MODEL_NAME = "SVM"
STEM = "svm"                                   # prefix of the files in reports/
FEATURE_SETS = ["url", "webpage", "all"]
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "FN", "FP"]
PARAMS = ["C", "gamma"]
DEFAULT_PARAMS = {"C": 1.0, "gamma": None}     # gamma None = 1 / n_features
N_COMPONENTS = 300                             # size of the kernel approximation
BEST_PARAMS_CSV = C.REPORTS_DIR / f"{STEM}_best_params.csv"   # written by src.tune_svm


def make_model(seed: int, **params):
    """Scaler -> Nystroem RBF approximation -> linear SVM (defaults for any left out)."""
    p = {**DEFAULT_PARAMS, **params}
    return make_pipeline(
        StandardScaler(),                     # RBF distances need features on one scale
        Nystroem(kernel="rbf", gamma=p["gamma"], n_components=N_COMPONENTS, random_state=seed),
        LinearSVC(C=p["C"], dual=False, max_iter=5000, random_state=seed),
    )


def decision_scores(model, X):
    """Signed distance from the SVM boundary: > 0 means phishing. Used as y_score."""
    return model.decision_function(X)


# ------------------------------------------------------------ tuned parameters
def load_best_params() -> pd.DataFrame:
    """The saved tuning results: one row per seed x feature set x leaky setting."""
    if not BEST_PARAMS_CSV.exists():
        raise FileNotFoundError(
            f"{BEST_PARAMS_CSV.relative_to(C.ROOT)} not found. Run `python -m src.tune_svm` once first.")
    return pd.read_csv(BEST_PARAMS_CSV)


def tuned_params(feature_set: str, drop_leaky: bool, seed: int, best: pd.DataFrame = None) -> dict:
    """Best parameters found by the grid search for this feature set, leaky setting and seed."""
    best = load_best_params() if best is None else best
    leaky = "removed" if drop_leaky else "kept"
    match = best[(best.seed == seed) & (best.feature_set == feature_set)
                 & (best.leaky_features == leaky)]
    if match.empty:
        raise KeyError(f"No tuned parameters for seed={seed}, {feature_set}, leaky {leaky}. "
                       f"Run `python -m src.tune_svm --seed {seed}`.")
    row = match.iloc[0]
    return {"C": float(row["C"]), "gamma": float(row["gamma"])}


def fit_model(feature_set: str = "all", drop_leaky: bool = False,
              seed: int = C.RANDOM_STATE, tuned: bool = True):
    """Train one SVM pipeline on the training part and return it.

    tuned=True uses the saved best parameters (no grid search), tuned=False the defaults.
    """
    params = tuned_params(feature_set, drop_leaky, seed) if tuned else DEFAULT_PARAMS
    X_train, _, _, y_train, _, _ = load_split(feature_set, drop_leaky=drop_leaky, seed=seed)
    return make_model(seed, **params).fit(X_train, y_train)


# ------------------------------------------------------------ train + score
def run_one_seed(seed: int, verbose: bool = False, tuned: bool = False):
    """Train one model per feature set x leaky setting, scored on validation.

    tuned=False: default parameters. tuned=True: the saved best parameters for each run.

    Returns (rows, models):
        rows:   list of dicts, one per run (scores + settings)
        models: dict {(feature_set, "kept"/"removed"): fitted model}
    """
    best = load_best_params() if tuned else None
    rows, models = [], {}
    for feature_set in FEATURE_SETS:
        for drop_leaky in [False, True]:
            leaky = "removed" if drop_leaky else "kept"
            X_train, X_val, X_test, y_train, y_val, y_test = load_split(
                feature_set, drop_leaky=drop_leaky, seed=seed)

            params = tuned_params(feature_set, drop_leaky, seed, best) if tuned else DEFAULT_PARAMS
            model = make_model(seed, **params)
            start = time.time()
            model.fit(X_train, y_train)
            train_time = time.time() - start

            # Decision score (no probabilities from LinearSVC): for ROC-AUC and PR-AUC
            y_score = decision_scores(model, X_val)
            scores = evaluate(y_val, model.predict(X_val), y_score)

            if verbose:
                label = f"{feature_set} | {'no leaky' if drop_leaky else 'with leaky'} | {params}"
                print_confusion(scores, title=f"{MODEL_NAME} - seed {seed} - {label} (validation)")

            models[(feature_set, leaky)] = model
            rows.append({
                "model": MODEL_NAME,
                "tuned": tuned,
                **params,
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


def _params_label(row) -> str:
    gamma = "1/n" if pd.isna(row["gamma"]) else f"{row['gamma']:g}"
    return f"C={row['C']:g}, γ={gamma}"


def run_and_save(seeds: list, tuned: bool = False, verbose: bool = False) -> pd.DataFrame:
    """Run every seed, print the tables and save them to reports/.

    Untuned -> svm_results.csv / svm_summary.csv
    Tuned   -> svm_tuned_results.csv / svm_tuned_summary.csv
    """
    kind = "tuned" if tuned else "untuned (C = 1, default gamma)"
    print(f"Running {MODEL_NAME}, {kind}, on seeds: {seeds}\n")

    results = []
    for seed in seeds:
        rows, _ = run_one_seed(seed, verbose, tuned)
        results += rows
    table = pd.DataFrame(results)

    # Per-run table
    print(f"=== {MODEL_NAME} ({kind}), validation set, every run ===")
    print(table[["seed", "feature_set", "leaky_features", "n_features"] + PARAMS + METRICS
                + ["train_time_s"]].to_string(index=False, float_format="{:.4f}".format))

    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"{STEM}{'_tuned' if tuned else ''}"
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
            pretty["params per seed"] = (table.groupby(["feature_set", "leaky_features"], sort=False)
                                              .apply(lambda g: ", ".join(_params_label(r) for _, r in g.iterrows()))
                                              .values)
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
                        help="use the parameters saved by `python -m src.tune_svm` (default: C = 1, default gamma)")
    parser.add_argument("--verbose", action="store_true",
                        help="print a confusion matrix for every run")
    args = parser.parse_args()

    seeds = [args.seed] if args.seed is not None else C.SEEDS
    run_and_save(seeds, tuned=args.tuned, verbose=args.verbose)


if __name__ == "__main__":
    main()
