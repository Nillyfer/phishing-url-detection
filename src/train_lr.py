"""Step 14 - Logistic Regression baseline.

Run from the repo root:
    python -m src.train_lr                 # all seeds, with mean ± std summary
    python -m src.train_lr --seed 42       # one seed only
    python -m src.train_lr --verbose       # also print confusion matrices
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
METRICS = ["accuracy", "precision", "recall", "f1", "FN", "FP"]


def make_model(seed: int):
    # Scaler + model in one pipeline: the scaler only learns from training data
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, random_state=seed),
    )


def run_one_seed(seed: int, verbose: bool) -> list:
    rows = []
    for feature_set in FEATURE_SETS:
        for drop_leaky in [False, True]:
            X_train, X_val, X_test, y_train, y_val, y_test = load_split(
                feature_set, drop_leaky=drop_leaky, seed=seed)

            model = make_model(seed)
            start = time.time()
            model.fit(X_train, y_train)
            train_time = time.time() - start

            scores = evaluate(y_val, model.predict(X_val))

            if verbose:
                label = f"{feature_set} | {'no leaky' if drop_leaky else 'with leaky'}"
                print_confusion(scores, title=f"{MODEL_NAME} - seed {seed} - {label} (validation)")

            rows.append({
                "model": MODEL_NAME,
                "seed": seed,
                "feature_set": feature_set,
                "leaky_features": "removed" if drop_leaky else "kept",
                "n_features": X_train.shape[1],
                **scores,
                "train_time_s": round(train_time, 2),
            })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=C.SEEDS,
                        help="run a single seed (default: all seeds)")
    parser.add_argument("--verbose", action="store_true",
                        help="print a confusion matrix for every run")
    args = parser.parse_args()

    seeds = [args.seed] if args.seed is not None else C.SEEDS
    print(f"Running {MODEL_NAME} on seeds: {seeds}\n")

    results = []
    for seed in seeds:
        results += run_one_seed(seed, args.verbose)
    table = pd.DataFrame(results)

    # Per-run table
    print(f"=== {MODEL_NAME}, validation set, every run ===")
    print(table[["seed", "feature_set", "leaky_features", "n_features"] + METRICS
                + ["train_time_s"]].to_string(index=False, float_format="{:.4f}".format))

    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = C.REPORTS_DIR / f"{MODEL_NAME.lower()}_results.csv"
    table.to_csv(out, index=False)
    print(f"\nSaved every run to {out.relative_to(C.ROOT)}")

    # Mean ± std across seeds (only meaningful with more than one seed)
    if len(seeds) > 1:
        summary = (table.groupby(["feature_set", "leaky_features"], sort=False)[METRICS]
                        .agg(["mean", "std"]))
        summary.columns = [f"{m}_{stat}" for m, stat in summary.columns]
        summary = summary.reset_index()

        print(f"\n=== {MODEL_NAME}, validation set, mean ± std over seeds {seeds} ===")
        pretty = summary[["feature_set", "leaky_features"]].copy()
        for m in ["accuracy", "precision", "recall", "f1"]:
            pretty[m] = [f"{a:.4f} ± {s:.4f}" for a, s in zip(summary[f"{m}_mean"], summary[f"{m}_std"])]
        for m in ["FN", "FP"]:
            pretty[m] = [f"{a:.0f} ± {s:.0f}" for a, s in zip(summary[f"{m}_mean"], summary[f"{m}_std"])]
        print(pretty.to_string(index=False))

        out_sum = C.REPORTS_DIR / f"{MODEL_NAME.lower()}_summary.csv"
        summary.to_csv(out_sum, index=False)
        print(f"\nSaved summary to {out_sum.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()