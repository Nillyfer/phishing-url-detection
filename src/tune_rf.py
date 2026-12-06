"""Tune Random Forest with a grid search, and save the result.

Same procedure as tune_lr.py. For every seed x feature set x leaky setting:
  GridSearchCV over n_estimators, max_depth and min_samples_leaf on the TRAINING
  part only, 5-fold CV grouped by domain (StratifiedGroupKFold), scored on F1.

Saves:
  reports/rf_best_params.csv   best parameters per run  <- reused by train_rf
  reports/rf_cv_results.csv    CV F1 for every parameter combination
Then scores the tuned models on validation (same as `python -m src.train_rf --tuned`).

You only need to run this again if the data, the splits or the grid change.

Run from the repo root (~10-15 min per seed):
    python -m src.tune_rf                  # all seeds
    python -m src.tune_rf --seed 42        # one seed only (other seeds' saved params are kept)
"""
import argparse
import time

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

from src import config as C
from src import train_rf as T
from src.load import load_groups, load_split

PARAM_GRID = {
    "n_estimators": [100, 300],
    "max_depth": [10, 20, None],        # None = grow until leaves are pure
    "min_samples_leaf": [1, 5],
}
N_FOLDS = 5
CV_RESULTS_CSV = C.REPORTS_DIR / f"{T.STEM}_cv_results.csv"


def tune_one_seed(seed: int):
    """Grid-search the RF parameters for every feature set x leaky setting on one seed.

    Returns (best, cv_rows):
        best:    one dict per run: best parameters and their mean CV F1
        cv_rows: one dict per parameter combination per run: mean/std CV F1, fit time
    """
    groups = load_groups(seed, "train")
    best, cv_rows = [], []
    done = {}   # feature list -> result, so identical feature sets are not searched twice

    for feature_set in T.FEATURE_SETS:
        for drop_leaky in [False, True]:
            leaky = "removed" if drop_leaky else "kept"
            settings = {"seed": seed, "feature_set": feature_set, "leaky_features": leaky}
            feats = tuple(C.feature_set(feature_set, drop_leaky))

            if feats in done:
                # e.g. webpage-only: removing the (URL) leaky features changes nothing
                b, cv = done[feats]
                best.append({**b, **settings})
                cv_rows += [{**r, **settings} for r in cv]
                print(f"seed {seed:>3} | {feature_set:<7} | leaky {leaky:<7} | same features as above, reused")
                continue

            X_train, _, _, y_train, _, _ = load_split(feature_set, drop_leaky=drop_leaky, seed=seed)
            search = GridSearchCV(
                # one tree-building job per fit; the search runs fits in parallel instead
                RandomForestClassifier(random_state=seed, n_jobs=1),
                param_grid=PARAM_GRID,
                scoring="f1",
                cv=StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed),
                n_jobs=-1,
                refit=False,             # we only need the best parameters; train_rf refits
            )
            start = time.time()
            search.fit(X_train, y_train, groups=groups)
            search_time = time.time() - start

            b = {**settings, **search.best_params_,
                 "cv_f1": search.best_score_, "search_time_s": round(search_time, 1)}
            cv = search.cv_results_
            runs = [{**settings, **p, "cv_f1_mean": m, "cv_f1_std": s, "mean_fit_time_s": t}
                    for p, m, s, t in zip(cv["params"], cv["mean_test_score"],
                                          cv["std_test_score"], cv["mean_fit_time"])]
            best.append(b)
            cv_rows += runs
            done[feats] = (b, runs)

            p = search.best_params_
            print(f"seed {seed:>3} | {feature_set:<7} | leaky {leaky:<7} | "
                  f"best: trees={p['n_estimators']}, depth={p['max_depth']}, "
                  f"leaf={p['min_samples_leaf']} | CV F1 {search.best_score_:.4f} | {search_time:.0f}s")
    return best, cv_rows


def save_merged(new: pd.DataFrame, path, seeds: list) -> None:
    """Write `new`, keeping saved rows for seeds that were not re-tuned this time."""
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[~old.seed.isin(seeds)], new], ignore_index=True)
    new.sort_values("seed", kind="stable").to_csv(path, index=False)
    print(f"Saved {path.relative_to(C.ROOT)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=C.SEEDS,
                        help="tune a single seed (default: all seeds)")
    args = parser.parse_args()
    seeds = [args.seed] if args.seed is not None else C.SEEDS

    print(f"Tuning {T.MODEL_NAME}: grid {PARAM_GRID}, {N_FOLDS}-fold CV grouped by domain, "
          f"seeds {seeds}\n")

    best, cv_rows = [], []
    for seed in seeds:
        b, c = tune_one_seed(seed)
        best += b
        cv_rows += c

    print()
    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["seed", "feature_set", "leaky_features"] + T.PARAMS + ["cv_f1", "search_time_s"]
    save_merged(pd.DataFrame(best)[cols], T.BEST_PARAMS_CSV, seeds)
    save_merged(pd.DataFrame(cv_rows), CV_RESULTS_CSV, seeds)

    # Score the tuned models on validation for every seed that has saved parameters
    print()
    saved_seeds = [s for s in C.SEEDS if s in set(T.load_best_params().seed)]
    T.run_and_save(saved_seeds, tuned=True)


if __name__ == "__main__":
    main()
