"""Tune C for Logistic Regression with a grid search, and save the result.

For every seed x feature set x leaky setting:
  GridSearchCV over C on the TRAINING part only, 5-fold CV grouped by domain
  (StratifiedGroupKFold), scored on F1 for phishing.

Saves:
  reports/logreg_best_C.csv   best C per run  <- reused by train_lr, no need to re-tune
  reports/logreg_cv_curve.csv CV F1 for every C (for the F1-vs-C plot)
Then scores the tuned models on validation (same as `python -m src.train_lr --tuned`).

You only need to run this again if the data, the splits or the C grid change.

Run from the repo root (takes ~2 min per seed):
    python -m src.tune_lr                  # all seeds
    python -m src.tune_lr --seed 42        # one seed only (other seeds' saved C are kept)
"""
import argparse
import sys
import time

import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

from src import config as C
from src import train_lr as T
from src.load import load_groups, load_split

C_GRID = [0.001, 0.01, 0.1, 1, 10, 100, 1_000, 10_000]
N_FOLDS = 5
PARAM = "logisticregression__C"      # C of the LR step inside the pipeline
CURVE_CSV = C.REPORTS_DIR / f"{T.MODEL_NAME.lower()}_cv_curve.csv"


def tune_one_seed(seed: int):
    """Grid-search C for every feature set x leaky setting on one seed.

    Returns (best, curve):
        best:  one dict per run: best C and its mean CV F1
        curve: one dict per C value per run: mean/std CV F1
    """
    groups = load_groups(seed, "train")
    best, curve = [], []

    for feature_set in T.FEATURE_SETS:
        for drop_leaky in [False, True]:
            leaky = "removed" if drop_leaky else "kept"
            X_train, _, _, y_train, _, _ = load_split(feature_set, drop_leaky=drop_leaky, seed=seed)

            search = GridSearchCV(
                T.make_model(seed),
                param_grid={PARAM: C_GRID},
                scoring="f1",
                cv=StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed),
                n_jobs=-1,
                refit=False,             # we only need the best C; train_lr refits with it
            )
            start = time.time()
            search.fit(X_train, y_train, groups=groups)
            search_time = time.time() - start

            settings = {"seed": seed, "feature_set": feature_set, "leaky_features": leaky}
            best.append({**settings,
                         "best_C": search.best_params_[PARAM],
                         "cv_f1": search.best_score_,
                         "search_time_s": round(search_time, 1)})

            cv = search.cv_results_
            for c, m, s in zip(cv[f"param_{PARAM}"], cv["mean_test_score"], cv["std_test_score"]):
                curve.append({**settings, "C": float(c), "cv_f1_mean": m, "cv_f1_std": s})

            k = (T.FEATURE_SETS.index(feature_set)) * 2 + drop_leaky + 1
            print(f"[{k}/6] seed {seed:>3} | {feature_set:<7} | leaky {leaky:<7} | "
                  f"best C = {search.best_params_[PARAM]:<6g} | CV F1 {search.best_score_:.4f} | "
                  f"{search_time:.0f}s")
    return best, curve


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
    sys.stdout.reconfigure(line_buffering=True)   # print each line immediately, even into a log file

    print(f"Tuning {T.MODEL_NAME}: C in {C_GRID}, {N_FOLDS}-fold CV grouped by domain, "
          f"seeds {seeds}\n")

    best, curve = [], []
    for seed in seeds:
        b, c = tune_one_seed(seed)
        best += b
        curve += c

    print()
    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    save_merged(pd.DataFrame(best), T.BEST_C_CSV, seeds)
    save_merged(pd.DataFrame(curve), CURVE_CSV, seeds)

    # Score the tuned models on validation for every seed that has a saved C
    # (not just the ones tuned now), so the results table always covers all seeds
    print()
    saved_seeds = [s for s in C.SEEDS if s in set(T.load_best_C().seed)]
    T.run_and_save(saved_seeds, tuned=True)


if __name__ == "__main__":
    main()
