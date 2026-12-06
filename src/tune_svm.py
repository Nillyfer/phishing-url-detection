"""Tune the SVM (Nystroem RBF + LinearSVC) with a grid search, and save the result.

Same procedure as the LR and RF tuning. For every seed x feature set x leaky setting:
  GridSearchCV over C (penalty for misclassified points) and gamma (RBF kernel width)
  on the TRAINING part only, 5-fold CV grouped by domain (StratifiedGroupKFold),
  scored on F1.

Saves:
  reports/svm_best_params.csv   best parameters per run  <- reused by train_svm
  reports/svm_cv_results.csv    CV F1 for every parameter combination
Then scores the tuned models on validation (same as `python -m src.train_svm --tuned`).

You only need to run this again if the data, the splits or the grid change.

Run from the repo root (~7 min per seed):
    python -m src.tune_svm                  # all seeds
    python -m src.tune_svm --seed 42        # one seed only (other seeds' saved params are kept)
"""
import argparse
import sys
import time
from datetime import datetime

import pandas as pd
from sklearn.model_selection import GridSearchCV, ParameterGrid, StratifiedGroupKFold

from src import config as C
from src import train_svm as T
from src.load import load_groups, load_split

PARAM_GRID = {
    "linearsvc__C": [0.1, 1, 10],            # larger C = fewer training mistakes tolerated
    "nystroem__gamma": [0.01, 0.05, 0.2],    # larger gamma = narrower, more local kernel
}
SHORT = {"linearsvc__C": "C", "nystroem__gamma": "gamma"}   # pipeline name -> column name
N_FOLDS = 5
CV_RESULTS_CSV = C.REPORTS_DIR / f"{T.STEM}_cv_results.csv"


def n_searches_per_seed() -> int:
    """Distinct feature lists per seed (webpage-only is the same with/without leaky)."""
    return len({tuple(C.feature_set(fs, d)) for fs in T.FEATURE_SETS for d in [False, True]})


def _minutes(sec: float) -> str:
    return f"{sec / 60:.0f} min" if sec >= 90 else f"{sec:.0f}s"


def tune_one_seed(seed: int, progress: dict = None):
    """Grid-search C and gamma for every feature set x leaky setting on one seed.

    Returns (best, cv_rows):
        best:    one dict per run: best parameters and their mean CV F1
        cv_rows: one dict per parameter combination per run: mean/std CV F1, fit time
    progress: optional {"done", "total", "start"} counter shared across seeds, for the
              [k/N] / time-left messages
    """
    progress = progress or {"done": 0, "total": n_searches_per_seed(), "start": time.time()}
    n_fits = N_FOLDS * len(list(ParameterGrid(PARAM_GRID)))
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
                print(f"      seed {seed:>3} | {feature_set:<7} | leaky {leaky:<7} | same features as above, reused")
                continue

            X_train, _, _, y_train, _, _ = load_split(feature_set, drop_leaky=drop_leaky, seed=seed)
            k = progress["done"] + 1
            print(f"[{k}/{progress['total']}] seed {seed:>3} | {feature_set:<7} | leaky {leaky:<7} | "
                  f"searching ({n_fits} fits), started {datetime.now():%H:%M} ...")
            search = GridSearchCV(
                T.make_model(seed),
                param_grid=PARAM_GRID,
                scoring="f1",
                cv=StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed),
                n_jobs=-1,
                refit=False,             # we only need the best parameters; train_svm refits
            )
            start = time.time()
            search.fit(X_train, y_train, groups=groups)
            search_time = time.time() - start

            best_p = {SHORT[k]: v for k, v in search.best_params_.items()}
            b = {**settings, **best_p,
                 "cv_f1": search.best_score_, "search_time_s": round(search_time, 1)}
            cv = search.cv_results_
            runs = [{**settings, **{SHORT[k]: v for k, v in p.items()}, "cv_f1_mean": m, "cv_f1_std": s, "mean_fit_time_s": t}
                    for p, m, s, t in zip(cv["params"], cv["mean_test_score"],
                                          cv["std_test_score"], cv["mean_fit_time"])]
            best.append(b)
            cv_rows += runs
            done[feats] = (b, runs)

            progress["done"] += 1
            elapsed = time.time() - progress["start"]
            left = elapsed / progress["done"] * (progress["total"] - progress["done"])
            print(f"      done in {_minutes(search_time)}: best C={best_p['C']:g}, "
                  f"gamma={best_p['gamma']:g} | CV F1 {search.best_score_:.4f} | "
                  f"elapsed {_minutes(elapsed)}, about {_minutes(left)} left")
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
    sys.stdout.reconfigure(line_buffering=True)   # print each line immediately, even into a log file

    print(f"Tuning {T.MODEL_NAME}: grid {PARAM_GRID}, {N_FOLDS}-fold CV grouped by domain, "
          f"seeds {seeds}\n")

    progress = {"done": 0, "total": len(seeds) * n_searches_per_seed(), "start": time.time()}
    print(f"{progress['total']} grid searches in total; time-left estimates appear after the first one.\n")

    best, cv_rows = [], []
    for seed in seeds:
        b, c = tune_one_seed(seed, progress)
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
