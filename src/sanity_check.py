"""Step 14b - Sanity check: baselines that SHOULD perform badly.

Run from the repo root:
    python -m src.sanity_check              # all seeds
    python -m src.sanity_check --seed 42    # one seed
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import config as C
from src.evaluate import evaluate
from src.load import load_split

METRICS = ["accuracy", "precision", "recall", "f1", "FN", "FP"]


def run_one_seed(seed: int) -> list:
    # Baselines ignore the features, so any feature set works; use all (no leaky)
    X_train, X_val, X_test, y_train, y_val, y_test = load_split("all", drop_leaky=True, seed=seed)
    rows = []

    # 1. Always predict the most common class (safe)
    m = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    rows.append({"baseline": "always 'safe'", **evaluate(y_val, m.predict(X_val))})

    # 2. Random guessing in the training class proportions
    m = DummyClassifier(strategy="stratified", random_state=seed).fit(X_train, y_train)
    rows.append({"baseline": "random guess", **evaluate(y_val, m.predict(X_val))})

    # 3. Real model, but trained on shuffled answers
    rng = np.random.default_rng(seed)
    y_shuffled = rng.permutation(y_train.values)
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed))
    m.fit(X_train, y_shuffled)
    rows.append({"baseline": "LogReg on shuffled labels", **evaluate(y_val, m.predict(X_val))})

    for r in rows:
        r["seed"] = seed
        r["val_phishing_share"] = y_val.mean()
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=C.SEEDS,
                        help="run a single seed (default: all seeds)")
    args = parser.parse_args()
    seeds = [args.seed] if args.seed is not None else C.SEEDS

    results = []
    for seed in seeds:
        results += run_one_seed(seed)
    table = pd.DataFrame(results)

    print("=== Sanity-check baselines, validation set, every run ===")
    print(table[["seed", "baseline"] + METRICS + ["val_phishing_share"]]
          .to_string(index=False, float_format="{:.4f}".format))

    if len(seeds) > 1:
        print(f"\n=== Mean over seeds {seeds} ===")
        mean = table.groupby("baseline", sort=False)[METRICS].mean()
        print(mean.to_string(float_format="{:.4f}".format))

    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = C.REPORTS_DIR / "sanity_check_results.csv"
    table.to_csv(out, index=False)
    print(f"\nSaved to {out.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()