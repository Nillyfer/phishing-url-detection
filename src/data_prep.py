"""Step 1 - Data setup and cleaning.

Run from the repo root:
    python -m src.data_prep
"""
import sys

import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from src import config as C


# ------------------------------------------------------------ load
def load_raw() -> pd.DataFrame:
    if not C.RAW_CSV.exists():
        sys.exit(f"{C.RAW_CSV} not found. Put the dataset in data/raw/ first.")
    df = pd.read_csv(C.RAW_CSV)
    print(f"Loaded {df.shape[0]:,} rows x {df.shape[1]} columns\n")
    return df


# ------------------------------------------------------------ label
def fix_label(df: pd.DataFrame) -> pd.DataFrame:
    counts = df[C.RAW_LABEL].value_counts()
    print("Raw label counts:")
    print(counts.to_string(), "\n")

    # Legitimate is the larger class (134,850 vs 100,945)
    legit_value = counts.idxmax()
    phish_value = counts.idxmin()
    print(f"Raw label {legit_value} = legitimate ({counts[legit_value]:,})")
    print(f"Raw label {phish_value} = phishing   ({counts[phish_value]:,})")

    if counts[legit_value] != C.EXPECTED_LEGIT or counts[phish_value] != C.EXPECTED_PHISH:
        print("WARNING: counts differ from the documented 134,850 / 100,945")

    df[C.TARGET] = (df[C.RAW_LABEL] == phish_value).astype(int)

    # Sanity check: every raw label maps to exactly one is_phishing value
    print("\nCheck (raw label vs is_phishing):")
    print(pd.crosstab(df[C.RAW_LABEL], df[C.TARGET]), "\n")

    df = df.drop(columns=[C.RAW_LABEL])
    print(f"Created '{C.TARGET}' (1 = phishing) and dropped raw '{C.RAW_LABEL}'\n")
    return df


# ------------------------------------------------------------ missing / types
def check_missing_and_types(df: pd.DataFrame) -> pd.DataFrame:
    feats = C.ALL_FEATURES

    # 1. Missing values in features or target
    na = df[feats + [C.TARGET]].isna().sum()
    na = na[na > 0]
    if len(na):
        print("Columns with missing values:")
        print(na.to_string())
        before = len(df)
        df = df.dropna(subset=feats + [C.TARGET])
        print(f"Dropped {before - len(df):,} rows with missing values")
    else:
        print("Missing values: none")

    # 2. Every feature should be numeric
    non_numeric = [f for f in feats if not pd.api.types.is_numeric_dtype(df[f])]
    print(f"Non-numeric feature columns: {non_numeric or 'none'}")

    # 3. Constant columns (same value in every row) carry no information
    constant = [f for f in feats if df[f].nunique() <= 1]
    print(f"Constant feature columns: {constant or 'none'}")

    # Extra info: which features are just 0/1 flags
    binary = [f for f in feats if set(df[f].unique()) <= {0, 1}]
    print(f"Binary (0/1) features: {len(binary)} of {len(feats)}\n")
    return df


# ------------------------------------------------------------ duplicates
def handle_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    print("--- Duplicates ---")
    start = len(df)

    # 1. Exact duplicate rows (every column identical)
    exact = df.duplicated().sum()
    df = df.drop_duplicates()
    print(f"Exact duplicate rows removed: {exact:,}")

    # 2. Same URL more than once
    dup_url = df.duplicated(subset="URL", keep=False)
    labels_per_url = df[dup_url].groupby("URL")[C.TARGET].nunique()
    conflicting_urls = labels_per_url[labels_per_url > 1].index
    df = df[~df["URL"].isin(conflicting_urls)]          # contradictory: drop all copies
    same_label_repeats = df.duplicated(subset="URL").sum()
    df = df.drop_duplicates(subset="URL")               # consistent: keep one copy
    print(f"URLs with conflicting labels (all copies removed): {len(conflicting_urls):,}")
    print(f"Repeated URLs with the same label (extra copies removed): {same_label_repeats:,}")

    # 3. Different URLs with identical features (just counted, not removed)
    feats = C.ALL_FEATURES
    same_feats = df.duplicated(subset=feats, keep=False)
    labels_per_vector = df[same_feats].groupby(feats)[C.TARGET].nunique()
    both_labels = int((labels_per_vector > 1).sum())
    print(f"Rows whose features exactly match another row: {int(same_feats.sum()):,}")
    print(f"  ...of those, feature patterns that appear with BOTH labels: {both_labels:,}")

    # 4. Repeated domains (just counted; decides how we split later)
    dom_counts = df[C.GROUP_COL].value_counts()
    repeated = dom_counts[dom_counts > 1]
    print(f"Unique domains: {len(dom_counts):,}")
    print(f"Domains appearing more than once: {len(repeated):,} "
          f"(covering {int(repeated.sum()):,} rows)")
    if len(repeated):
        print("Most repeated domains:")
        print(repeated.head(10).to_string())

    print(f"\nRows before: {start:,}  after: {len(df):,}  removed: {start - len(df):,}")
    print(f"Class balance now: {df[C.TARGET].value_counts().to_dict()}  (1 = phishing)\n")
    return df.reset_index(drop=True)


# ------------------------------------------------------------ leakage
def leakage_check(df: pd.DataFrame) -> pd.DataFrame:
    print("--- Leakage check: how well does each feature work ALONE? ---")
    print("(ROC-AUC: 0.5 = coin flip, 1.0 = perfect on its own)\n")

    rows = []
    for f in C.ALL_FEATURES:
        auc = roc_auc_score(df[C.TARGET], df[f])
        auc = max(auc, 1 - auc)  # a feature that is perfectly 'backwards' is just as useful
        group = "url" if f in C.URL_FEATURES else "webpage"
        rows.append({"feature": f, "group": group, "auc": round(auc, 4),
                     "suspected_leaky": f in C.LEAKY_FEATURES})
    res = pd.DataFrame(rows).sort_values("auc", ascending=False).reset_index(drop=True)

    print("Top 15 features by single-feature AUC:")
    print(res.head(15).to_string(index=False), "\n")

    flagged = res[res.auc >= C.LEAKAGE_AUC_THRESHOLD]
    print(f"Flagged (AUC >= {C.LEAKAGE_AUC_THRESHOLD}): {flagged.feature.tolist() or 'none'}\n")

    # Direct look at URLSimilarityIndex
    share_100 = df.groupby(C.TARGET)["URLSimilarityIndex"].apply(lambda s: (s == 100).mean())
    print("Share of rows with URLSimilarityIndex == 100:")
    print(f"  legitimate: {share_100[0]:.1%}")
    print(f"  phishing:   {share_100[1]:.1%}\n")

    # Save the full table for the report
    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = C.REPORTS_DIR / "single_feature_auc.csv"
    res.to_csv(out, index=False)
    print(f"Saved full table to {out.relative_to(C.ROOT)}\n")
    return res


# ------------------------------------------------------------ split
def make_split(df: pd.DataFrame, seed: int) -> pd.Series:
    """70/15/15 train/val/test split, grouped by domain, for one seed."""
    print(f"--- Split with seed {seed} (grouped by domain) ---")
    groups = df[C.GROUP_COL]

    # First cut: test set (15%)
    gss = GroupShuffleSplit(n_splits=1, test_size=C.TEST_SIZE, random_state=seed)
    trainval_idx, test_idx = next(gss.split(df, df[C.TARGET], groups))

    # Second cut: validation set out of what is left (15% of the full data)
    val_share = C.VAL_SIZE / (1 - C.TEST_SIZE)
    gss2 = GroupShuffleSplit(n_splits=1, test_size=val_share, random_state=seed)
    rest = df.iloc[trainval_idx]
    tr_pos, val_pos = next(gss2.split(rest, rest[C.TARGET], rest[C.GROUP_COL]))
    train_idx, val_idx = trainval_idx[tr_pos], trainval_idx[val_pos]

    split = pd.Series("train", index=df.index, name=f"split_{seed}")
    split.iloc[val_idx] = "val"
    split.iloc[test_idx] = "test"

    # Report size and phishing share of each part
    summary = (df.assign(split=split)
                 .groupby("split")[C.TARGET]
                 .agg(rows="size", phishing_share="mean")
                 .reindex(["train", "val", "test"]))
    summary["pct_of_data"] = summary["rows"] / len(df)
    print(summary.to_string(formatters={"rows": "{:,}".format,
                                        "phishing_share": "{:.2%}".format,
                                        "pct_of_data": "{:.1%}".format}))

    # Check: no domain appears in more than one part
    splits_per_domain = df.assign(split=split).groupby(C.GROUP_COL)["split"].nunique()
    print(f"Domains found in more than one part: {int((splits_per_domain > 1).sum())} (should be 0)\n")
    return split


def compare_splits(splits: pd.DataFrame) -> None:
    """How different are the test sets of the seeds?"""
    print("--- How much do the test sets overlap between seeds? ---")
    cols = splits.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            a = splits[cols[i]] == "test"
            b = splits[cols[j]] == "test"
            overlap = (a & b).sum() / a.sum()
            print(f"{cols[i]} vs {cols[j]}: {overlap:.1%} of test rows shared")
    print("(Low overlap = the seeds give genuinely different test sets)\n")


# ------------------------------------------------------------ save
def save(df: pd.DataFrame, splits: pd.DataFrame) -> None:
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    keep = [C.GROUP_COL, "URL"] + C.ALL_FEATURES + [C.TARGET]
    df[keep].to_csv(C.CLEAN_CSV, index_label="row_id")
    splits.to_csv(C.SPLIT_CSV, index_label="row_id")
    print("--- Saved ---")
    print(f"{C.CLEAN_CSV.relative_to(C.ROOT)}  ({len(df):,} rows, {len(keep)} columns)")
    print(f"{C.SPLIT_CSV.relative_to(C.ROOT)}  (columns: {', '.join(splits.columns)})")


# ------------------------------------------------------------ main
def main():
    df = load_raw()
    df = fix_label(df)
    df = check_missing_and_types(df)
    df = handle_duplicates(df)
    leakage_check(df)

    splits = pd.concat([make_split(df, seed) for seed in C.SEEDS], axis=1)
    compare_splits(splits)
    save(df, splits)


if __name__ == "__main__":
    main()