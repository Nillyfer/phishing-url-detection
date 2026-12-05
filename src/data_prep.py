"""Step 1 - Data setup and cleaning.

Run from the repo root:
    python -m src.data_prep
"""
import sys

import pandas as pd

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


# ------------------------------------------------------------ main
def main():
    df = load_raw()
    df = fix_label(df)
    df = check_missing_and_types(df)


if __name__ == "__main__":
    main()